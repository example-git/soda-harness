#include "tools/speech_harness/recognition_session_coordinator.h"

#include <algorithm>
#include <deque>
#include <iterator>
#include <limits>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "base/check.h"
#include "base/functional/bind.h"
#include "base/location.h"
#include "base/memory/weak_ptr.h"
#include "base/numerics/checked_math.h"
#include "base/sequence_checker.h"
#include "base/synchronization/lock.h"
#include "base/synchronization/waitable_event.h"
#include "base/task/bind_post_task.h"
#include "base/time/time.h"
#include "base/timer/timer.h"

namespace speech_harness {
namespace {

constexpr size_t kMaxTerminalDiagnosticBytes = 1024;

std::string BoundedTerminalDiagnostic(std::string diagnostic) {
  const size_t size =
      std::min(diagnostic.size(), kMaxTerminalDiagnosticBytes);
  return std::string(diagnostic.data(), size);
}

TypeValidationResult InvalidConfiguration(std::string diagnostic) {
  return {TypeValidationStatus::kInvalidArgument, std::move(diagnostic)};
}

bool IsSourceRuntimeError(ErrorCode code) {
  switch (code) {
    case ErrorCode::kMalformedPcm:
    case ErrorCode::kSourceDescriptorMismatch:
    case ErrorCode::kSourceIoFailed:
    case ErrorCode::kSourceDisconnected:
    case ErrorCode::kSourceAdapterStartupFailed:
    case ErrorCode::kBackpressureOverflow:
    case ErrorCode::kAudioCapture:
      return true;
    default:
      return false;
  }
}

bool SourceRangesEqual(const std::vector<SourceRange>& left,
                       const std::vector<SourceRange>& right) {
  return left.size() == right.size() &&
         std::equal(
             left.begin(), left.end(), right.begin(),
             [](const SourceRange& first, const SourceRange& second) {
               return first.source_epoch == second.source_epoch &&
                      first.first_epoch_frame == second.first_epoch_frame &&
                      first.end_epoch_frame == second.end_epoch_frame &&
                      first.first_session_frame ==
                          second.first_session_frame &&
                      first.end_session_frame == second.end_session_frame &&
                      first.capture_start_ns == second.capture_start_ns &&
                      first.capture_end_ns == second.capture_end_ns &&
                      first.capture_uncertainty_ns ==
                          second.capture_uncertainty_ns;
             });
}

bool AppendCoalescedSourceRange(SourceRange range,
                                size_t limit,
                                std::vector<SourceRange>* history) {
  CHECK(history);
  if (!history->empty()) {
    SourceRange& previous = history->back();
    const bool capture_adjacent =
        previous.capture_end_ns.has_value() ==
            range.capture_start_ns.has_value() &&
        (!previous.capture_end_ns.has_value() ||
         *previous.capture_end_ns == *range.capture_start_ns) &&
        previous.capture_uncertainty_ns == range.capture_uncertainty_ns;
    if (previous.source_epoch == range.source_epoch &&
        previous.end_epoch_frame == range.first_epoch_frame &&
        previous.end_session_frame == range.first_session_frame &&
        capture_adjacent) {
      previous.end_epoch_frame = range.end_epoch_frame;
      previous.end_session_frame = range.end_session_frame;
      previous.capture_end_ns = range.capture_end_ns;
      return true;
    }
  }
  if (history->size() >= limit) {
    return false;
  }
  history->push_back(std::move(range));
  return true;
}

struct BackendReadyCallback {
  BackendCapabilities capabilities;
};

struct BackendWritableCallback {
  uint64_t writable_frames = 0;
};

struct BackendResultsCallback {
  std::vector<BackendRecognitionResult> results;
};

struct BackendNoMatchCallback {
  BackendNoMatchEvent no_match;
};

struct BackendLanguageCallback {
  BackendLanguageUpdate language;
};

struct BackendContextCallback {
  ContextUpdateResult result;
};

struct BackendErrorCallback {
  BackendError error;
};

struct BackendStoppedCallback {
  BackendStopEvent stop;
};

struct BackendDisconnectedCallback {};

using BackendCallbackPayload =
    std::variant<BackendReadyCallback, BackendWritableCallback,
                 BackendResultsCallback, BackendNoMatchCallback,
                 BackendLanguageCallback, BackendContextCallback,
                 BackendErrorCallback, BackendStoppedCallback,
                 BackendDisconnectedCallback>;

struct QueuedBackendCallback {
  BackendCallbackPayload payload;
  size_t owned_bytes = 0;
  bool terminal = false;
};

bool IsTerminalBackendCallback(const BackendCallbackPayload& payload) {
  return std::holds_alternative<BackendErrorCallback>(payload) ||
         std::holds_alternative<BackendStoppedCallback>(payload) ||
         std::holds_alternative<BackendDisconnectedCallback>(payload);
}

bool AddOwnedBytes(size_t amount, base::CheckedNumeric<size_t>* total) {
  *total += amount;
  return total->IsValid();
}

template <typename T>
bool AddVectorBytes(size_t count, base::CheckedNumeric<size_t>* total) {
  base::CheckedNumeric<size_t> bytes(count);
  bytes *= sizeof(T);
  *total += bytes;
  return total->IsValid();
}

std::optional<size_t> EstimateBackendCallbackBytes(
    const BackendCallbackPayload& payload) {
  base::CheckedNumeric<size_t> total(sizeof(BackendCallbackPayload));
  const bool valid = std::visit(
      [&total](const auto& callback) {
        using Callback = std::decay_t<decltype(callback)>;
        if constexpr (std::is_same_v<Callback, BackendResultsCallback>) {
          if (!AddVectorBytes<BackendRecognitionResult>(
                  callback.results.capacity(), &total)) {
            return false;
          }
          for (const BackendRecognitionResult& result : callback.results) {
            if (!AddVectorBytes<RecognitionHypothesis>(
                    result.hypotheses.capacity(), &total) ||
                !AddVectorBytes<SourceRange>(result.source_ranges.capacity(),
                                             &total)) {
              return false;
            }
            for (const RecognitionHypothesis& hypothesis :
                 result.hypotheses) {
              if (!AddOwnedBytes(hypothesis.text.capacity(), &total)) {
                return false;
              }
            }
          }
        } else if constexpr (std::is_same_v<Callback,
                                             BackendNoMatchCallback>) {
          if (!AddVectorBytes<SourceRange>(
                  callback.no_match.source_ranges.capacity(), &total)) {
            return false;
          }
        } else if constexpr (std::is_same_v<Callback,
                                             BackendLanguageCallback>) {
          if (!AddOwnedBytes(callback.language.language.capacity(), &total)) {
            return false;
          }
        } else if constexpr (std::is_same_v<Callback,
                                             BackendContextCallback>) {
          if (!AddOwnedBytes(callback.result.diagnostic.capacity(), &total)) {
            return false;
          }
        } else if constexpr (std::is_same_v<Callback, BackendErrorCallback>) {
          if (!AddOwnedBytes(callback.error.diagnostic.capacity(), &total)) {
            return false;
          }
        }
        return true;
      },
      payload);
  if (!valid || !total.IsValid()) {
    return std::nullopt;
  }
  return total.ValueOrDie();
}

class BackendCallbackMailbox final
    : public RecognitionBackendClient,
      public std::enable_shared_from_this<BackendCallbackMailbox> {
 public:
  using DrainCallback =
      base::RepeatingCallback<void(std::vector<QueuedBackendCallback>, bool)>;

  BackendCallbackMailbox(
      BackendStreamToken expected_token,
      QueueLimits limits,
      scoped_refptr<base::SequencedTaskRunner> owner_task_runner,
      DrainCallback drain_callback)
      : expected_token_(expected_token),
        limits_(limits),
        owner_task_runner_(std::move(owner_task_runner)),
        drain_callback_(std::move(drain_callback)) {}

  BackendCallbackMailbox(const BackendCallbackMailbox&) = delete;
  BackendCallbackMailbox& operator=(const BackendCallbackMailbox&) = delete;
  ~BackendCallbackMailbox() override = default;

  void Close() {
    base::AutoLock lock(lock_);
    closed_ = true;
    accepting_normal_ = false;
    for (const QueuedBackendCallback& callback : queue_) {
      charged_bytes_ -= callback.owned_bytes;
      --charged_events_;
    }
    queue_.clear();
    drain_callback_.Reset();
  }

  size_t high_water_events() const {
    base::AutoLock lock(lock_);
    return high_water_events_;
  }

  size_t high_water_bytes() const {
    base::AutoLock lock(lock_);
    return high_water_bytes_;
  }

  void OnBackendReady(BackendStreamToken token,
                      BackendCapabilities capabilities) override {
    Enqueue(token, BackendReadyCallback{std::move(capabilities)});
  }

  void OnBackendWritable(BackendStreamToken token,
                         uint64_t writable_frames) override {
    Enqueue(token, BackendWritableCallback{writable_frames});
  }

  void OnBackendResults(
      BackendStreamToken token,
      std::vector<BackendRecognitionResult> results) override {
    Enqueue(token, BackendResultsCallback{std::move(results)});
  }

  void OnBackendNoMatch(BackendStreamToken token,
                        BackendNoMatchEvent no_match) override {
    Enqueue(token, BackendNoMatchCallback{std::move(no_match)});
  }

  void OnBackendLanguage(BackendStreamToken token,
                         BackendLanguageUpdate language) override {
    Enqueue(token, BackendLanguageCallback{std::move(language)});
  }

  void OnBackendContextUpdated(BackendStreamToken token,
                               ContextUpdateResult result) override {
    Enqueue(token, BackendContextCallback{std::move(result)});
  }

  void OnBackendError(BackendStreamToken token, BackendError error) override {
    error.diagnostic = BoundedTerminalDiagnostic(std::move(error.diagnostic));
    Enqueue(token, BackendErrorCallback{std::move(error)});
  }

  void OnBackendStopped(BackendStreamToken token,
                        BackendStopEvent stop) override {
    Enqueue(token, BackendStoppedCallback{std::move(stop)});
  }

  void OnBackendDisconnected(BackendStreamToken token) override {
    Enqueue(token, BackendDisconnectedCallback{});
  }

 private:
  void Enqueue(BackendStreamToken token, BackendCallbackPayload payload) {
    if (token != expected_token_) {
      return;
    }
    const std::optional<size_t> bytes =
        EstimateBackendCallbackBytes(payload);

    const bool terminal = IsTerminalBackendCallback(payload);
    base::AutoLock lock(lock_);
    if (closed_ || (!terminal && !accepting_normal_) ||
        (terminal && terminal_queued_)) {
      return;
    }
    base::CheckedNumeric<size_t> next_events(charged_events_);
    ++next_events;
    base::CheckedNumeric<size_t> next_bytes(charged_bytes_);
    if (bytes.has_value()) {
      next_bytes += *bytes;
    }
    base::CheckedNumeric<size_t> event_limit(limits_.max_events);
    base::CheckedNumeric<size_t> byte_limit(limits_.max_bytes);
    if (terminal) {
      ++event_limit;
      byte_limit += limits_.max_bytes;
    }
    if (!bytes.has_value() ||
        (terminal && *bytes > limits_.max_bytes) ||
        !next_events.IsValid() || !next_bytes.IsValid() ||
        !event_limit.IsValid() || !byte_limit.IsValid() ||
        next_events.ValueOrDie() > event_limit.ValueOrDie() ||
        next_bytes.ValueOrDie() > byte_limit.ValueOrDie()) {
      accepting_normal_ = false;
      terminal_queued_ = true;
      overflowed_ = true;
      ScheduleDrainLocked();
      return;
    }

    if (terminal) {
      terminal_queued_ = true;
      accepting_normal_ = false;
    }
    queue_.push_back({std::move(payload), *bytes, terminal});
    charged_events_ = next_events.ValueOrDie();
    charged_bytes_ = next_bytes.ValueOrDie();
    high_water_events_ = std::max(high_water_events_, charged_events_);
    high_water_bytes_ = std::max(high_water_bytes_, charged_bytes_);
    ScheduleDrainLocked();
  }

  void ScheduleDrainLocked() EXCLUSIVE_LOCKS_REQUIRED(lock_) {
    if (drain_scheduled_ || closed_) {
      return;
    }
    drain_scheduled_ = true;
    if (!owner_task_runner_->PostTask(
            FROM_HERE,
            base::BindOnce(&BackendCallbackMailbox::Drain,
                           shared_from_this()))) {
      closed_ = true;
      accepting_normal_ = false;
      drain_scheduled_ = false;
      for (const QueuedBackendCallback& callback : queue_) {
        charged_bytes_ -= callback.owned_bytes;
        --charged_events_;
      }
      queue_.clear();
      drain_callback_.Reset();
    }
  }

  void Drain() {
    std::vector<QueuedBackendCallback> batch;
    size_t batch_bytes = 0;
    size_t batch_events = 0;
    bool report_overflow = false;
    DrainCallback callback;
    {
      base::AutoLock lock(lock_);
      if (closed_) {
        drain_scheduled_ = false;
        return;
      }
      batch.reserve(queue_.size());
      while (!queue_.empty()) {
        batch_bytes += queue_.front().owned_bytes;
        batch.push_back(std::move(queue_.front()));
        queue_.pop_front();
      }
      batch_events = batch.size();
      report_overflow = overflowed_;
      overflowed_ = false;
      callback = drain_callback_;
    }

    if (callback) {
      callback.Run(std::move(batch), report_overflow);
    }

    base::AutoLock lock(lock_);
    CHECK_LE(batch_bytes, charged_bytes_);
    CHECK_LE(batch_events, charged_events_);
    charged_bytes_ -= batch_bytes;
    charged_events_ -= batch_events;
    if (closed_) {
      drain_scheduled_ = false;
      return;
    }
    if (queue_.empty() && !overflowed_) {
      drain_scheduled_ = false;
      return;
    }
    drain_scheduled_ = false;
    ScheduleDrainLocked();
  }

  const BackendStreamToken expected_token_;
  const QueueLimits limits_;
  const scoped_refptr<base::SequencedTaskRunner> owner_task_runner_;

  mutable base::Lock lock_;
  DrainCallback drain_callback_ GUARDED_BY(lock_);
  std::deque<QueuedBackendCallback> queue_ GUARDED_BY(lock_);
  size_t charged_events_ GUARDED_BY(lock_) = 0;
  size_t charged_bytes_ GUARDED_BY(lock_) = 0;
  size_t high_water_events_ GUARDED_BY(lock_) = 0;
  size_t high_water_bytes_ GUARDED_BY(lock_) = 0;
  bool drain_scheduled_ GUARDED_BY(lock_) = false;
  bool accepting_normal_ GUARDED_BY(lock_) = true;
  bool terminal_queued_ GUARDED_BY(lock_) = false;
  bool overflowed_ GUARDED_BY(lock_) = false;
  bool closed_ GUARDED_BY(lock_) = false;
};

enum class SurfaceEnqueueStatus {
  kAccepted,
  kOverflow,
  kDisconnected,
  kClosed,
};

enum class TerminalSlot {
  kNone,
  kBoundary,
  kError,
  kCompletion,
};

class StartupDeliveryGate {
 public:
  StartupDeliveryGate()
      : ready_(base::WaitableEvent::ResetPolicy::MANUAL,
               base::WaitableEvent::InitialState::NOT_SIGNALED) {}

  StartupDeliveryGate(const StartupDeliveryGate&) = delete;
  StartupDeliveryGate& operator=(const StartupDeliveryGate&) = delete;

  void Commit() {
    {
      base::AutoLock lock(lock_);
      deliver_ = true;
    }
    ready_.Signal();
  }

  void Cancel() { ready_.Signal(); }

  bool WaitForCommit() {
    ready_.Wait();
    base::AutoLock lock(lock_);
    return deliver_;
  }

 private:
  base::Lock lock_;
  bool deliver_ GUARDED_BY(lock_) = false;
  base::WaitableEvent ready_;
};

class SurfaceDispatcher {
 public:
  using WriteStartedCallback = base::RepeatingCallback<void(EventId)>;
  using DeliveryCallback =
      base::RepeatingCallback<void(EventId, SinkDeliveryResult)>;

  SurfaceDispatcher(QueueLimits limits,
                    size_t terminal_error_reserve_bytes,
                    size_t terminal_completion_reserve_bytes,
                    std::shared_ptr<TextSurfaceSink> sink,
                    scoped_refptr<base::SequencedTaskRunner> sink_task_runner,
                    scoped_refptr<base::SequencedTaskRunner> owner_task_runner,
                    WriteStartedCallback write_started_callback,
                    DeliveryCallback delivery_callback)
      : state_(std::make_shared<State>(
            limits, terminal_error_reserve_bytes,
            terminal_completion_reserve_bytes, std::move(sink),
            std::move(sink_task_runner), std::move(owner_task_runner),
            std::move(write_started_callback),
            std::move(delivery_callback))) {}

  SurfaceDispatcher(const SurfaceDispatcher&) = delete;
  SurfaceDispatcher& operator=(const SurfaceDispatcher&) = delete;
  ~SurfaceDispatcher() { Close(); }

  bool Preflight(base::TimeDelta timeout) {
    auto ready = std::make_shared<base::WaitableEvent>(
        base::WaitableEvent::ResetPolicy::MANUAL,
        base::WaitableEvent::InitialState::NOT_SIGNALED);
    if (!state_->sink_task_runner()->PostTask(
            FROM_HERE, base::BindOnce(
                           [](std::shared_ptr<base::WaitableEvent> event) {
                             event->Signal();
                           },
                           ready))) {
      return false;
    }
    return ready->TimedWait(timeout);
  }

  SurfaceEnqueueStatus Stage(std::shared_ptr<const CanonicalEvent> event,
                             size_t event_bytes) {
    return state_->Enqueue(std::move(event), event_bytes,
                           /*schedule_delivery=*/false,
                           TerminalSlot::kNone);
  }

  SurfaceEnqueueStatus Activate(
      std::shared_ptr<StartupDeliveryGate> startup_gate) {
    return state_->Activate(std::move(startup_gate));
  }

  SurfaceEnqueueStatus Enqueue(std::shared_ptr<const CanonicalEvent> event,
                               size_t event_bytes) {
    return state_->Enqueue(std::move(event), event_bytes,
                           /*schedule_delivery=*/true,
                           TerminalSlot::kNone);
  }

  SurfaceEnqueueStatus EnqueueTerminal(
      std::shared_ptr<const CanonicalEvent> event,
      size_t event_bytes,
      TerminalSlot terminal_slot) {
    return state_->Enqueue(std::move(event), event_bytes,
                           /*schedule_delivery=*/true, terminal_slot);
  }

  SurfaceEnqueueStatus EnqueueTerminalPair(
      std::shared_ptr<const CanonicalEvent> error,
      size_t error_bytes,
      std::shared_ptr<const CanonicalEvent> completion,
      size_t completion_bytes) {
    return state_->EnqueueTerminalPair(
        std::move(error), error_bytes, std::move(completion), completion_bytes);
  }

  SurfaceEnqueueStatus EnqueueTerminalSequence(
      std::shared_ptr<const CanonicalEvent> boundary,
      size_t boundary_bytes,
      std::shared_ptr<const CanonicalEvent> error,
      size_t error_bytes,
      std::shared_ptr<const CanonicalEvent> completion,
      size_t completion_bytes) {
    return state_->EnqueueTerminalSequence(
        std::move(boundary), boundary_bytes, std::move(error), error_bytes,
        std::move(completion), completion_bytes);
  }

  void ActivateForImmediateDelivery() {
    state_->ActivateForImmediateDelivery();
  }

  void ActivateForTerminalDelivery() { state_->ActivateForTerminalDelivery(); }

  void CancelStagedStartup() { state_->CancelStagedStartup(); }

  void Close() {
    if (state_) {
      state_->Close();
    }
  }

  void ReleaseForOwnerDestruction() { state_.reset(); }

  SurfaceQueueStats stats() const { return state_->stats(); }

 private:
  struct QueueItem {
    std::shared_ptr<const CanonicalEvent> event;
    size_t bytes = 0;
    TerminalSlot terminal_slot = TerminalSlot::kNone;
  };

  class State : public std::enable_shared_from_this<State> {
   public:
    State(QueueLimits limits,
          size_t terminal_error_reserve_bytes,
          size_t terminal_completion_reserve_bytes,
          std::shared_ptr<TextSurfaceSink> sink,
          scoped_refptr<base::SequencedTaskRunner> sink_task_runner,
          scoped_refptr<base::SequencedTaskRunner> owner_task_runner,
          WriteStartedCallback write_started_callback,
          DeliveryCallback delivery_callback)
        : limits_(limits),
          terminal_error_reserve_bytes_(terminal_error_reserve_bytes),
          terminal_completion_reserve_bytes_(
              terminal_completion_reserve_bytes),
          sink_(std::move(sink)),
          sink_task_runner_(std::move(sink_task_runner)),
          owner_task_runner_(std::move(owner_task_runner)),
          write_started_callback_(std::move(write_started_callback)),
          delivery_callback_(std::move(delivery_callback)) {}

    SurfaceEnqueueStatus Enqueue(
        std::shared_ptr<const CanonicalEvent> event,
        size_t event_bytes,
        bool schedule_delivery,
        TerminalSlot terminal_slot) {
      base::AutoLock lock(lock_);
      if (closed_) {
        return SurfaceEnqueueStatus::kClosed;
      }
      const bool is_terminal = terminal_slot != TerminalSlot::kNone;
      if ((!is_terminal && !accepting_) ||
          (schedule_delivery && !activated_)) {
        return overflowed_ ? SurfaceEnqueueStatus::kOverflow
                           : SurfaceEnqueueStatus::kClosed;
      }
      if (!event) {
        return SurfaceEnqueueStatus::kOverflow;
      }
      if (is_terminal) {
        uint8_t* slot_count = nullptr;
        size_t reserve = 0;
        uint8_t maximum_slots = 0;
        switch (terminal_slot) {
          case TerminalSlot::kBoundary:
            slot_count = &terminal_boundary_count_;
            reserve = terminal_error_reserve_bytes_;
            maximum_slots = 1;
            break;
          case TerminalSlot::kError:
            slot_count = &terminal_error_count_;
            reserve = terminal_error_reserve_bytes_;
            maximum_slots = 2;
            break;
          case TerminalSlot::kCompletion:
            slot_count = &terminal_completion_count_;
            reserve = terminal_completion_reserve_bytes_;
            maximum_slots = 2;
            break;
          case TerminalSlot::kNone:
            return SurfaceEnqueueStatus::kOverflow;
        }
        if (*slot_count >= maximum_slots || event_bytes > reserve) {
          return SurfaceEnqueueStatus::kOverflow;
        }
        ++*slot_count;
      } else if (charged_events_ == std::numeric_limits<size_t>::max() ||
                 event_bytes >
                     std::numeric_limits<size_t>::max() - charged_bytes_ ||
                 charged_events_ + 1 > limits_.max_events ||
                 charged_bytes_ + event_bytes > limits_.max_bytes) {
        accepting_ = false;
        overflowed_ = true;
        return SurfaceEnqueueStatus::kOverflow;
      }

      queue_.push_back({std::move(event), event_bytes, terminal_slot});
      if (!is_terminal) {
        ++charged_events_;
        charged_bytes_ += event_bytes;
        high_water_events_ = std::max(high_water_events_, charged_events_);
        high_water_bytes_ = std::max(high_water_bytes_, charged_bytes_);
      }
      if (schedule_delivery && !drain_scheduled_) {
        drain_scheduled_ = true;
        if (!sink_task_runner_->PostTask(
                FROM_HERE,
                base::BindOnce(&State::Drain, shared_from_this()))) {
          QueueItem rejected = std::move(queue_.back());
          queue_.pop_back();
          if (rejected.terminal_slot == TerminalSlot::kNone) {
            --charged_events_;
            charged_bytes_ -= rejected.bytes;
          } else if (rejected.terminal_slot == TerminalSlot::kBoundary) {
            CHECK_GT(terminal_boundary_count_, 0u);
            --terminal_boundary_count_;
          } else if (rejected.terminal_slot == TerminalSlot::kError) {
            CHECK_GT(terminal_error_count_, 0u);
            --terminal_error_count_;
          } else {
            CHECK_GT(terminal_completion_count_, 0u);
            --terminal_completion_count_;
          }
          accepting_ = false;
          closed_ = true;
          drain_scheduled_ = false;
          return SurfaceEnqueueStatus::kDisconnected;
        }
      }
      return SurfaceEnqueueStatus::kAccepted;
    }

    SurfaceEnqueueStatus EnqueueTerminalPair(
        std::shared_ptr<const CanonicalEvent> error,
        size_t error_bytes,
        std::shared_ptr<const CanonicalEvent> completion,
        size_t completion_bytes) {
      base::AutoLock lock(lock_);
      if (closed_ || !activated_ || !error || !completion) {
        return SurfaceEnqueueStatus::kClosed;
      }
      if (terminal_error_count_ >= 2 || terminal_completion_count_ >= 2 ||
          error_bytes > terminal_error_reserve_bytes_ ||
          completion_bytes > terminal_completion_reserve_bytes_) {
        return SurfaceEnqueueStatus::kOverflow;
      }
      ++terminal_error_count_;
      ++terminal_completion_count_;
      queue_.push_back(
          {std::move(error), error_bytes, TerminalSlot::kError});
      queue_.push_back({std::move(completion), completion_bytes,
                        TerminalSlot::kCompletion});
      if (!drain_scheduled_) {
        drain_scheduled_ = true;
        if (!sink_task_runner_->PostTask(
                FROM_HERE,
                base::BindOnce(&State::Drain, shared_from_this()))) {
          for (const QueueItem& item : queue_) {
            if (item.terminal_slot != TerminalSlot::kNone) {
              owner_task_runner_->PostTask(
                  FROM_HERE,
                  base::BindOnce(delivery_callback_,
                                 item.event->envelope.event_id,
                                 SinkDeliveryResult::kDisconnected));
            }
          }
          queue_.clear();
          charged_events_ = 0;
          charged_bytes_ = 0;
          accepting_ = false;
          closed_ = true;
          drain_scheduled_ = false;
          return SurfaceEnqueueStatus::kDisconnected;
        }
      }
      return SurfaceEnqueueStatus::kAccepted;
    }

    SurfaceEnqueueStatus EnqueueTerminalSequence(
        std::shared_ptr<const CanonicalEvent> boundary,
        size_t boundary_bytes,
        std::shared_ptr<const CanonicalEvent> error,
        size_t error_bytes,
        std::shared_ptr<const CanonicalEvent> completion,
        size_t completion_bytes) {
      base::AutoLock lock(lock_);
      if (closed_ || !activated_ || !boundary || !error || !completion) {
        return SurfaceEnqueueStatus::kClosed;
      }
      if (terminal_boundary_count_ >= 1 || terminal_error_count_ >= 2 ||
          terminal_completion_count_ >= 2 ||
          boundary_bytes > terminal_error_reserve_bytes_ ||
          error_bytes > terminal_error_reserve_bytes_ ||
          completion_bytes > terminal_completion_reserve_bytes_) {
        return SurfaceEnqueueStatus::kOverflow;
      }
      ++terminal_boundary_count_;
      ++terminal_error_count_;
      ++terminal_completion_count_;
      queue_.push_back(
          {std::move(boundary), boundary_bytes, TerminalSlot::kBoundary});
      queue_.push_back({std::move(error), error_bytes, TerminalSlot::kError});
      queue_.push_back({std::move(completion), completion_bytes,
                        TerminalSlot::kCompletion});
      if (!drain_scheduled_) {
        drain_scheduled_ = true;
        if (!sink_task_runner_->PostTask(
                FROM_HERE,
                base::BindOnce(&State::Drain, shared_from_this()))) {
          for (const QueueItem& item : queue_) {
            if (item.terminal_slot != TerminalSlot::kNone) {
              owner_task_runner_->PostTask(
                  FROM_HERE,
                  base::BindOnce(delivery_callback_,
                                 item.event->envelope.event_id,
                                 SinkDeliveryResult::kDisconnected));
            }
          }
          queue_.clear();
          charged_events_ = 0;
          charged_bytes_ = 0;
          accepting_ = false;
          closed_ = true;
          drain_scheduled_ = false;
          return SurfaceEnqueueStatus::kDisconnected;
        }
      }
      return SurfaceEnqueueStatus::kAccepted;
    }

    SurfaceEnqueueStatus Activate(
        std::shared_ptr<StartupDeliveryGate> startup_gate) {
      base::AutoLock lock(lock_);
      if (closed_ || !accepting_ || activated_ || queue_.empty()) {
        return SurfaceEnqueueStatus::kClosed;
      }
      activated_ = true;
      drain_scheduled_ = true;
      if (!sink_task_runner_->PostTask(
              FROM_HERE,
              base::BindOnce(&State::DrainAfterStartupGate,
                             shared_from_this(), std::move(startup_gate)))) {
        for (const QueueItem& item : queue_) {
          if (item.terminal_slot == TerminalSlot::kNone) {
            CHECK_GT(charged_events_, 0u);
            CHECK_LE(item.bytes, charged_bytes_);
            --charged_events_;
            charged_bytes_ -= item.bytes;
          }
        }
        terminal_boundary_count_ = 0;
        terminal_error_count_ = 0;
        terminal_completion_count_ = 0;
        queue_.clear();
        accepting_ = false;
        closed_ = true;
        drain_scheduled_ = false;
        return SurfaceEnqueueStatus::kDisconnected;
      }
      return SurfaceEnqueueStatus::kAccepted;
    }

    void ActivateForImmediateDelivery() {
      base::AutoLock lock(lock_);
      if (!closed_) {
        activated_ = true;
      }
    }

    void ActivateForTerminalDelivery() {
      base::AutoLock lock(lock_);
      if (closed_) {
        return;
      }
      activated_ = true;
      accepting_ = false;
    }

    void CancelStagedStartup() {
      base::AutoLock lock(lock_);
      if (closed_) {
        return;
      }
      for (const QueueItem& item : queue_) {
        if (item.terminal_slot == TerminalSlot::kNone) {
          CHECK_GT(charged_events_, 0u);
          CHECK_LE(item.bytes, charged_bytes_);
          --charged_events_;
          charged_bytes_ -= item.bytes;
        }
      }
      queue_.clear();
      activated_ = true;
      accepting_ = false;
      drain_scheduled_ = false;
    }

    void Close() {
      base::AutoLock lock(lock_);
      if (closed_) {
        return;
      }
      closed_ = true;
      accepting_ = false;
      for (const QueueItem& item : queue_) {
        if (item.terminal_slot == TerminalSlot::kNone) {
          CHECK_GT(charged_events_, 0u);
          CHECK_LE(item.bytes, charged_bytes_);
          --charged_events_;
          charged_bytes_ -= item.bytes;
        } else {
          owner_task_runner_->PostTask(
              FROM_HERE,
              base::BindOnce(delivery_callback_,
                             item.event->envelope.event_id,
                             SinkDeliveryResult::kDisconnected));
        }
      }
      queue_.clear();
    }

    scoped_refptr<base::SequencedTaskRunner> sink_task_runner() const {
      return sink_task_runner_;
    }

    SurfaceQueueStats stats() const {
      base::AutoLock lock(lock_);
      return {high_water_events_, high_water_bytes_, overflowed_};
    }

   private:
    void DrainAfterStartupGate(
        std::shared_ptr<StartupDeliveryGate> startup_gate) {
      if (!startup_gate->WaitForCommit()) {
        base::AutoLock lock(lock_);
        drain_scheduled_ = false;
        return;
      }
      Drain();
    }

    void Drain() {
      for (;;) {
        QueueItem item;
        std::shared_ptr<TextSurfaceSink> sink;
        {
          base::AutoLock lock(lock_);
          if (closed_ || queue_.empty()) {
            drain_scheduled_ = false;
            return;
          }
          item = std::move(queue_.front());
          queue_.pop_front();
          sink = sink_;
        }

        const EventId event_id = item.event->envelope.event_id;
        owner_task_runner_->PostTask(
            FROM_HERE,
            base::BindOnce(write_started_callback_, event_id));
        const SinkDeliveryResult delivery_result =
            sink->OnCanonicalEvent(std::move(item.event));
        owner_task_runner_->PostTask(
            FROM_HERE,
            base::BindOnce(delivery_callback_, event_id, delivery_result));

        base::AutoLock lock(lock_);
        if (item.terminal_slot == TerminalSlot::kNone) {
          CHECK_GT(charged_events_, 0u);
          CHECK_LE(item.bytes, charged_bytes_);
          --charged_events_;
          charged_bytes_ -= item.bytes;
        }
        if (delivery_result != SinkDeliveryResult::kDelivered) {
          accepting_ = false;
          closed_ = true;
          for (const QueueItem& queued : queue_) {
            if (queued.terminal_slot != TerminalSlot::kNone) {
              owner_task_runner_->PostTask(
                  FROM_HERE,
                  base::BindOnce(delivery_callback_,
                                 queued.event->envelope.event_id,
                                 delivery_result));
            }
          }
          queue_.clear();
          charged_events_ = 0;
          charged_bytes_ = 0;
          drain_scheduled_ = false;
          return;
        }
        if (closed_) {
          drain_scheduled_ = false;
          return;
        }
      }
    }

    const QueueLimits limits_;
    const size_t terminal_error_reserve_bytes_;
    const size_t terminal_completion_reserve_bytes_;
    const std::shared_ptr<TextSurfaceSink> sink_;
    const scoped_refptr<base::SequencedTaskRunner> sink_task_runner_;
    const scoped_refptr<base::SequencedTaskRunner> owner_task_runner_;
    const WriteStartedCallback write_started_callback_;
    const DeliveryCallback delivery_callback_;

    mutable base::Lock lock_;
    std::deque<QueueItem> queue_ GUARDED_BY(lock_);
    size_t charged_events_ GUARDED_BY(lock_) = 0;
    size_t charged_bytes_ GUARDED_BY(lock_) = 0;
    size_t high_water_events_ GUARDED_BY(lock_) = 0;
    size_t high_water_bytes_ GUARDED_BY(lock_) = 0;
    bool drain_scheduled_ GUARDED_BY(lock_) = false;
    bool activated_ GUARDED_BY(lock_) = false;
    bool accepting_ GUARDED_BY(lock_) = true;
    uint8_t terminal_boundary_count_ GUARDED_BY(lock_) = 0;
    uint8_t terminal_error_count_ GUARDED_BY(lock_) = 0;
    uint8_t terminal_completion_count_ GUARDED_BY(lock_) = 0;
    bool overflowed_ GUARDED_BY(lock_) = false;
    bool closed_ GUARDED_BY(lock_) = false;
  };

  std::shared_ptr<State> state_;
};

}  // namespace

class RecognitionSessionCoordinator::Impl final : public PcmIngressObserver {
 public:
  Impl(SessionCoordinatorOptions options,
       std::unique_ptr<RecognitionBackend> backend)
      : options_(std::move(options)),
        backend_(std::move(backend)),
        owner_task_runner_(base::SequencedTaskRunner::GetCurrentDefault()),
        configuration_validation_(ValidateConfiguration()) {
    CHECK(owner_task_runner_);
  }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;

  ~Impl() override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != SessionCoordinatorState::kCompleted) {
      FinishSession(CompletionReason::kOwnerDisconnected,
                    CompletionSuccessClass::kCancelled,
                    CompletionActor::kInternalDestruction, std::nullopt,
                    std::nullopt, {}, /*abort_backend=*/true);
    }
    weak_factory_.InvalidateWeakPtrs();
    if (callback_mailbox_) {
      callback_mailbox_->Close();
    }
    ingress_.reset();
    if (backend_started_ && !backend_abort_requested_ &&
        !backend_stop_observed_ && backend_) {
      backend_abort_requested_ = true;
      backend_->Abort();
    }
    callback_mailbox_.reset();
    backend_.reset();
    for (SurfaceSubscription& surface : surfaces_) {
      surface.dispatcher->ReleaseForOwnerDestruction();
    }
  }

  TypeValidationResult configuration_validation() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return configuration_validation_;
  }

  TypeValidationResult AttachRawSurface(
      RawTextSurfaceOptions options,
      std::shared_ptr<TextSurfaceSink> sink,
      scoped_refptr<base::SequencedTaskRunner> sink_task_runner) {
    return AttachSurface(std::move(options), nullptr, nullptr, std::move(sink),
                         std::move(sink_task_runner));
  }

  TypeValidationResult AttachCaptionSurface(
      CaptionTextSurfaceOptions options,
      std::shared_ptr<TextSurfaceSink> sink,
      scoped_refptr<base::SequencedTaskRunner> sink_task_runner) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    TypeValidationResult validation =
        ValidateCaptionTextSurfaceOptions(options);
    if (!validation.ok()) {
      return validation;
    }
    RawTextSurfaceOptions common_options;
    common_options.surface_id = options.surface_id;
    common_options.interim_results = true;
    common_options.max_alternatives = 1;
    common_options.continuous = options.continuous;
    common_options.requires_independent_stop_and_drain =
        options.requires_independent_stop_and_drain;
    common_options.output_queue = options.output_queue;
    common_options.terminal_error_reserve_bytes =
        options.terminal_error_reserve_bytes;
    common_options.terminal_completion_reserve_bytes =
        options.terminal_completion_reserve_bytes;
    auto stabilizer =
        std::make_unique<LiveCaptionStabilizer>(options.stabilizer);
    if (!stabilizer->configuration_validation().ok()) {
      return stabilizer->configuration_validation();
    }
    return AttachSurface(std::move(common_options), std::move(stabilizer),
                         nullptr, std::move(sink),
                         std::move(sink_task_runner));
  }

  TypeValidationResult AttachTranslatedCaptionSurface(
      TranslatedCaptionSurfaceOptions options,
      std::unique_ptr<Translator> translator,
      std::shared_ptr<TextSurfaceSink> sink,
      scoped_refptr<base::SequencedTaskRunner> sink_task_runner) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    TypeValidationResult validation =
        ValidateTranslatedCaptionSurfaceOptions(options);
    if (!validation.ok()) {
      return validation;
    }
    if (!translator) {
      return InvalidConfiguration(
          "Translated caption surface requires a translator.");
    }

    RawTextSurfaceOptions common_options;
    common_options.surface_id = options.surface_id;
    common_options.interim_results = true;
    common_options.max_alternatives = 1;
    common_options.continuous = options.continuous;
    common_options.requires_independent_stop_and_drain =
        options.requires_independent_stop_and_drain;
    common_options.output_queue = options.output_queue;
    common_options.terminal_error_reserve_bytes =
        options.terminal_error_reserve_bytes;
    common_options.terminal_completion_reserve_bytes =
        options.terminal_completion_reserve_bytes;

    auto stabilizer =
        std::make_unique<LiveCaptionStabilizer>(options.stabilizer);
    if (!stabilizer->configuration_validation().ok()) {
      return stabilizer->configuration_validation();
    }
    const SurfaceId surface_id = options.surface_id;
    auto translated_surface = std::make_unique<TranslatedCaptionSurface>(
        std::move(options), std::move(translator), owner_task_runner_,
        base::BindRepeating(&Impl::OnTranslationEmission,
                            weak_factory_.GetWeakPtr(), surface_id),
        base::BindRepeating(&Impl::OnTranslationFailure,
                            weak_factory_.GetWeakPtr(), surface_id),
        base::BindRepeating(&Impl::OnTranslationDrained,
                            weak_factory_.GetWeakPtr(), surface_id));
    if (!translated_surface->configuration_validation().ok()) {
      return translated_surface->configuration_validation();
    }
    return AttachSurface(std::move(common_options), std::move(stabilizer),
                         std::move(translated_surface), std::move(sink),
                         std::move(sink_task_runner));
  }

  TypeValidationResult AttachSurface(
      RawTextSurfaceOptions options,
      std::unique_ptr<LiveCaptionStabilizer> caption_stabilizer,
      std::unique_ptr<TranslatedCaptionSurface> translated_caption_surface,
      std::shared_ptr<TextSurfaceSink> sink,
      scoped_refptr<base::SequencedTaskRunner> sink_task_runner) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != SessionCoordinatorState::kCreated) {
      return InvalidConfiguration(
          "Text surfaces must be attached before session start.");
    }
    TypeValidationResult validation =
        ValidateRawTextSurfaceOptions(options);
    if (!validation.ok()) {
      return validation;
    }
    base::CheckedNumeric<size_t> max_discarded_ranges(
        options_.max_discarded_source_ranges);
    base::CheckedNumeric<size_t> minimum_terminal_error_bytes(
        sizeof(CanonicalEvent));
    minimum_terminal_error_bytes += kMaxTerminalDiagnosticBytes;
    minimum_terminal_error_bytes +=
        max_discarded_ranges * sizeof(SourceRange) * 2;
    base::CheckedNumeric<size_t> minimum_terminal_completion_bytes(
        sizeof(CanonicalEvent));
    minimum_terminal_completion_bytes +=
        (base::CheckedNumeric<size_t>(options_.max_accepted_source_ranges) +
         max_discarded_ranges) *
        sizeof(SourceRange);
    base::CheckedNumeric<size_t> aggregate_surface_events(
        options.output_queue.max_events);
    // Two error/completion slots cover surface and session terminal events.
    // A translated drain may additionally close one visible provisional
    // segment before its authoritative error/completion pair.
    aggregate_surface_events += 5;
    base::CheckedNumeric<size_t> aggregate_surface_bytes(
        options.output_queue.max_bytes);
    aggregate_surface_bytes +=
        base::CheckedNumeric<size_t>(options.terminal_error_reserve_bytes) * 3;
    aggregate_surface_bytes +=
        base::CheckedNumeric<size_t>(options.terminal_completion_reserve_bytes) *
        2;
    if (!max_discarded_ranges.IsValid() ||
        !minimum_terminal_error_bytes.IsValid() ||
        !minimum_terminal_completion_bytes.IsValid() ||
        !aggregate_surface_events.IsValid() ||
        !aggregate_surface_bytes.IsValid() ||
        options.terminal_error_reserve_bytes <
            minimum_terminal_error_bytes.ValueOrDie() ||
        options.terminal_completion_reserve_bytes <
            minimum_terminal_completion_bytes.ValueOrDie()) {
      return InvalidConfiguration(
          "Raw text surface terminal reservations cannot hold the bounded "
          "error and completion envelopes.");
    }
    if (!options.continuous ||
        options.requires_independent_stop_and_drain) {
      return {TypeValidationStatus::kUnsupported,
              "T4.4 supports one shared continuous backend stream only."};
    }
    if (!sink || !sink_task_runner) {
      return InvalidConfiguration(
          "Raw text surface requires a sink and sequenced sink runner.");
    }
    if (sink_task_runner->RunsTasksInCurrentSequence()) {
      return InvalidConfiguration(
          "Raw text sink runner must be independent from the owner sequence.");
    }
    for (const SurfaceSubscription& surface : surfaces_) {
      if (surface.options.surface_id == options.surface_id) {
        return InvalidConfiguration("Raw text surface identifier is duplicate.");
      }
      if (surface.sink_identity == sink.get()) {
        return InvalidConfiguration(
            "Independent raw text surfaces require distinct sink objects.");
      }
      if (surface.sink_task_runner.get() == sink_task_runner.get()) {
        return InvalidConfiguration(
            "Independent raw text surfaces require distinct sink runners.");
      }
    }

    sink->SetSurfaceFailureCallback(base::BindPostTask(
        owner_task_runner_,
        base::BindRepeating(&Impl::OnSurfaceTransformFailure,
                            weak_factory_.GetWeakPtr(), options.surface_id)));

    SurfaceSubscription surface;
    surface.options = options;
    surface.caption_stabilizer = std::move(caption_stabilizer);
    surface.translated_caption_surface =
        std::move(translated_caption_surface);
    surface.sink_identity = sink.get();
    surface.sink_task_runner = std::move(sink_task_runner);
    surface.terminal_output_timer = std::make_unique<base::OneShotTimer>();
    surface.dispatcher = std::make_unique<SurfaceDispatcher>(
        options.output_queue, options.terminal_error_reserve_bytes,
        options.terminal_completion_reserve_bytes, std::move(sink),
        surface.sink_task_runner, owner_task_runner_,
        base::BindRepeating(&Impl::OnSurfaceWriteStarted,
                            weak_factory_.GetWeakPtr(), options.surface_id),
        base::BindRepeating(&Impl::OnSurfaceDelivery,
                            weak_factory_.GetWeakPtr(), options.surface_id));
    surfaces_.push_back(std::move(surface));
    return {};
  }

  BackendStartResult Start() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (!configuration_validation_.ok()) {
      return {BackendStartStatus::kRejected,
              configuration_validation_.diagnostic};
    }
    if (state_ != SessionCoordinatorState::kCreated) {
      return {BackendStartStatus::kRejected,
              "Recognition session coordinator has already started."};
    }
    if (!HasActiveSurface()) {
      return {BackendStartStatus::kRejected,
              "Recognition session requires at least one active text surface."};
    }

    negotiated_backend_options_ = options_.backend_options;
    negotiated_backend_options_.continuous = true;
    negotiated_backend_options_.interim_results = false;
    negotiated_backend_options_.max_alternatives = 1;
    for (const SurfaceSubscription& surface : surfaces_) {
      if (surface.completion.has_value()) {
        continue;
      }
      negotiated_backend_options_.interim_results |=
          surface.options.interim_results;
      negotiated_backend_options_.max_alternatives = std::max(
          negotiated_backend_options_.max_alternatives,
          surface.options.max_alternatives);
    }

    for (SurfaceSubscription& surface : surfaces_) {
      if (surface.completion.has_value()) {
        continue;
      }
      if (!surface.dispatcher->Preflight(options_.terminal_output_timeout)) {
        FailBackend(ErrorCode::kOutputStartupFailed,
                    "A required output runner failed startup preflight.");
        return {BackendStartStatus::kRejected,
                "A required output runner failed startup preflight."};
      }
    }

    state_ = SessionCoordinatorState::kStarting;
    callback_mailbox_ = std::make_shared<BackendCallbackMailbox>(
        backend_token_, options_.backend_callback_queue, owner_task_runner_,
        base::BindRepeating(&Impl::DrainBackendCallbacks,
                            weak_factory_.GetWeakPtr()));
    BackendStartResult result = backend_->Start(
        negotiated_backend_options_, backend_token_, callback_mailbox_);
    if (result.status != BackendStartStatus::kPending) {
      FailBackend(ErrorCode::kBackendStartupFailed,
                  result.diagnostic.empty()
                      ? "Recognition backend rejected startup."
                      : result.diagnostic);
      return result;
    }
    backend_started_ = true;
    return result;
  }

  SessionCommandResult StopAndDrain() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ == SessionCoordinatorState::kCompleted) {
      return {SessionCommandStatus::kCompleted, stop_cutoff_session_frame_, {}};
    }
    if (state_ == SessionCoordinatorState::kCompleting ||
        state_ == SessionCoordinatorState::kAborting) {
      return {SessionCommandStatus::kPending, stop_cutoff_session_frame_,
              "Recognition session is already terminating."};
    }
    if (state_ == SessionCoordinatorState::kDraining) {
      return {SessionCommandStatus::kAccepted, stop_cutoff_session_frame_, {}};
    }
    if (state_ == SessionCoordinatorState::kCreated) {
      stop_cutoff_session_frame_ = 0;
      FinishSession(CompletionReason::kDrained,
                    CompletionSuccessClass::kSucceeded,
                    CompletionActor::kSessionOwner, std::nullopt, std::nullopt,
                    {}, /*abort_backend=*/false);
      return {SessionCommandStatus::kAccepted, stop_cutoff_session_frame_, {}};
    }
    if (state_ == SessionCoordinatorState::kStarting) {
      pending_stop_ = true;
      pending_stop_actor_ = CompletionActor::kSessionOwner;
      stop_cutoff_session_frame_ = 0;
      return {SessionCommandStatus::kPending, stop_cutoff_session_frame_, {}};
    }
    if (state_ != SessionCoordinatorState::kAcceptingAudio || !ingress_) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "Recognition session cannot stop from its current state."};
    }
    return BeginDrain(CompletionActor::kSessionOwner);
  }

  SessionCommandResult Abort() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return AbortSession(CompletionActor::kSessionOwner,
                        "Recognition session was aborted by its owner.");
  }

  SessionCommandResult SurfaceStopAndDrain(SurfaceId surface_id) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    SurfaceSubscription* surface = FindSurface(surface_id);
    if (!surface) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "Surface identifier is unknown."};
    }
    if (surface->completion.has_value()) {
      return {SessionCommandStatus::kCompleted, stop_cutoff_session_frame_, {}};
    }
    if (state_ == SessionCoordinatorState::kDraining) {
      return {SessionCommandStatus::kAccepted, stop_cutoff_session_frame_,
              "Surface stop-and-drain is subsumed by the session drain."};
    }
    if (state_ == SessionCoordinatorState::kAborting ||
        state_ == SessionCoordinatorState::kCompleting) {
      return {SessionCommandStatus::kPending, stop_cutoff_session_frame_,
              "Recognition session is already terminating."};
    }
    if (state_ == SessionCoordinatorState::kCompleted) {
      return {SessionCommandStatus::kCompleted, stop_cutoff_session_frame_, {}};
    }
    return {SessionCommandStatus::kIncompatibleSharedStream, std::nullopt,
            "Surface shares the recognition backend stream and has no "
            "independent stop authority."};
  }

  SessionCommandResult SurfaceDetach(SurfaceId surface_id) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    SurfaceSubscription* surface = FindSurface(surface_id);
    if (!surface) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "Surface identifier is unknown."};
    }
    if (surface->completion.has_value()) {
      return {SessionCommandStatus::kCompleted, std::nullopt, {}};
    }

    if (surface->translated_caption_surface) {
      if (surface->translated_caption_surface->pending_final_request_count() !=
          0) {
        surface->final_translation_abandoned = true;
      }
      surface->translated_caption_surface->BeginUpstreamCompletion(
          /*abort=*/true);
      surface->translated_caption_surface->Close();
    }
    EmitSurfaceCompletion(
        *surface, CompletionReason::kDetached,
        CompletionSuccessClass::kCancelled, CompletionActor::kSurfaceOwner,
        std::nullopt, std::nullopt, {});
    MarkTranslationDrainFinished(*surface);

    if (HasActiveSurface()) {
      return {SessionCommandStatus::kAccepted, std::nullopt, {}};
    }

    const bool terminal_path_available =
        surface->completion.has_value() &&
        surface->completion->delivery_status !=
            TerminalDeliveryStatus::kDeliveryImpossible;
    if (!terminal_path_available &&
        state_ != SessionCoordinatorState::kAborting &&
        state_ != SessionCoordinatorState::kCompleting &&
        state_ != SessionCoordinatorState::kCompleted) {
      AbortSession(CompletionActor::kCoordinatorPolicy,
                   "The last text surface detached without a terminal "
                   "delivery path.");
      return {SessionCommandStatus::kAccepted, stop_cutoff_session_frame_, {}};
    }

    switch (state_) {
      case SessionCoordinatorState::kCreated:
        stop_cutoff_session_frame_ = 0;
        FinishSession(CompletionReason::kDrained,
                      CompletionSuccessClass::kSucceeded,
                      CompletionActor::kCoordinatorPolicy, std::nullopt,
                      std::nullopt, {}, /*abort_backend=*/false);
        break;
      case SessionCoordinatorState::kStarting:
        pending_stop_ = true;
        pending_stop_actor_ = CompletionActor::kCoordinatorPolicy;
        stop_cutoff_session_frame_ = 0;
        break;
      case SessionCoordinatorState::kAcceptingAudio:
        if (ingress_) {
          BeginDrain(CompletionActor::kCoordinatorPolicy);
        }
        break;
      case SessionCoordinatorState::kDraining:
      case SessionCoordinatorState::kAborting:
      case SessionCoordinatorState::kCompleting:
      case SessionCoordinatorState::kCompleted:
        break;
    }
    return {SessionCommandStatus::kAccepted, stop_cutoff_session_frame_, {}};
  }

  BackendCommandResult UpdateTranslationTarget(
      SurfaceId surface_id,
      std::string target_language) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    SurfaceSubscription* surface = FindSurface(surface_id);
    if (!surface || !surface->translated_caption_surface) {
      return {BackendCommandStatus::kProtocolError,
              "Surface is not a translated-caption surface."};
    }
    if (surface->completion.has_value() ||
        state_ == SessionCoordinatorState::kDraining ||
        state_ == SessionCoordinatorState::kAborting ||
        state_ == SessionCoordinatorState::kCompleting ||
        state_ == SessionCoordinatorState::kCompleted) {
      return {BackendCommandStatus::kClosed,
              "Translated-caption surface no longer accepts target updates."};
    }
    if (state_ == SessionCoordinatorState::kStarting) {
      return {BackendCommandStatus::kClosed,
              "Translation target update is not ready during startup."};
    }
    TypeValidationResult result =
        surface->translated_caption_surface->UpdateTargetLanguage(
            std::move(target_language));
    if (!result.ok()) {
      return {result.status == TypeValidationStatus::kUnsupported
                  ? BackendCommandStatus::kClosed
                  : BackendCommandStatus::kProtocolError,
              std::move(result.diagnostic)};
    }
    return {BackendCommandStatus::kAccepted, {}};
  }

  BackendCommandResult SetTranslationEnabled(SurfaceId surface_id,
                                             bool enabled) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    SurfaceSubscription* surface = FindSurface(surface_id);
    if (!surface || !surface->translated_caption_surface) {
      return {BackendCommandStatus::kProtocolError,
              "Surface is not a translated-caption surface."};
    }
    if (surface->completion.has_value() ||
        state_ == SessionCoordinatorState::kDraining ||
        state_ == SessionCoordinatorState::kAborting ||
        state_ == SessionCoordinatorState::kCompleting ||
        state_ == SessionCoordinatorState::kCompleted) {
      return {BackendCommandStatus::kClosed,
              "Translated-caption surface no longer accepts enable updates."};
    }
    TypeValidationResult result =
        surface->translated_caption_surface->SetEnabled(enabled);
    if (!result.ok()) {
      return {result.status == TypeValidationStatus::kUnsupported
                  ? BackendCommandStatus::kClosed
                  : BackendCommandStatus::kProtocolError,
              std::move(result.diagnostic)};
    }
    return {BackendCommandStatus::kAccepted, {}};
  }

  BackendCommandResult UpdateContext(RecognitionContextUpdate update) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != SessionCoordinatorState::kAcceptingAudio || !ingress_) {
      return {BackendCommandStatus::kClosed,
              "Context updates require an accepting recognition session."};
    }
    if (reconnect_waiting_) {
      return {BackendCommandStatus::kClosed,
              "Context updates cannot overtake a pending source reconnect."};
    }
    if (pending_context_update_.has_value()) {
      return {BackendCommandStatus::kProtocolError,
              "A recognition-context update is already pending."};
    }
    if (update.update_id == 0 ||
        !ValidateRecognitionContext(update.context).ok()) {
      return {BackendCommandStatus::kProtocolError,
              "Recognition-context update is malformed."};
    }
    BackendCommandResult result = ingress_->QueueContextUpdate(update);
    if (result.status == BackendCommandStatus::kAccepted) {
      pending_context_update_ = std::move(update);
    }
    return result;
  }

  SessionCommandResult HandleSourceEnd(SourceEpochId ending_epoch,
                                       bool clean,
                                       std::string reason) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (pending_source_end_.has_value()) {
      if (pending_source_end_->source_epoch == ending_epoch &&
          pending_source_end_->clean == clean &&
          pending_source_end_->reason == reason) {
        return {SessionCommandStatus::kPending,
                ingress_ ? std::optional<SessionFrameIndex>(
                               ingress_->next_session_frame())
                         : std::nullopt,
                "Source EOF is waiting for the exact backpressured PCM retry."};
      }
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "A different source EOF is already pending."};
    }
    if (state_ != SessionCoordinatorState::kAcceptingAudio || !ingress_ ||
        ingress_->open_source_epoch() != ending_epoch) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "Source EOF does not match the active source epoch."};
    }

    ResolveTerminalSourceBackpressureResult pressure =
        ingress_->ResolveTerminalSourceBackpressure(
            /*discard_blocked_submission=*/false);
    if (pressure.status ==
        TerminalSourceBackpressureStatus::kPendingExactRetry) {
      pending_source_end_ = PendingSourceEnd{ending_epoch, clean,
                                             std::move(reason)};
      return {SessionCommandStatus::kPending, ingress_->next_session_frame(),
              std::move(pressure.diagnostic)};
    }
    if (pressure.status != TerminalSourceBackpressureStatus::kResolved) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              pressure.diagnostic.empty()
                  ? "Source EOF could not resolve ingress backpressure."
                  : std::move(pressure.diagnostic)};
    }

    auto emit_ended = [this, ending_epoch, clean, &reason]() {
      SourceEvent ended;
      ended.kind = SourceEventKind::kEnded;
      ended.source_epoch = ending_epoch;
      ended.session_frame_boundary = ingress_->next_session_frame();
      ended.eof_policy = options_.source_eof_policy;
      ended.clean = clean;
      ended.reason = reason;
      BroadcastSourceEvent(std::move(ended));
    };

    switch (options_.source_eof_policy) {
      case SourceEofPolicy::kStopAndDrain:
        emit_ended();
        return BeginDrain(CompletionActor::kSourcePolicy);
      case SourceEofPolicy::kAwaitReconnect:
        return BeginReconnectWait(ending_epoch, clean, std::move(reason));
      case SourceEofPolicy::kAbort:
        emit_ended();
        return AbortSession(
            CompletionActor::kSourcePolicy,
            reason.empty() ? "PCM source EOF policy aborted recognition."
                           : std::move(reason));
    }
    return {SessionCommandStatus::kInvalidState, std::nullopt,
            "Source EOF policy is invalid."};
  }

  SessionCommandResult HandleSourceError(SourceEpochId source_epoch,
                                         ErrorCode code,
                                         std::string diagnostic) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != SessionCoordinatorState::kAcceptingAudio || !ingress_ ||
        ingress_->open_source_epoch() != source_epoch) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "Source error does not match the active source epoch."};
    }
    if (!IsSourceRuntimeError(code)) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "Error code is not a source-runtime failure."};
    }
    if (diagnostic.empty()) {
      diagnostic = "PCM source reported malformed or unavailable input.";
    }
    if (options_.source_error_policy != SourceErrorPolicy::kAbortSession &&
        (!backend_capabilities_.has_value() ||
         !backend_capabilities_->supports_source_boundaries)) {
      return {SessionCommandStatus::kUnsupported, std::nullopt,
              "Recognition backend cannot preserve a source-error boundary."};
    }

    ResolveTerminalSourceBackpressureResult pressure =
        ingress_->ResolveTerminalSourceBackpressure(
            /*discard_blocked_submission=*/true);
    if (pressure.status != TerminalSourceBackpressureStatus::kResolved) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              pressure.diagnostic.empty()
                  ? "Source error could not resolve ingress backpressure."
                  : std::move(pressure.diagnostic)};
    }
    pending_source_end_.reset();
    observed_source_error_policy_ = options_.source_error_policy;
    const SessionFrameIndex boundary_frame = ingress_->next_session_frame();

    auto emit_source_ended =
        [this, source_epoch, boundary_frame, diagnostic,
         external_drop = pressure.externally_discarded_range]() mutable {
          SourceEvent ended;
          ended.kind = SourceEventKind::kEnded;
          ended.source_epoch = source_epoch;
          ended.session_frame_boundary = boundary_frame;
          ended.eof_policy = options_.source_eof_policy;
          ended.source_error_policy = options_.source_error_policy;
          ended.externally_discarded_range = std::move(external_drop);
          ended.clean = false;
          ended.reason = std::move(diagnostic);
          BroadcastSourceEvent(std::move(ended));
        };

    if (options_.source_error_policy == SourceErrorPolicy::kAbortSession) {
      emit_source_ended();
      state_ = SessionCoordinatorState::kAborting;
      stop_cutoff_session_frame_ = boundary_frame;
      if (callback_mailbox_) {
        callback_mailbox_->Close();
      }
      std::vector<SourceRange> discarded_ranges =
          ingress_->AbortAndTakeDiscardedRanges();
      backend_abort_requested_ = true;
      StreamingError error;
      error.scope = ErrorScope::kSource;
      error.code = code;
      error.diagnostic = std::move(diagnostic);
      error.terminates_surface = true;
      error.terminates_session = true;
      error.source_error_policy = options_.source_error_policy;
      error.source_ranges = discarded_ranges;
      FinishSession(CompletionReason::kErrorTerminated,
                    CompletionSuccessClass::kFailed,
                    CompletionActor::kSourcePolicy, std::move(error),
                    std::nullopt, std::move(discarded_ranges),
                    /*abort_backend=*/false);
      return {SessionCommandStatus::kAccepted, boundary_frame, {}};
    }

    std::vector<SourceRange> discarded_ranges;
    BackendCommandResult boundary;
    if (options_.source_error_policy ==
        SourceErrorPolicy::kDrainThenAwaitReconnect) {
      boundary = ingress_->CloseEpochAndQueueSourceBoundary(
          source_epoch, SourceBoundaryReason::kSourceError);
    } else if (options_.source_error_policy ==
               SourceErrorPolicy::kEndEpochImmediately) {
      EndEpochImmediatelyResult ended =
          ingress_->EndEpochImmediatelyForSourceError(source_epoch);
      discarded_ranges = std::move(ended.discarded_ranges);
      boundary = {ended.status, std::move(ended.diagnostic)};
    } else {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "Source error policy is invalid."};
    }
    if (boundary.status == BackendCommandStatus::kUnsupported) {
      return {SessionCommandStatus::kUnsupported, std::nullopt,
              std::move(boundary.diagnostic)};
    }
    if (boundary.status != BackendCommandStatus::kAccepted) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              std::move(boundary.diagnostic)};
    }
    if (!AppendDiscardedSourceRanges(discarded_ranges)) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "Discarded PCM exceeded its bounded lifetime ledger.");
      return {SessionCommandStatus::kInvalidState, boundary_frame,
              "Discarded PCM exceeded its bounded lifetime ledger."};
    }

    emit_source_ended();
    StreamingError error;
    error.scope = ErrorScope::kSource;
    error.code = code;
    error.diagnostic = diagnostic;
    error.terminates_surface = false;
    error.terminates_session = false;
    error.source_error_policy = options_.source_error_policy;
    error.source_ranges = discarded_ranges;
    const TraceGraphId trace_graph_id = NextTraceGraphId();
    for (SurfaceSubscription& surface : surfaces_) {
      if (!surface.completion.has_value()) {
        EmitToSurface(surface, error, discarded_ranges, trace_graph_id);
      }
    }
    return EnterReconnectWait(
        source_epoch, /*clean=*/false, std::move(diagnostic),
        SourceBoundaryReason::kSourceError, options_.source_error_policy,
        pressure.externally_discarded_range);
  }

  SessionCommandResult BeginReconnectWait(SourceEpochId ending_epoch,
                                          bool clean,
                                          std::string reason) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (options_.source_eof_policy != SourceEofPolicy::kAwaitReconnect) {
      return {SessionCommandStatus::kUnsupported, std::nullopt,
              "Reconnect was not selected when the session started."};
    }
    if (state_ != SessionCoordinatorState::kAcceptingAudio || !ingress_ ||
        reconnect_waiting_) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "Source reconnect wait requires one accepting source epoch."};
    }
    if (!backend_capabilities_.has_value() ||
        !backend_capabilities_->supports_source_boundaries) {
      return {SessionCommandStatus::kUnsupported, std::nullopt,
              "Recognition backend cannot preserve a reconnect boundary."};
    }
    BackendCommandResult boundary =
        ingress_->CloseEpochAndQueueSourceBoundary(
            ending_epoch, SourceBoundaryReason::kReconnect);
    if (boundary.status == BackendCommandStatus::kUnsupported) {
      return {SessionCommandStatus::kUnsupported, std::nullopt,
              std::move(boundary.diagnostic)};
    }
    if (boundary.status != BackendCommandStatus::kAccepted) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              std::move(boundary.diagnostic)};
    }

    SourceEvent ended;
    ended.kind = SourceEventKind::kEnded;
    ended.source_epoch = ending_epoch;
    ended.session_frame_boundary = ingress_->next_session_frame();
    ended.eof_policy = options_.source_eof_policy;
    ended.clean = clean;
    ended.reason = reason;
    BroadcastSourceEvent(std::move(ended));
    return EnterReconnectWait(ending_epoch, clean, std::move(reason),
                              SourceBoundaryReason::kReconnect, std::nullopt,
                              std::nullopt);
  }

  SessionCommandResult EnterReconnectWait(
      SourceEpochId ending_epoch,
      bool clean,
      std::string reason,
      SourceBoundaryReason boundary_reason,
      std::optional<SourceErrorPolicy> source_error_policy,
      std::optional<ExternalSourceRange> externally_discarded_range) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    CHECK_EQ(state_, SessionCoordinatorState::kAcceptingAudio);
    CHECK(ingress_);
    CHECK(!reconnect_waiting_);
    reconnect_waiting_ = true;
    reconnect_boundary_accepted_ = false;
    reconnect_ending_epoch_ = ending_epoch;
    reconnect_boundary_reason_ = boundary_reason;
    SourceEvent event;
    event.kind = SourceEventKind::kReconnectWaiting;
    event.source_epoch = ending_epoch;
    event.session_frame_boundary = ingress_->next_session_frame();
    event.eof_policy = SourceEofPolicy::kAwaitReconnect;
    event.source_error_policy = source_error_policy;
    event.externally_discarded_range =
        std::move(externally_discarded_range);
    event.clean = clean;
    event.reason = std::move(reason);
    BroadcastSourceEvent(std::move(event));
    const uint64_t generation = ++reconnect_generation_;
    reconnect_timer_.Start(
        FROM_HERE, options_.reconnect_timeout,
        base::BindOnce(&Impl::OnReconnectTimeout,
                       weak_factory_.GetWeakPtr(), generation));
    return {SessionCommandStatus::kAccepted, ingress_->next_session_frame(), {}};
  }

  SessionCommandResult ReconnectSource(SourceEpochId source_epoch,
                                       SourceEpochTiming timing) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != SessionCoordinatorState::kAcceptingAudio || !ingress_ ||
        !reconnect_waiting_) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "No source reconnect is pending."};
    }
    if (!reconnect_boundary_accepted_) {
      return {SessionCommandStatus::kPending, ingress_->next_session_frame(),
              "The previous source boundary has not reached the backend."};
    }
    BackendCommandResult opened =
        ingress_->OpenEpoch(source_epoch, std::move(timing));
    if (opened.status != BackendCommandStatus::kAccepted) {
      return {SessionCommandStatus::kInvalidState, ingress_->next_session_frame(),
              std::move(opened.diagnostic)};
    }
    reconnect_timer_.Stop();
    ++reconnect_generation_;
    reconnect_waiting_ = false;
    reconnect_boundary_accepted_ = false;
    SourceEvent event;
    event.kind = SourceEventKind::kReconnected;
    event.source_epoch = source_epoch;
    event.session_frame_boundary = ingress_->next_session_frame();
    event.eof_policy = SourceEofPolicy::kAwaitReconnect;
    event.clean = true;
    event.reason = "A replacement PCM source epoch was attached.";
    BroadcastSourceEvent(std::move(event));
    return {SessionCommandStatus::kAccepted, ingress_->next_session_frame(), {}};
  }

  const PcmStreamDescriptor& pcm_descriptor() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return options_.backend_options.pcm;
  }

  uint64_t max_queued_audio_frames() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return options_.max_queued_audio_frames;
  }

  bool ready_for_source() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return state_ == SessionCoordinatorState::kAcceptingAudio && ingress_;
  }

  SourceEofPolicy source_eof_policy() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return options_.source_eof_policy;
  }

  SourceErrorPolicy source_error_policy() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return options_.source_error_policy;
  }

  BackendCommandResult SetSourceReadyCallback(
      PcmSourceReadyCallback callback) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (!callback) {
      return {BackendCommandStatus::kProtocolError,
              "PCM source readiness callback is empty."};
    }
    if (source_ready_callback_) {
      return {BackendCommandStatus::kProtocolError,
              "PCM source readiness callback is already registered."};
    }
    if (state_ == SessionCoordinatorState::kAcceptingAudio) {
      return std::move(callback).Run();
    }
    if (state_ != SessionCoordinatorState::kCreated &&
        state_ != SessionCoordinatorState::kStarting) {
      return {BackendCommandStatus::kClosed,
              "Recognition session cannot accept a source readiness callback."};
    }
    source_ready_callback_ = std::move(callback);
    return {BackendCommandStatus::kAccepted, {}};
  }

  SessionCommandResult FailSourceAdapterStartup(std::string diagnostic) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != SessionCoordinatorState::kCreated) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "Source adapter startup failure must be reported before backend "
              "startup."};
    }
    if (diagnostic.empty()) {
      diagnostic = "PCM source adapter failed before recognition startup.";
    }
    stop_cutoff_session_frame_ = 0;
    StreamingError error;
    error.scope = ErrorScope::kSource;
    error.code = ErrorCode::kSourceAdapterStartupFailed;
    error.diagnostic = std::move(diagnostic);
    error.terminates_surface = true;
    error.terminates_session = true;
    FinishSession(CompletionReason::kErrorTerminated,
                  CompletionSuccessClass::kFailed,
                  CompletionActor::kSourcePolicy, std::move(error),
                  std::nullopt, {}, /*abort_backend=*/false);
    return {SessionCommandStatus::kAccepted, stop_cutoff_session_frame_, {}};
  }

  SessionCommandResult FailSourceAdapterRuntime(ErrorCode code,
                                                std::string diagnostic) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != SessionCoordinatorState::kAcceptingAudio || !ingress_) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "Source adapter runtime failure requires an accepting session."};
    }
    if (!IsSourceRuntimeError(code)) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              "Error code is not a source-runtime failure."};
    }
    if (diagnostic.empty()) {
      diagnostic = "PCM source adapter can no longer accept audio.";
    }

    stop_cutoff_session_frame_ = ingress_->next_session_frame();
    StreamingError error;
    error.scope = ErrorScope::kSource;
    error.code = code;
    error.diagnostic = std::move(diagnostic);
    error.terminates_surface = true;
    error.terminates_session = true;
    error.source_error_policy = options_.source_error_policy;
    FinishSession(CompletionReason::kErrorTerminated,
                  CompletionSuccessClass::kFailed,
                  CompletionActor::kSourcePolicy, std::move(error),
                  std::nullopt, {}, /*abort_backend=*/true);
    return {SessionCommandStatus::kAccepted, stop_cutoff_session_frame_, {}};
  }

  BackendCommandResult OpenSourceEpoch(SourceEpochId source_epoch,
                                       SourceEpochTiming timing) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != SessionCoordinatorState::kAcceptingAudio || !ingress_) {
      return {BackendCommandStatus::kClosed,
              "PCM source epoch requires an accepting recognition session."};
    }
    if (reconnect_waiting_) {
      SessionCommandResult reconnected =
          ReconnectSource(source_epoch, std::move(timing));
      return {reconnected.status == SessionCommandStatus::kAccepted
                  ? BackendCommandStatus::kAccepted
                  : BackendCommandStatus::kProtocolError,
              std::move(reconnected.diagnostic)};
    }
    BackendCommandResult opened =
        ingress_->OpenEpoch(source_epoch, std::move(timing));
    if (opened.status != BackendCommandStatus::kAccepted) {
      return opened;
    }
    SourceEvent event;
    event.kind = SourceEventKind::kAttached;
    event.source_epoch = source_epoch;
    event.session_frame_boundary = ingress_->next_session_frame();
    event.eof_policy = options_.source_eof_policy;
    event.clean = true;
    event.reason = "A PCM source epoch was attached.";
    BroadcastSourceEvent(std::move(event));
    return opened;
  }

  IngressAcceptResult SubmitAudio(PcmAudioFrame* frame) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != SessionCoordinatorState::kAcceptingAudio || !ingress_) {
      return {AudioSubmitStatus::kClosed,
              frame ? frame->frame_count : 0, 0, std::nullopt,
              "PCM audio requires an accepting recognition session."};
    }
    const std::optional<SourceEpochId> active_source_epoch =
        ingress_->open_source_epoch();
    IngressAcceptResult result = ingress_->Accept(frame);
    if (result.status == AudioSubmitStatus::kAccepted &&
        pending_source_end_.has_value()) {
      owner_task_runner_->PostTask(
          FROM_HERE,
          base::BindOnce(&Impl::ResumePendingSourceEnd,
                         weak_factory_.GetWeakPtr()));
    }
    if (frame && result.status == AudioSubmitStatus::kInvalid &&
        active_source_epoch.has_value()) {
      ErrorCode code = ErrorCode::kMalformedPcm;
      base::CheckedNumeric<size_t> maximum_samples(
          options_.max_queued_audio_frames);
      maximum_samples *= options_.backend_options.pcm.channel_count;
      if (frame->frame_count > options_.max_queued_audio_frames ||
          !maximum_samples.IsValid() ||
          (frame->samples &&
           frame->samples->capacity() > maximum_samples.ValueOrDie())) {
        code = ErrorCode::kBackpressureOverflow;
      }
      SessionCommandResult handled = HandleSourceError(
          *active_source_epoch, code,
          result.diagnostic.empty() ? "PCM source submitted malformed audio."
                                    : result.diagnostic);
      if (handled.status != SessionCommandStatus::kAccepted &&
          handled.status != SessionCommandStatus::kCompleted) {
        StreamingError error;
        error.scope = ErrorScope::kSource;
        error.code = code;
        error.diagnostic = handled.diagnostic.empty()
                               ? "Malformed PCM could not follow the configured "
                                 "source-error policy."
                               : std::move(handled.diagnostic);
        error.terminates_surface = true;
        error.terminates_session = true;
        FinishSession(CompletionReason::kErrorTerminated,
                      CompletionSuccessClass::kFailed,
                      CompletionActor::kSourcePolicy, std::move(error),
                      std::nullopt, {}, /*abort_backend=*/true);
      }
    }
    return result;
  }

  void ResumePendingSourceEnd() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (!pending_source_end_.has_value() ||
        state_ != SessionCoordinatorState::kAcceptingAudio || !ingress_) {
      return;
    }
    PendingSourceEnd pending = std::move(*pending_source_end_);
    pending_source_end_.reset();
    SessionCommandResult result =
        HandleSourceEnd(pending.source_epoch, pending.clean,
                        std::move(pending.reason));
    if (result.status != SessionCommandStatus::kAccepted &&
        result.status != SessionCommandStatus::kPending &&
        result.status != SessionCommandStatus::kCompleted) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  result.diagnostic.empty()
                      ? "Deferred source EOF could not be serialized."
                      : std::move(result.diagnostic));
    }
  }

  uint64_t writable_audio_frames() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return ingress_ ? ingress_->writable_frames() : 0;
  }

  BackendCommandResult RequestAudioWritableNotification(
      uint64_t required_frames) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != SessionCoordinatorState::kAcceptingAudio || !ingress_) {
      return {BackendCommandStatus::kClosed,
              "PCM writable notification requires an accepting session."};
    }
    return ingress_->RequestWritableNotification(required_frames);
  }

  void SetIngressWritableCallback(
      base::RepeatingCallback<void(uint64_t)> callback) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    ingress_writable_callback_ = std::move(callback);
  }

  void SetSourceEpochReadyCallback(PcmSourceEpochReadyCallback callback) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    source_epoch_ready_callback_ = std::move(callback);
  }

  void NotifySourceEpochReady() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (reconnect_waiting_ && reconnect_boundary_accepted_ &&
        source_epoch_ready_callback_) {
      source_epoch_ready_callback_.Run(reconnect_ending_epoch_);
    }
  }

  SessionCoordinatorState state() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return state_;
  }

  bool backend_ready() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return state_ == SessionCoordinatorState::kAcceptingAudio;
  }

  const PcmIngress* pcm_ingress_for_testing() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return ingress_.get();
  }

  std::optional<BackendError> backend_failure() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return backend_failure_;
  }

  std::optional<ErrorCode> surface_failure(SurfaceId surface_id) const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    const SurfaceSubscription* surface = FindSurface(surface_id);
    return surface ? surface->failure : std::nullopt;
  }

  std::optional<SurfaceQueueStats> surface_queue_stats(
      SurfaceId surface_id) const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    const SurfaceSubscription* surface = FindSurface(surface_id);
    return surface ? std::optional(surface->dispatcher->stats()) : std::nullopt;
  }

  std::optional<TerminalJournalRecord> surface_terminal_error(
      SurfaceId surface_id) const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    const SurfaceSubscription* surface = FindSurface(surface_id);
    return surface ? surface->terminal_error : std::nullopt;
  }

  std::optional<TerminalJournalRecord> surface_completion(
      SurfaceId surface_id) const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    const SurfaceSubscription* surface = FindSurface(surface_id);
    return surface ? surface->completion : std::nullopt;
  }

  std::optional<TerminalJournalRecord> session_terminal_error() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return session_terminal_error_;
  }

  std::optional<TerminalJournalRecord> session_completion() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return session_completion_;
  }

  size_t backend_callback_high_water_events() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return callback_mailbox_ ? callback_mailbox_->high_water_events() : 0;
  }

  size_t backend_callback_high_water_bytes() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return callback_mailbox_ ? callback_mailbox_->high_water_bytes() : 0;
  }

 private:
  struct SurfaceSubscription {
    RawTextSurfaceOptions options;
    std::unique_ptr<LiveCaptionStabilizer> caption_stabilizer;
    std::unique_ptr<TranslatedCaptionSurface> translated_caption_surface;
    TextSurfaceSink* sink_identity = nullptr;
    scoped_refptr<base::SequencedTaskRunner> sink_task_runner;
    std::unique_ptr<SurfaceDispatcher> dispatcher;
    uint64_t next_surface_sequence = 1;
    std::optional<ErrorCode> failure;
    std::optional<ErrorCode> normal_output_abandonment_reason;
    std::optional<ErrorCode> terminal_output_abandonment_reason;
    std::optional<TerminalJournalRecord> terminal_boundary;
    std::optional<TerminalJournalRecord> terminal_error;
    std::optional<TerminalJournalRecord> completion;
    bool translation_drain_pending = false;
    bool final_translation_abandoned = false;
    bool session_error_delivery_pending = false;
    bool session_completion_delivery_pending = false;
    std::unique_ptr<base::OneShotTimer> terminal_output_timer;
    std::optional<EventId> terminal_output_attempt_event_id;
  };

  struct PendingSourceEnd {
    SourceEpochId source_epoch = 0;
    bool clean = true;
    std::string reason;
  };

  struct PendingSessionFinish {
    CompletionReason reason = CompletionReason::kErrorTerminated;
    CompletionSuccessClass success_class = CompletionSuccessClass::kFailed;
    CompletionActor actor = CompletionActor::kCoordinatorPolicy;
    std::optional<StreamingError> error;
    std::optional<TimeoutKind> timeout_kind;
    std::vector<SourceRange> discarded_ranges;
    size_t pending_translation_drains = 0;
    bool initializing_translation_drains = true;
  };

  SessionCommandResult AbortSession(CompletionActor actor,
                                    std::string diagnostic) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ == SessionCoordinatorState::kCompleted) {
      return {SessionCommandStatus::kCompleted, stop_cutoff_session_frame_, {}};
    }
    if (state_ == SessionCoordinatorState::kCompleting ||
        state_ == SessionCoordinatorState::kAborting) {
      return {SessionCommandStatus::kPending, stop_cutoff_session_frame_, {}};
    }
    const SessionCoordinatorState previous = state_;
    state_ = SessionCoordinatorState::kAborting;
    pending_source_end_.reset();
    stop_cutoff_session_frame_ =
        ingress_ ? std::optional<SessionFrameIndex>(ingress_->next_session_frame())
                 : std::optional<SessionFrameIndex>(0);
    if (callback_mailbox_) {
      callback_mailbox_->Close();
    }
    std::vector<SourceRange> discarded_ranges;
    if (ingress_) {
      discarded_ranges = ingress_->AbortAndTakeDiscardedRanges();
      backend_abort_requested_ = true;
    } else if (backend_started_ && backend_ && !backend_abort_requested_) {
      backend_abort_requested_ = true;
      backend_->Abort();
    }
    if (previous == SessionCoordinatorState::kCreated ||
        previous == SessionCoordinatorState::kStarting) {
      for (SurfaceSubscription& surface : surfaces_) {
        if (!surface.completion.has_value()) {
          surface.dispatcher->ActivateForImmediateDelivery();
        }
      }
    }
    BroadcastLifecycle(LifecycleEventKind::kAbortRequested, previous, state_,
                       stop_cutoff_session_frame_);
    StreamingError error;
    error.scope = ErrorScope::kRecognition;
    error.code = ErrorCode::kAborted;
    error.diagnostic = std::move(diagnostic);
    error.terminates_surface = true;
    error.terminates_session = true;
    error.source_ranges = discarded_ranges;
    FinishSession(CompletionReason::kAborted,
                  CompletionSuccessClass::kCancelled, actor, std::move(error),
                  std::nullopt, std::move(discarded_ranges),
                  /*abort_backend=*/false);
    return {SessionCommandStatus::kAccepted, stop_cutoff_session_frame_, {}};
  }

  TypeValidationResult ValidateConfiguration() const {
    if (!backend_) {
      return InvalidConfiguration(
          "Recognition session coordinator requires a backend.");
    }
    if (options_.session_id == 0) {
      return InvalidConfiguration("Recognition session identifier is zero.");
    }
    TypeValidationResult pcm =
        ValidateV1PcmCapabilities(options_.backend_options.pcm);
    if (!pcm.ok()) {
      return pcm;
    }
    TypeValidationResult language =
        ValidateLanguageTag(options_.backend_options.primary_language);
    if (!language.ok()) {
      return language;
    }
    if (options_.backend_options.max_alternatives == 0) {
      return InvalidConfiguration(
          "Recognition backend options require at least one alternative.");
    }
    TypeValidationResult context = ValidateRecognitionContext(
        options_.backend_options.initial_context);
    if (!context.ok()) {
      return context;
    }
    if (options_.max_queued_audio_frames == 0) {
      return InvalidConfiguration(
          "Recognition session audio queue must be finite and positive.");
    }
    base::CheckedNumeric<size_t> max_audio_bytes(
        options_.max_queued_audio_frames);
    max_audio_bytes *= options_.backend_options.pcm.channel_count;
    max_audio_bytes *= sizeof(int16_t);
    if (!max_audio_bytes.IsValid()) {
      return InvalidConfiguration(
          "Recognition session audio queue byte bound overflows.");
    }
    if (!options_.backend_stall_timeout.is_positive() ||
        options_.backend_stall_timeout.is_inf()) {
      return InvalidConfiguration(
          "Recognition backend stall timeout must be finite and positive.");
    }
    if (!options_.finalization_timeout.is_positive() ||
        options_.finalization_timeout.is_inf()) {
      return InvalidConfiguration(
          "Recognition finalization timeout must be finite and positive.");
    }
    if (!options_.reconnect_timeout.is_positive() ||
        options_.reconnect_timeout.is_inf()) {
      return InvalidConfiguration(
          "Recognition reconnect timeout must be finite and positive.");
    }
    if (!options_.terminal_output_timeout.is_positive() ||
        options_.terminal_output_timeout.is_inf()) {
      return InvalidConfiguration(
          "Terminal output timeout must be finite and positive.");
    }
    switch (options_.source_eof_policy) {
      case SourceEofPolicy::kStopAndDrain:
      case SourceEofPolicy::kAwaitReconnect:
      case SourceEofPolicy::kAbort:
        break;
      default:
        return InvalidConfiguration("Source EOF policy is invalid.");
    }
    switch (options_.source_error_policy) {
      case SourceErrorPolicy::kAbortSession:
      case SourceErrorPolicy::kDrainThenAwaitReconnect:
      case SourceErrorPolicy::kEndEpochImmediately:
        break;
      default:
        return InvalidConfiguration("Source error policy is invalid.");
    }
    switch (options_.reconnect_timeout_action) {
      case ReconnectTimeoutAction::kStopAndDrain:
      case ReconnectTimeoutAction::kAbort:
        break;
      default:
        return InvalidConfiguration("Reconnect timeout action is invalid.");
    }
    if (options_.max_accepted_source_ranges == 0 ||
        options_.max_submitted_source_ranges == 0 ||
        options_.max_discarded_source_ranges == 0) {
      return InvalidConfiguration(
          "Accepted, submitted, and discarded audio ledgers must be finite "
          "and positive.");
    }
    if (options_.max_discarded_source_ranges <
        options_.max_accepted_source_ranges) {
      return InvalidConfiguration(
          "Discarded-audio history must be able to retain every accepted "
          "range.");
    }
    base::CheckedNumeric<size_t> provenance_ranges(
        options_.max_accepted_source_ranges);
    provenance_ranges += options_.max_submitted_source_ranges;
    provenance_ranges += options_.max_discarded_source_ranges;
    provenance_ranges *= sizeof(SourceRange);
    if (!provenance_ranges.IsValid()) {
      return InvalidConfiguration(
          "Recognition audio provenance ledger byte bound overflows.");
    }
    TypeValidationResult callback_queue =
        ValidateQueueLimits(options_.backend_callback_queue);
    if (!callback_queue.ok()) {
      return callback_queue;
    }
    base::CheckedNumeric<size_t> callback_events(
        options_.backend_callback_queue.max_events);
    ++callback_events;
    base::CheckedNumeric<size_t> callback_bytes(
        options_.backend_callback_queue.max_bytes);
    callback_bytes *= 2;
    if (!callback_events.IsValid() || !callback_bytes.IsValid()) {
      return InvalidConfiguration(
          "Recognition backend callback aggregate bound overflows.");
    }
    return {};
  }

  bool IsSessionRangeSubmitted(SessionFrameIndex first_frame,
                               SessionFrameIndex end_frame) const {
    if (first_frame >= end_frame) {
      return false;
    }
    SessionFrameIndex cursor = first_frame;
    for (const SourceRange& submitted : submitted_source_ranges_) {
      if (submitted.end_session_frame <= cursor) {
        continue;
      }
      if (submitted.first_session_frame > cursor) {
        return false;
      }
      cursor = std::max(cursor, submitted.end_session_frame);
      if (cursor >= end_frame) {
        return true;
      }
    }
    return false;
  }

  bool IsSourceRangeSubmitted(const SourceRange& range) const {
    for (const SourceRange& submitted : submitted_source_ranges_) {
      if (submitted.source_epoch != range.source_epoch ||
          range.first_epoch_frame < submitted.first_epoch_frame ||
          range.end_epoch_frame > submitted.end_epoch_frame ||
          range.first_session_frame < submitted.first_session_frame ||
          range.end_session_frame > submitted.end_session_frame) {
        continue;
      }
      const uint64_t epoch_offset =
          range.first_epoch_frame - submitted.first_epoch_frame;
      const SessionFrameIndex session_offset =
          range.first_session_frame - submitted.first_session_frame;
      if (epoch_offset == session_offset &&
          range.end_epoch_frame - range.first_epoch_frame ==
              range.end_session_frame - range.first_session_frame) {
        return true;
      }
    }
    return false;
  }

  bool AllAcceptedAudioSubmitted() const {
    if (!discarded_source_ranges_.empty()) {
      return false;
    }
    return std::ranges::all_of(
        accepted_source_ranges_, [this](const SourceRange& accepted) {
          return IsSessionRangeSubmitted(accepted.first_session_frame,
                                         accepted.end_session_frame);
        });
  }

  bool AppendDiscardedSourceRanges(
      const std::vector<SourceRange>& discarded_ranges) {
    for (const SourceRange& range : discarded_ranges) {
      if (!AppendCoalescedSourceRange(
              range, options_.max_discarded_source_ranges,
              &discarded_source_ranges_)) {
        return false;
      }
    }
    return true;
  }

  TypeValidationResult ValidateSubmittedAttribution(
      const std::optional<SessionFrameIndex>& audio_start_frame,
      const std::optional<SessionFrameIndex>& audio_end_frame,
      const std::vector<SourceRange>& source_ranges) const {
    if (audio_start_frame.has_value() &&
        !IsSessionRangeSubmitted(*audio_start_frame, *audio_end_frame)) {
      return InvalidConfiguration(
          "Backend result timing references audio not submitted to it.");
    }
    for (const SourceRange& range : source_ranges) {
      if (!IsSourceRangeSubmitted(range)) {
        return InvalidConfiguration(
            "Backend source attribution references audio not submitted to it.");
      }
    }
    return {};
  }

  template <typename Payload>
  std::shared_ptr<const CanonicalEvent> CreateSessionEvent(
      Payload payload,
      TraceGraphId trace_graph_id) {
    if (next_event_id_ == 0 || next_session_sequence_ == 0) {
      return nullptr;
    }
    auto event = std::make_shared<CanonicalEvent>();
    event->envelope.event_id = next_event_id_++;
    event->envelope.session_id = options_.session_id;
    event->envelope.surface_id = 0;
    event->envelope.session_sequence = next_session_sequence_++;
    event->envelope.surface_sequence = 0;
    event->envelope.attribution_status = AttributionStatus::kUnavailable;
    event->envelope.event_created_at_ns =
        base::TimeTicks::Now().since_origin().InNanoseconds();
    event->envelope.trace_graph_id = trace_graph_id;
    event->payload = std::move(payload);
    event->envelope.kind = CanonicalKindForPayload(event->payload);
    if (next_event_id_ == 0 || next_session_sequence_ == 0) {
      return nullptr;
    }
    return event;
  }

  bool FanoutSessionEvent(std::shared_ptr<const CanonicalEvent> event,
                          bool stage_for_startup = false) {
    if (!event) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "Canonical session event identifier overflowed.");
      return false;
    }
    const std::optional<size_t> event_bytes = EstimateCanonicalEventBytes(*event);
    if (!event_bytes.has_value()) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "Canonical session event size overflowed.");
      return false;
    }
    struct FailedFanout {
      SurfaceId surface_id = 0;
      SurfaceEnqueueStatus status = SurfaceEnqueueStatus::kClosed;
    };
    std::vector<FailedFanout> failed;
    for (SurfaceSubscription& surface : surfaces_) {
      if (surface.completion.has_value()) {
        continue;
      }
      const SurfaceEnqueueStatus status =
          stage_for_startup
              ? surface.dispatcher->Stage(event, *event_bytes)
              : surface.dispatcher->Enqueue(event, *event_bytes);
      if (status != SurfaceEnqueueStatus::kAccepted) {
        failed.push_back({surface.options.surface_id, status});
      }
    }
    if (!stage_for_startup &&
        state_ != SessionCoordinatorState::kAborting) {
      for (const FailedFanout& failure : failed) {
        DeferSurfaceOutputFailure(
            failure.surface_id,
            failure.status == SurfaceEnqueueStatus::kOverflow
                ? ErrorCode::kOutputOverflow
                : ErrorCode::kOutputDisconnected,
            "Text surface could not accept a canonical session event.");
      }
    }
    return failed.empty();
  }

  void BroadcastLifecycle(
      LifecycleEventKind kind,
      SessionCoordinatorState previous_state,
      SessionCoordinatorState current_state,
      std::optional<SessionFrameIndex> cutoff) {
    LifecycleEvent event;
    event.kind = kind;
    event.scope = EventScope::kSession;
    event.previous_state = previous_state;
    event.current_state = current_state;
    event.cutoff_session_frame = cutoff;
    FanoutSessionEvent(
        CreateSessionEvent(std::move(event), NextTraceGraphId()));
  }

  void BroadcastSourceEvent(SourceEvent event) {
    FanoutSessionEvent(
        CreateSessionEvent(std::move(event), NextTraceGraphId()));
  }

  SessionCommandResult BeginDrain(CompletionActor actor) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    CHECK_EQ(state_, SessionCoordinatorState::kAcceptingAudio);
    CHECK(ingress_);
    const SessionCoordinatorState previous = state_;
    stop_cutoff_session_frame_ = ingress_->next_session_frame();
    reconnect_timer_.Stop();
    ++reconnect_generation_;
    reconnect_waiting_ = false;
    pending_source_end_.reset();
    state_ = SessionCoordinatorState::kDraining;
    BroadcastLifecycle(LifecycleEventKind::kStopRequested, previous, state_,
                       stop_cutoff_session_frame_);
    BroadcastLifecycle(LifecycleEventKind::kDraining, previous, state_,
                       stop_cutoff_session_frame_);
    BackendCommandResult result = ingress_->RequestEndOfAudio();
    if (result.status != BackendCommandStatus::kAccepted) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  result.diagnostic.empty()
                      ? "PCM ingress rejected stop-and-drain."
                      : std::move(result.diagnostic));
      return {SessionCommandStatus::kInvalidState,
              stop_cutoff_session_frame_,
              "PCM ingress rejected stop-and-drain."};
    }
    drain_actor_ = actor;
    return {SessionCommandStatus::kAccepted, stop_cutoff_session_frame_, {}};
  }

  void OnFinalizationTimeout(uint64_t generation) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (generation != finalization_generation_ ||
        state_ != SessionCoordinatorState::kDraining) {
      return;
    }
    StreamingError error;
    error.scope = ErrorScope::kRecognition;
    error.code = ErrorCode::kFinalizationTimeout;
    error.diagnostic =
        "Recognition backend did not finish before the absolute finalization "
        "deadline.";
    error.terminates_surface = true;
    error.terminates_session = true;
    FinishSession(CompletionReason::kTimeout,
                  CompletionSuccessClass::kFailed,
                  CompletionActor::kTimeoutPolicy, std::move(error),
                  TimeoutKind::kFinalization, {}, /*abort_backend=*/true);
  }

  void OnReconnectTimeout(uint64_t generation) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (generation != reconnect_generation_ || !reconnect_waiting_ ||
        state_ != SessionCoordinatorState::kAcceptingAudio) {
      return;
    }
    StreamingError error;
    error.scope = ErrorScope::kSource;
    error.code = ErrorCode::kReconnectTimeout;
    error.diagnostic =
        "No replacement PCM source arrived before the reconnect deadline.";
    if (options_.reconnect_timeout_action ==
        ReconnectTimeoutAction::kStopAndDrain) {
      error.terminates_surface = false;
      error.terminates_session = false;
      const TraceGraphId trace_graph_id = NextTraceGraphId();
      for (SurfaceSubscription& surface : surfaces_) {
        if (!surface.completion.has_value()) {
          EmitToSurface(surface, error, {}, trace_graph_id);
        }
      }
      if (state_ != SessionCoordinatorState::kAcceptingAudio || !ingress_) {
        return;
      }
      reconnect_waiting_ = false;
      BeginDrain(CompletionActor::kTimeoutPolicy);
      return;
    }
    error.terminates_surface = true;
    error.terminates_session = true;
    FinishSession(CompletionReason::kTimeout,
                  CompletionSuccessClass::kFailed,
                  CompletionActor::kTimeoutPolicy, std::move(error),
                  TimeoutKind::kReconnect, {}, /*abort_backend=*/true);
  }

  void DrainBackendCallbacks(std::vector<QueuedBackendCallback> callbacks,
                             bool overflowed) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    base::WeakPtr<Impl> weak_self = weak_factory_.GetWeakPtr();
    for (QueuedBackendCallback& callback : callbacks) {
      if (state_ == SessionCoordinatorState::kCompleting ||
          state_ == SessionCoordinatorState::kCompleted) {
        break;
      }
      const TraceGraphId trace_graph_id = NextTraceGraphId();
      const TraceNodeId trace_node_id = NextTraceNodeId();
      std::visit(
          [this, trace_graph_id, trace_node_id](auto& payload) {
            HandleBackendCallback(payload, trace_graph_id, trace_node_id);
          },
          callback.payload);
      if (!weak_self) {
        return;
      }
      if (state_ != SessionCoordinatorState::kCompleting &&
          state_ != SessionCoordinatorState::kCompleted && ingress_ &&
          ingress_->backend_failure().has_value()) {
        const BackendError& ingress_failure = *ingress_->backend_failure();
        FailBackend(ingress_failure.code, ingress_failure.diagnostic);
      }
    }
    if (overflowed && state_ != SessionCoordinatorState::kCompleting &&
        state_ != SessionCoordinatorState::kCompleted) {
      FailBackend(ErrorCode::kBackendCallbackOverflow,
                  "Recognition backend callback mailbox overflowed.");
    }
  }

  void HandleBackendCallback(BackendReadyCallback& callback,
                             TraceGraphId trace_graph_id,
                             TraceNodeId trace_node_id) {
    if (state_ != SessionCoordinatorState::kStarting || ingress_) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "Recognition backend emitted duplicate or late readiness.");
      return;
    }
    if (callback.capabilities.max_alternatives <
        negotiated_backend_options_.max_alternatives) {
      FailBackend(ErrorCode::kBackendStartupFailed,
                  "Recognition backend cannot provide requested alternatives.");
      return;
    }
    const bool requires_source_boundaries =
        options_.source_eof_policy == SourceEofPolicy::kAwaitReconnect ||
        options_.source_error_policy ==
            SourceErrorPolicy::kDrainThenAwaitReconnect ||
        options_.source_error_policy ==
            SourceErrorPolicy::kEndEpochImmediately;
    if (requires_source_boundaries &&
        !callback.capabilities.supports_source_boundaries) {
      FailBackend(
          ErrorCode::kBackendStartupFailed,
          "Recognition backend cannot preserve the configured source "
          "boundary.");
      return;
    }
    backend_capabilities_ = callback.capabilities;
    ingress_ = std::make_unique<PcmIngress>(
        negotiated_backend_options_.pcm, options_.max_queued_audio_frames,
        options_.backend_stall_timeout, callback.capabilities, backend_.get(),
        this);
    TypeValidationResult ingress_validation =
        ingress_->configuration_validation();
    if (!ingress_validation.ok()) {
      FailBackend(ErrorCode::kBackendStartupFailed,
                  std::move(ingress_validation.diagnostic));
      return;
    }

    const SessionCoordinatorState previous = state_;
    auto startup_gate = std::make_shared<StartupDeliveryGate>();
    auto started_event = CreateSessionEvent(
        LifecycleEvent{LifecycleEventKind::kStarted, EventScope::kSession,
                       previous, SessionCoordinatorState::kAcceptingAudio,
                       std::nullopt},
        trace_graph_id);
    if (!FanoutSessionEvent(std::move(started_event),
                            /*stage_for_startup=*/true)) {
      startup_gate->Cancel();
      for (SurfaceSubscription& staged_surface : surfaces_) {
        if (!staged_surface.completion.has_value()) {
          staged_surface.dispatcher->CancelStagedStartup();
        }
      }
      FailBackend(ErrorCode::kOutputStartupFailed,
                  "A required output could not stage its started event.");
      return;
    }
    for (SurfaceSubscription& surface : surfaces_) {
      if (surface.completion.has_value()) {
        continue;
      }
      if (surface.dispatcher->Activate(startup_gate) !=
          SurfaceEnqueueStatus::kAccepted) {
        startup_gate->Cancel();
        for (SurfaceSubscription& staged_surface : surfaces_) {
          if (!staged_surface.completion.has_value()) {
            staged_surface.dispatcher->CancelStagedStartup();
          }
        }
        FailBackend(ErrorCode::kOutputStartupFailed,
                    "A required output could not activate started delivery.");
        return;
      }
    }
    state_ = SessionCoordinatorState::kAcceptingAudio;
    if (pending_stop_) {
      pending_stop_ = false;
      source_ready_callback_.Reset();
      startup_gate->Commit();
      BeginDrain(pending_stop_actor_);
      return;
    }
    if (source_ready_callback_) {
      PcmSourceReadyCallback source_callback =
          std::move(source_ready_callback_);
      base::WeakPtr<Impl> weak_self = weak_factory_.GetWeakPtr();
      BackendCommandResult source_started = std::move(source_callback).Run();
      if (!weak_self) {
        startup_gate->Cancel();
        return;
      }
      if (source_started.status != BackendCommandStatus::kAccepted) {
        startup_gate->Cancel();
        for (SurfaceSubscription& staged_surface : surfaces_) {
          if (!staged_surface.completion.has_value()) {
            staged_surface.dispatcher->CancelStagedStartup();
          }
        }
        StreamingError error;
        error.scope = ErrorScope::kSource;
        error.code = ErrorCode::kSourceAdapterStartupFailed;
        error.diagnostic = source_started.diagnostic.empty()
                               ? "PCM source adapter failed during session "
                                 "startup."
                               : std::move(source_started.diagnostic);
        error.terminates_surface = true;
        error.terminates_session = true;
        FinishSession(CompletionReason::kErrorTerminated,
                      CompletionSuccessClass::kFailed,
                      CompletionActor::kSourcePolicy, std::move(error),
                      std::nullopt, {}, /*abort_backend=*/true);
        return;
      }
    }
    startup_gate->Commit();
  }

  void HandleBackendCallback(BackendWritableCallback& callback,
                             TraceGraphId,
                             TraceNodeId) {
    if (!RequireAcceptingCallback("writable")) {
      return;
    }
    ingress_->OnBackendWritable(callback.writable_frames);
  }

  void HandleBackendCallback(BackendResultsCallback& callback,
                             TraceGraphId trace_graph_id,
                             TraceNodeId trace_node_id) {
    if (!RequireAcceptingCallback("result")) {
      return;
    }
    TypeValidationResult validation =
        ValidateBackendResultCallback(callback.results);
    if (!validation.ok()) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  std::move(validation.diagnostic));
      return;
    }
    for (const BackendRecognitionResult& result : callback.results) {
      validation = ValidateSubmittedAttribution(
          result.audio_start_frame, result.audio_end_frame,
          result.source_ranges);
      if (!validation.ok()) {
        FailBackend(ErrorCode::kBackendResultProtocolError,
                    std::move(validation.diagnostic));
        return;
      }
    }

    bool simulated_open_segment = open_segment_id_.has_value();
    for (const BackendRecognitionResult& result : callback.results) {
      if (result.stream_terminal) {
        FailBackend(
            ErrorCode::kBackendResultProtocolError,
            "Continuous shared backend emitted a stream-terminal result.");
        return;
      }
      if (BackendResultHasNoHypothesis(result)) {
        if (simulated_open_segment) {
          FailBackend(
              ErrorCode::kBackendResultProtocolError,
              "Recognition backend emitted no-hypothesis with an open "
              "provisional segment.");
          return;
        }
        continue;
      }
      simulated_open_segment = true;
      if (result.is_final) {
        simulated_open_segment = false;
      }
    }

    std::optional<SessionFrameIndex> candidate_audio_end =
        last_sealed_audio_end_frame_;
    std::optional<SessionFrameIndex> candidate_source_end =
        last_sealed_source_end_frame_;
    for (const BackendRecognitionResult& result : callback.results) {
      if (result.audio_start_frame.has_value() && candidate_audio_end.has_value() &&
          *result.audio_start_frame < *candidate_audio_end) {
        FailBackend(ErrorCode::kBackendResultProtocolError,
                    "Recognition result timing overlaps a sealed segment.");
        return;
      }
      if (!result.source_ranges.empty() && candidate_source_end.has_value() &&
          result.source_ranges.front().first_session_frame <
              *candidate_source_end) {
        FailBackend(ErrorCode::kBackendResultProtocolError,
                    "Recognition source attribution overlaps a sealed segment.");
        return;
      }
      if (result.is_final) {
        if (result.audio_end_frame.has_value()) {
          candidate_audio_end = result.audio_end_frame;
        }
        if (!result.source_ranges.empty()) {
          candidate_source_end =
              result.source_ranges.back().end_session_frame;
        }
      }
    }

    for (const BackendRecognitionResult& result : callback.results) {
      if (BackendResultHasNoHypothesis(result)) {
        NoMatch no_match;
        no_match.reason = BackendNoMatchReason::kNoHypothesis;
        no_match.audio_start_frame = result.audio_start_frame;
        no_match.audio_end_frame = result.audio_end_frame;
        no_match.backend_callback_trace_node_id = trace_node_id;
        for (SurfaceSubscription& surface : surfaces_) {
          EmitToSurface(surface, no_match, result.source_ranges,
                        trace_graph_id);
        }
        if (result.is_final) {
          final_result_observed_ = true;
          if (result.audio_end_frame.has_value()) {
            last_sealed_audio_end_frame_ = result.audio_end_frame;
          }
          if (!result.source_ranges.empty()) {
            last_sealed_source_end_frame_ =
                result.source_ranges.back().end_session_frame;
          }
        }
        continue;
      }
      if (!open_segment_id_.has_value()) {
        if (next_segment_id_ == 0) {
          FailBackend(ErrorCode::kBackendResultProtocolError,
                      "Recognition segment identifier overflowed.");
          return;
        }
        open_segment_id_ = next_segment_id_++;
        last_recognition_segment_id_ = open_segment_id_;
        open_segment_revision_ = 0;
        open_segment_source_ranges_.clear();
      }
      if (open_segment_revision_ == std::numeric_limits<uint64_t>::max()) {
        FailBackend(ErrorCode::kBackendResultProtocolError,
                    "Recognition segment revision overflowed.");
        return;
      }
      ++open_segment_revision_;
      open_segment_source_ranges_ = result.source_ranges;

      RecognitionUpdate update;
      update.segment_id = *open_segment_id_;
      update.revision = open_segment_revision_;
      update.is_final = result.is_final;
      update.hypotheses = result.hypotheses;
      update.audio_start_frame = result.audio_start_frame;
      update.audio_end_frame = result.audio_end_frame;
      update.backend_callback_trace_node_id = trace_node_id;
      for (SurfaceSubscription& surface : surfaces_) {
        if (!result.is_final && !surface.options.interim_results) {
          continue;
        }
        RecognitionUpdate projected = update;
        if (projected.hypotheses.size() >
            surface.options.max_alternatives) {
          projected.hypotheses.resize(surface.options.max_alternatives);
        }
        EmitToSurface(surface, std::move(projected), result.source_ranges,
                      trace_graph_id);
      }

      if (result.is_final) {
        final_result_observed_ = true;
        if (result.audio_end_frame.has_value()) {
          last_sealed_audio_end_frame_ = result.audio_end_frame;
        }
        if (!result.source_ranges.empty()) {
          last_sealed_source_end_frame_ =
              result.source_ranges.back().end_session_frame;
        }
        open_segment_id_.reset();
        open_segment_revision_ = 0;
        open_segment_source_ranges_.clear();
      }
    }
  }

  void HandleBackendCallback(BackendNoMatchCallback& callback,
                             TraceGraphId trace_graph_id,
                             TraceNodeId trace_node_id) {
    if (!RequireAcceptingCallback("no-match")) {
      return;
    }
    TypeValidationResult validation =
        ValidateBackendNoMatch(callback.no_match);
    if (!validation.ok()) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  std::move(validation.diagnostic));
      return;
    }
    validation = ValidateSubmittedAttribution(
        callback.no_match.audio_start_frame, callback.no_match.audio_end_frame,
        callback.no_match.source_ranges);
    if (!validation.ok()) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  std::move(validation.diagnostic));
      return;
    }
    if (open_segment_id_.has_value()) {
      SegmentBoundary boundary;
      boundary.segment_id = *open_segment_id_;
      boundary.last_revision = open_segment_revision_;
      boundary.reason = SegmentBoundaryReason::kSuperseded;
      boundary.next_session_frame = stop_cutoff_session_frame_.value_or(
          ingress_->next_session_frame());
      if (callback.no_match.audio_start_frame.has_value()) {
        boundary.next_session_frame = *callback.no_match.audio_start_frame;
      }
      if (!open_segment_source_ranges_.empty()) {
        boundary.next_session_frame =
            open_segment_source_ranges_.back().end_session_frame;
      }
      for (SurfaceSubscription& surface : surfaces_) {
        if (!surface.completion.has_value()) {
          EmitToSurface(surface, boundary, open_segment_source_ranges_,
                        trace_graph_id);
        }
      }
      open_segment_id_.reset();
      open_segment_revision_ = 0;
      open_segment_source_ranges_.clear();
    }
    NoMatch no_match;
    no_match.reason = callback.no_match.reason;
    no_match.audio_start_frame = callback.no_match.audio_start_frame;
    no_match.audio_end_frame = callback.no_match.audio_end_frame;
    no_match.backend_callback_trace_node_id = trace_node_id;
    for (SurfaceSubscription& surface : surfaces_) {
      EmitToSurface(surface, no_match, callback.no_match.source_ranges,
                    trace_graph_id);
    }
  }

  void HandleBackendCallback(BackendLanguageCallback& callback,
                             TraceGraphId trace_graph_id,
                             TraceNodeId trace_node_id) {
    if (!RequireAcceptingCallback("language")) {
      return;
    }
    TypeValidationResult validation =
        ValidateBackendLanguageUpdate(callback.language);
    if (!validation.ok()) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  std::move(validation.diagnostic));
      return;
    }
    LanguageUpdate language;
    language.language = callback.language.language;
    language.confidence = callback.language.confidence;
    language.confidence_level = callback.language.confidence_level;
    language.application_status = callback.language.application_status;
    language.applies_from_frame = callback.language.applies_from_frame;
    language.applies_from_segment.reset();
    language.backend_callback_trace_node_id = trace_node_id;
    for (SurfaceSubscription& surface : surfaces_) {
      EmitToSurface(surface, language, {}, trace_graph_id);
    }
  }

  void HandleBackendCallback(BackendContextCallback& callback,
                             TraceGraphId trace_graph_id,
                             TraceNodeId trace_node_id) {
    if (!RequireAcceptingCallback("context-update")) {
      return;
    }
    if (!pending_context_update_.has_value() ||
        callback.result.update_id != pending_context_update_->update_id) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "Recognition backend returned an unknown context-update "
                  "identifier.");
      return;
    }
    switch (callback.result.status) {
      case ContextUpdateStatus::kApplied:
      case ContextUpdateStatus::kSubmitted:
      case ContextUpdateStatus::kRejected:
      case ContextUpdateStatus::kUnavailable:
        break;
      default:
        FailBackend(ErrorCode::kBackendResultProtocolError,
                    "Recognition backend returned an invalid context status.");
        return;
    }
    const bool fail_closed = pending_context_update_->fail_closed;
    const bool applied_or_submitted =
        callback.result.status == ContextUpdateStatus::kApplied ||
        callback.result.status == ContextUpdateStatus::kSubmitted;
    const ContextBarrierDisposition disposition =
        applied_or_submitted || !fail_closed
            ? ContextBarrierDisposition::kResume
            : ContextBarrierDisposition::kAbort;
    BackendCommandResult resolved =
        ingress_->ResolveContextUpdate(callback.result, disposition);
    if (resolved.status != BackendCommandStatus::kAccepted) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  resolved.diagnostic.empty()
                      ? "PCM ingress rejected a context-update result."
                      : std::move(resolved.diagnostic));
      return;
    }

    ContextUpdateEvent event;
    event.update_id = callback.result.update_id;
    event.status = callback.result.status;
    event.diagnostic = callback.result.diagnostic;
    event.backend_callback_trace_node_id = trace_node_id;
    pending_context_update_.reset();
    for (SurfaceSubscription& surface : surfaces_) {
      if (!surface.completion.has_value()) {
        EmitToSurface(surface, event, {}, trace_graph_id);
      }
    }
    if (!applied_or_submitted && fail_closed) {
      FailBackend(ErrorCode::kContextUpdateRejected,
                  callback.result.diagnostic.empty()
                      ? "Recognition context update was not applied."
                      : std::move(callback.result.diagnostic));
      return;
    }
    if (!applied_or_submitted) {
      StreamingError error;
      error.scope = ErrorScope::kRecognition;
      error.code = ErrorCode::kContextUpdateRejected;
      error.diagnostic = callback.result.diagnostic.empty()
                             ? "Recognition context update was not applied; "
                               "the previous context remains active."
                             : callback.result.diagnostic;
      error.terminates_surface = false;
      error.terminates_session = false;
      for (SurfaceSubscription& surface : surfaces_) {
        if (!surface.completion.has_value()) {
          EmitToSurface(surface, error, {}, trace_graph_id);
        }
      }
    }
  }

  void HandleBackendCallback(BackendErrorCallback& callback,
                             TraceGraphId,
                             TraceNodeId) {
    FailBackend(callback.error.code, std::move(callback.error.diagnostic));
  }

  void HandleBackendCallback(BackendStoppedCallback& callback,
                             TraceGraphId trace_graph_id,
                             TraceNodeId) {
    if (state_ != SessionCoordinatorState::kDraining || !ingress_ ||
        !ingress_->end_of_audio_accepted()) {
      FailBackend(ErrorCode::kUnexpectedBackendStop,
                  "Recognition backend stopped while the shared stream was "
                  "open.");
      return;
    }
    if (callback.stop.reason != BackendStopReason::kEndOfAudio ||
        callback.stop.endpoint_reason !=
            BackendEndpointReason::kExplicitEndOfAudio) {
      FailBackend(ErrorCode::kUnexpectedBackendStop,
                  "Recognition backend returned the wrong STOP reason or "
                  "endpoint while draining.");
      return;
    }
    if (open_segment_id_.has_value()) {
      SegmentBoundary boundary;
      boundary.segment_id = *open_segment_id_;
      boundary.last_revision = open_segment_revision_;
      boundary.reason = SegmentBoundaryReason::kEndOfAudio;
      boundary.next_session_frame = stop_cutoff_session_frame_.value_or(
          ingress_->next_session_frame());
      for (SurfaceSubscription& surface : surfaces_) {
        if (!surface.completion.has_value()) {
          EmitToSurface(surface, boundary, open_segment_source_ranges_,
                        trace_graph_id);
        }
      }
      open_segment_id_.reset();
      open_segment_revision_ = 0;
      open_segment_source_ranges_.clear();
    }
    backend_stop_observed_ = true;
    finalization_timer_.Stop();
    ++finalization_generation_;
    BroadcastLifecycle(LifecycleEventKind::kBackendStopped,
                       SessionCoordinatorState::kDraining,
                       SessionCoordinatorState::kCompleting,
                       stop_cutoff_session_frame_);
    FinishSession(CompletionReason::kDrained,
                  CompletionSuccessClass::kSucceeded, drain_actor_,
                  std::nullopt, std::nullopt, {},
                  /*abort_backend=*/false);
  }

  void HandleBackendCallback(BackendDisconnectedCallback&,
                             TraceGraphId,
                             TraceNodeId) {
    FailBackend(ErrorCode::kBackendDisconnected,
                "Recognition backend callback endpoint disconnected.");
  }

  bool RequireAcceptingCallback(const char* callback_name) {
    if ((state_ == SessionCoordinatorState::kAcceptingAudio ||
         state_ == SessionCoordinatorState::kDraining) &&
        ingress_) {
      return true;
    }
    FailBackend(ErrorCode::kBackendResultProtocolError,
                std::string("Recognition backend emitted ") + callback_name +
                    " outside an active recognition stream.");
    return false;
  }

  std::shared_ptr<CanonicalEvent> CreateCausalSourceEvent(
      CanonicalEventPayload payload,
      std::vector<SourceRange> source_ranges,
      TraceGraphId trace_graph_id) {
    if (next_event_id_ == 0 || next_session_sequence_ == 0) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "Canonical causal event identifier or sequence overflowed.");
      return nullptr;
    }

    auto event = std::make_shared<CanonicalEvent>();
    event->envelope.event_id = next_event_id_++;
    event->envelope.session_id = options_.session_id;
    event->envelope.surface_id = 0;
    event->envelope.session_sequence = next_session_sequence_++;
    event->envelope.surface_sequence = 0;
    event->envelope.attribution_status =
        source_ranges.empty() ? AttributionStatus::kUnavailable
                              : AttributionStatus::kPartial;
    event->envelope.source_ranges = std::move(source_ranges);
    event->envelope.event_created_at_ns =
        base::TimeTicks::Now().since_origin().InNanoseconds();
    event->envelope.kind = CanonicalKindForPayload(payload);
    event->envelope.trace_graph_id = trace_graph_id;
    event->payload = std::move(payload);
    if (next_event_id_ == 0 || next_session_sequence_ == 0) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "Canonical causal event identifier or sequence overflowed.");
      return nullptr;
    }
    return event;
  }

  std::shared_ptr<CanonicalEvent> CreateSurfaceEvent(
      SurfaceSubscription& surface,
      CanonicalEventPayload payload,
      std::vector<SourceRange> source_ranges,
      TraceGraphId trace_graph_id) {
    std::optional<CanonicalEventEnvelope> envelope =
        CreateEnvelope(surface, std::move(source_ranges), trace_graph_id,
                       CanonicalKindForPayload(payload));
    if (!envelope.has_value()) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "Canonical event identifier or sequence overflowed.");
      return nullptr;
    }

    auto event = std::make_shared<CanonicalEvent>();
    event->envelope = std::move(*envelope);
    event->payload = std::move(payload);
    return event;
  }

  bool EnqueueSurfaceEvent(SurfaceSubscription& surface,
                           std::shared_ptr<const CanonicalEvent> event,
                           bool stage_for_startup) {
    const std::optional<size_t> event_bytes =
        event ? EstimateCanonicalEventBytes(*event) : std::nullopt;
    if (!event_bytes.has_value()) {
      if (!stage_for_startup) {
        DeferSurfaceOutputFailure(
            surface.options.surface_id, ErrorCode::kOutputOverflow,
            "Canonical event size overflowed the surface queue accounting.");
      }
      return false;
    }
    const SurfaceEnqueueStatus status =
        stage_for_startup
            ? surface.dispatcher->Stage(std::move(event), *event_bytes)
            : surface.dispatcher->Enqueue(std::move(event), *event_bytes);
    switch (status) {
      case SurfaceEnqueueStatus::kAccepted:
        return true;
      case SurfaceEnqueueStatus::kOverflow:
        if (!stage_for_startup) {
          DeferSurfaceOutputFailure(
              surface.options.surface_id, ErrorCode::kOutputOverflow,
              "Text surface exceeded its bounded normal output queue.");
        }
        return false;
      case SurfaceEnqueueStatus::kDisconnected:
      case SurfaceEnqueueStatus::kClosed:
        if (!stage_for_startup) {
          DeferSurfaceOutputFailure(
              surface.options.surface_id, ErrorCode::kOutputDisconnected,
              "Text surface output runner disconnected.");
        }
        return false;
    }
  }

  template <typename Payload>
  bool EmitUntransformedToSurface(SurfaceSubscription& surface,
                                  Payload payload,
                                  std::vector<SourceRange> source_ranges,
                                  TraceGraphId trace_graph_id,
                                  bool stage_for_startup = false) {
    if (surface.failure.has_value()) {
      return false;
    }
    std::shared_ptr<CanonicalEvent> event = CreateSurfaceEvent(
        surface, CanonicalEventPayload(std::move(payload)),
        std::move(source_ranges), trace_graph_id);
    return event && EnqueueSurfaceEvent(surface, std::move(event),
                                        stage_for_startup);
  }

  bool EmitToSurface(SurfaceSubscription& surface,
                     RecognitionUpdate payload,
                     std::vector<SourceRange> source_ranges,
                     TraceGraphId trace_graph_id,
                     bool stage_for_startup = false) {
    if (surface.failure.has_value()) {
      return false;
    }
    if (!surface.caption_stabilizer) {
      std::shared_ptr<CanonicalEvent> event = CreateSurfaceEvent(
          surface, CanonicalEventPayload(std::move(payload)),
          std::move(source_ranges), trace_graph_id);
      return event && EnqueueSurfaceEvent(surface, std::move(event),
                                          stage_for_startup);
    }

    std::shared_ptr<CanonicalEvent> source_event = CreateCausalSourceEvent(
        CanonicalEventPayload(std::move(payload)), std::move(source_ranges),
        trace_graph_id);
    if (!source_event) {
      return false;
    }
    LiveCaptionStabilizerUpdate update =
        surface.caption_stabilizer->Apply(*source_event);
    switch (update.status) {
      case LiveCaptionStabilizerStatus::kEmitted: {
        if (!update.revision.has_value()) {
          FailBackend(ErrorCode::kBackendResultProtocolError,
                      "Live Caption emitted no caption revision payload.");
          return false;
        }
        std::shared_ptr<CanonicalEvent> caption_event =
            surface.translated_caption_surface
                ? CreateCausalSourceEvent(
                      CanonicalEventPayload(std::move(*update.revision)),
                      source_event->envelope.source_ranges, trace_graph_id)
                : CreateSurfaceEvent(
                      surface, CanonicalEventPayload(std::move(*update.revision)),
                      source_event->envelope.source_ranges, trace_graph_id);
        if (!caption_event) {
          return false;
        }
        caption_event->causal_parent = source_event;
        if (!surface.translated_caption_surface) {
          return EnqueueSurfaceEvent(surface, std::move(caption_event),
                                     stage_for_startup);
        }
        const TranslatedCaptionInputStatus status =
            surface.translated_caption_surface->OnCaptionEvent(caption_event);
        return status == TranslatedCaptionInputStatus::kAccepted ||
               status == TranslatedCaptionInputStatus::kSuppressed;
      }
      case LiveCaptionStabilizerStatus::kUnchanged:
        return true;
      case LiveCaptionStabilizerStatus::kSegmentLimit:
        if (!update.error.has_value()) {
          FailBackend(ErrorCode::kBackendResultProtocolError,
                      "Live Caption segment limit omitted its typed error.");
          return false;
        }
        TerminateSurfaceFailure(
            surface, update.error->scope, update.error->code,
            CompletionActor::kStabilizer, std::move(update.error->diagnostic),
            std::move(update.error->source_ranges), std::nullopt, std::nullopt,
            source_event);
        return false;
      case LiveCaptionStabilizerStatus::kInvalid:
        FailBackend(ErrorCode::kBackendResultProtocolError,
                    update.diagnostic.empty()
                        ? "Live Caption rejected a canonical recognition event."
                        : std::move(update.diagnostic));
        return false;
      case LiveCaptionStabilizerStatus::kBoundaryApplied:
      case LiveCaptionStabilizerStatus::kIgnored:
        FailBackend(ErrorCode::kBackendResultProtocolError,
                    "Live Caption returned an invalid recognition outcome.");
        return false;
    }
  }

  bool EmitToSurface(SurfaceSubscription& surface,
                     LanguageUpdate payload,
                     std::vector<SourceRange> source_ranges,
                     TraceGraphId trace_graph_id,
                     bool stage_for_startup = false) {
    if (surface.failure.has_value()) {
      return false;
    }
    std::shared_ptr<CanonicalEvent> event = CreateSurfaceEvent(
        surface, CanonicalEventPayload(std::move(payload)),
        std::move(source_ranges), trace_graph_id);
    if (!event) {
      return false;
    }
    if (surface.caption_stabilizer) {
      LiveCaptionStabilizerUpdate update =
          surface.caption_stabilizer->Apply(*event);
      if (update.status != LiveCaptionStabilizerStatus::kIgnored) {
        FailBackend(ErrorCode::kBackendResultProtocolError,
                    update.diagnostic.empty()
                        ? "Live Caption rejected a canonical language event."
                        : std::move(update.diagnostic));
        return false;
      }
    }
    if (!surface.translated_caption_surface) {
      return EnqueueSurfaceEvent(surface, std::move(event), stage_for_startup);
    }
    const LanguageUpdate* language =
        std::get_if<LanguageUpdate>(&event->payload);
    CHECK(language);
    const std::string language_tag = language->language;
    if (!EnqueueSurfaceEvent(surface, event, stage_for_startup)) {
      return false;
    }
    if (language->application_status != LanguageApplicationStatus::kApplied) {
      return true;
    }
    TypeValidationResult validation =
        surface.translated_caption_surface->ObserveSourceLanguage(language_tag,
                                                                  event);
    if (!validation.ok()) {
      TerminateSurfaceFailure(
          surface, ErrorScope::kTranslation, ErrorCode::kTranslatorFailed,
          CompletionActor::kTranslator, std::move(validation.diagnostic),
          event->envelope.source_ranges, std::nullopt, std::nullopt, event);
      return false;
    }
    return true;
  }

  bool EmitToSurface(SurfaceSubscription& surface,
                     SegmentBoundary payload,
                     std::vector<SourceRange> source_ranges,
                     TraceGraphId trace_graph_id,
                     bool stage_for_startup = false) {
    if (surface.failure.has_value()) {
      return false;
    }
    if (!surface.caption_stabilizer) {
      std::shared_ptr<CanonicalEvent> event = CreateSurfaceEvent(
          surface, CanonicalEventPayload(std::move(payload)),
          std::move(source_ranges), trace_graph_id);
      return event && EnqueueSurfaceEvent(surface, std::move(event),
                                          stage_for_startup);
    }
    std::shared_ptr<CanonicalEvent> source_event = CreateCausalSourceEvent(
        CanonicalEventPayload(std::move(payload)), std::move(source_ranges),
        trace_graph_id);
    if (!source_event) {
      return false;
    }

    LiveCaptionStabilizerUpdate update =
        surface.caption_stabilizer->Apply(*source_event);
    if (update.status == LiveCaptionStabilizerStatus::kInvalid) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  update.diagnostic.empty()
                      ? "Live Caption rejected a canonical segment boundary."
                      : std::move(update.diagnostic));
      return false;
    }
    if (update.status != LiveCaptionStabilizerStatus::kBoundaryApplied) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "Live Caption returned an invalid boundary outcome.");
      return false;
    }
    if (!update.boundary.has_value()) {
      return true;
    }
    std::shared_ptr<CanonicalEvent> boundary_event =
        surface.translated_caption_surface
            ? CreateCausalSourceEvent(
                  CanonicalEventPayload(std::move(*update.boundary)),
                  source_event->envelope.source_ranges, trace_graph_id)
            : CreateSurfaceEvent(
                  surface, CanonicalEventPayload(std::move(*update.boundary)),
                  source_event->envelope.source_ranges, trace_graph_id);
    if (!boundary_event) {
      return false;
    }
    boundary_event->causal_parent = source_event;
    if (!surface.translated_caption_surface) {
      return EnqueueSurfaceEvent(surface, std::move(boundary_event),
                                 stage_for_startup);
    }
    const TranslatedCaptionInputStatus status =
        surface.translated_caption_surface->OnCaptionBoundary(boundary_event);
    return status == TranslatedCaptionInputStatus::kAccepted ||
           status == TranslatedCaptionInputStatus::kSuppressed;
  }

  template <typename Payload>
  bool EmitToSurface(SurfaceSubscription& surface,
                     Payload payload,
                     std::vector<SourceRange> source_ranges,
                     TraceGraphId trace_graph_id,
                     bool stage_for_startup = false) {
    return EmitUntransformedToSurface(
        surface, std::move(payload), std::move(source_ranges), trace_graph_id,
        stage_for_startup);
  }

  std::optional<CanonicalEventEnvelope> CreateEnvelope(
      SurfaceSubscription& surface,
      std::vector<SourceRange> source_ranges,
      TraceGraphId trace_graph_id,
      CanonicalEventKind kind) {
    if (next_event_id_ == 0 || next_session_sequence_ == 0 ||
        surface.next_surface_sequence == 0) {
      return std::nullopt;
    }
    CanonicalEventEnvelope envelope;
    envelope.event_id = next_event_id_++;
    envelope.session_id = options_.session_id;
    envelope.surface_id = surface.options.surface_id;
    envelope.session_sequence = next_session_sequence_++;
    envelope.surface_sequence = surface.next_surface_sequence++;
    envelope.attribution_status = source_ranges.empty()
                                      ? AttributionStatus::kUnavailable
                                      : AttributionStatus::kPartial;
    envelope.source_ranges = std::move(source_ranges);
    envelope.event_created_at_ns =
        base::TimeTicks::Now().since_origin().InNanoseconds();
    envelope.kind = kind;
    envelope.trace_graph_id = trace_graph_id;
    if (next_event_id_ == 0 || next_session_sequence_ == 0 ||
        surface.next_surface_sequence == 0) {
      return std::nullopt;
    }
    return envelope;
  }

  std::optional<EventId> EmitTerminalError(
      SurfaceSubscription& surface,
      const StreamingError& error,
      TraceGraphId trace_graph_id,
      std::shared_ptr<const CanonicalEvent> causal_parent = nullptr) {
    StreamingError bounded_error = error;
    bounded_error.diagnostic =
        BoundedTerminalDiagnostic(std::move(bounded_error.diagnostic));
    CanonicalEventPayload payload(bounded_error);
    std::optional<CanonicalEventEnvelope> envelope =
        CreateEnvelope(surface, bounded_error.source_ranges, trace_graph_id,
                       CanonicalEventKind::kError);
    if (!envelope.has_value()) {
      return std::nullopt;
    }
    auto event = std::make_shared<CanonicalEvent>();
    event->envelope = std::move(*envelope);
    event->payload = std::move(payload);
    event->causal_parent = std::move(causal_parent);
    const EventId event_id = event->envelope.event_id;
    surface.terminal_error = TerminalJournalRecord{
        event, TerminalDeliveryStatus::kGenerated};
    return event_id;
  }

  void EmitSurfaceCompletion(
      SurfaceSubscription& surface,
      CompletionReason reason,
      CompletionSuccessClass success_class,
      CompletionActor actor,
      std::optional<TimeoutKind> timeout_kind,
      std::optional<EventId> terminal_error_event_id,
      const std::vector<SourceRange>& discarded_ranges) {
    if (surface.completion.has_value()) {
      return;
    }
    CompletionEvent completion;
    completion.scope = EventScope::kSurface;
    completion.reason = reason;
    completion.terminal_error_event_id = terminal_error_event_id;
    completion.timeout_kind = timeout_kind;
    completion.success_class = success_class;
    completion.initiating_actor = actor;
    completion.cutoff_session_frame = stop_cutoff_session_frame_;
    completion.source_error_policy = observed_source_error_policy_;
    completion.accepted_source_ranges = accepted_source_ranges_;
    completion.all_accepted_audio_submitted = AllAcceptedAudioSubmitted();
    completion.final_result_observed = final_result_observed_;
    completion.final_translation_abandoned =
        surface.final_translation_abandoned;
    completion.normal_output_abandoned =
        surface.normal_output_abandonment_reason.has_value();
    completion.terminal_output_abandoned =
        surface.terminal_output_abandonment_reason.has_value();
    completion.abandonment_reason =
        surface.normal_output_abandonment_reason.has_value()
            ? surface.normal_output_abandonment_reason
            : surface.terminal_output_abandonment_reason;
    completion.last_recognition_segment_id = last_recognition_segment_id_;
    completion.last_sequence = surface.next_surface_sequence;
    completion.discarded_source_ranges = discarded_source_ranges_;

    CanonicalEventPayload payload(std::move(completion));
    std::optional<CanonicalEventEnvelope> envelope = CreateEnvelope(
        surface, {}, NextTraceGraphId(), CanonicalEventKind::kCompletion);
    if (!envelope.has_value()) {
      return;
    }
    auto event = std::make_shared<CanonicalEvent>();
    event->envelope = std::move(*envelope);
    event->payload = std::move(payload);
    surface.completion = TerminalJournalRecord{
        event, TerminalDeliveryStatus::kGenerated};
    const std::optional<size_t> event_bytes =
        EstimateCanonicalEventBytes(*event);
    const std::optional<size_t> boundary_bytes =
        surface.terminal_boundary.has_value() &&
                surface.terminal_boundary->event
            ? EstimateCanonicalEventBytes(*surface.terminal_boundary->event)
            : std::optional<size_t>();
    const bool matching_error =
        terminal_error_event_id.has_value() &&
        surface.terminal_error.has_value() && surface.terminal_error->event &&
        surface.terminal_error->event->envelope.event_id ==
            *terminal_error_event_id;
    const std::optional<size_t> error_bytes =
        matching_error
            ? EstimateCanonicalEventBytes(*surface.terminal_error->event)
            : std::optional<size_t>();
    const bool invalid_terminal_sequence =
        !event_bytes.has_value() ||
        (surface.terminal_boundary.has_value() &&
         (!boundary_bytes.has_value() || !matching_error)) ||
        (matching_error && !error_bytes.has_value());
    if (invalid_terminal_sequence) {
      surface.terminal_output_abandonment_reason = ErrorCode::kOutputOverflow;
      CompletionEvent* completion_payload =
          std::get_if<CompletionEvent>(&event->payload);
      CHECK(completion_payload);
      completion_payload->terminal_output_abandoned = true;
      if (!completion_payload->abandonment_reason.has_value()) {
        completion_payload->abandonment_reason = ErrorCode::kOutputOverflow;
      }
      surface.completion->delivery_status =
          TerminalDeliveryStatus::kDeliveryImpossible;
      if (surface.terminal_boundary.has_value()) {
        surface.terminal_boundary->delivery_status =
            TerminalDeliveryStatus::kDeliveryImpossible;
      }
      if (surface.terminal_error.has_value()) {
        surface.terminal_error->delivery_status =
            TerminalDeliveryStatus::kDeliveryImpossible;
      }
      return;
    }
    surface.dispatcher->ActivateForTerminalDelivery();
    SurfaceEnqueueStatus status;
    if (surface.terminal_boundary.has_value()) {
      status = surface.dispatcher->EnqueueTerminalSequence(
          surface.terminal_boundary->event, *boundary_bytes,
          surface.terminal_error->event, *error_bytes, event, *event_bytes);
      surface.terminal_boundary->delivery_status =
          status == SurfaceEnqueueStatus::kAccepted
              ? TerminalDeliveryStatus::kQueued
              : TerminalDeliveryStatus::kDeliveryImpossible;
      surface.terminal_error->delivery_status =
          status == SurfaceEnqueueStatus::kAccepted
              ? TerminalDeliveryStatus::kQueued
              : TerminalDeliveryStatus::kDeliveryImpossible;
    } else if (matching_error) {
      status = surface.dispatcher->EnqueueTerminalPair(
          surface.terminal_error->event, *error_bytes, event, *event_bytes);
      surface.terminal_error->delivery_status =
          status == SurfaceEnqueueStatus::kAccepted
              ? TerminalDeliveryStatus::kQueued
              : TerminalDeliveryStatus::kDeliveryImpossible;
    } else {
      status = surface.dispatcher->EnqueueTerminal(
          event, *event_bytes, TerminalSlot::kCompletion);
    }
    surface.completion->delivery_status =
        status == SurfaceEnqueueStatus::kAccepted
            ? TerminalDeliveryStatus::kQueued
            : TerminalDeliveryStatus::kDeliveryImpossible;
    if (status != SurfaceEnqueueStatus::kAccepted) {
      const ErrorCode abandonment_reason =
          surface.normal_output_abandonment_reason.value_or(
              status == SurfaceEnqueueStatus::kOverflow
                  ? ErrorCode::kOutputOverflow
                  : ErrorCode::kOutputDisconnected);
      surface.terminal_output_abandonment_reason = abandonment_reason;
      CompletionEvent* completion_payload =
          std::get_if<CompletionEvent>(&event->payload);
      CHECK(completion_payload);
      completion_payload->terminal_output_abandoned = true;
      if (!completion_payload->abandonment_reason.has_value()) {
        completion_payload->abandonment_reason = abandonment_reason;
      }
    }
  }

  void ArmTerminalOutputTimeout(SurfaceSubscription& surface,
                                EventId event_id) {
    if (!surface.terminal_output_timer) {
      return;
    }
    surface.terminal_output_timer->Stop();
    surface.terminal_output_attempt_event_id = event_id;
    surface.terminal_output_timer->Start(
        FROM_HERE, options_.terminal_output_timeout,
        base::BindOnce(&Impl::OnTerminalOutputTimeout,
                       weak_factory_.GetWeakPtr(), surface.options.surface_id,
                       event_id));
  }

  void OnTerminalOutputTimeout(SurfaceId surface_id, EventId event_id) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    SurfaceSubscription* surface = FindSurface(surface_id);
    if (!surface || surface->terminal_output_attempt_event_id != event_id) {
      return;
    }
    surface->terminal_output_attempt_event_id.reset();
    surface->terminal_output_abandonment_reason = ErrorCode::kOutputDeadline;
    bool incomplete = false;
    for (TerminalJournalRecord* record :
         {surface->terminal_boundary ? &*surface->terminal_boundary : nullptr,
          surface->terminal_error ? &*surface->terminal_error : nullptr,
          surface->completion ? &*surface->completion : nullptr}) {
      if (record && record->delivery_status != TerminalDeliveryStatus::kDelivered &&
          record->delivery_status !=
              TerminalDeliveryStatus::kDeliveryImpossible) {
        record->delivery_status = TerminalDeliveryStatus::kDeliveryImpossible;
        incomplete = true;
      }
    }
    if (surface->session_error_delivery_pending) {
      surface->session_error_delivery_pending = false;
      CHECK_GT(session_error_pending_deliveries_, 0u);
      --session_error_pending_deliveries_;
      if (session_error_pending_deliveries_ == 0 &&
          session_terminal_error_.has_value() &&
          session_terminal_error_->delivery_status !=
              TerminalDeliveryStatus::kDelivered) {
        session_terminal_error_->delivery_status =
            TerminalDeliveryStatus::kDeliveryImpossible;
      }
      incomplete = true;
    }
    if (surface->session_completion_delivery_pending) {
      surface->session_completion_delivery_pending = false;
      CHECK_GT(session_completion_pending_deliveries_, 0u);
      --session_completion_pending_deliveries_;
      if (session_completion_pending_deliveries_ == 0 &&
          session_completion_.has_value() &&
          session_completion_->delivery_status !=
              TerminalDeliveryStatus::kDelivered) {
        session_completion_->delivery_status =
            TerminalDeliveryStatus::kDeliveryImpossible;
      }
      incomplete = true;
    }
    if (incomplete) {
      surface->dispatcher->Close();
    }
  }

  void CreateSessionCompletion(
      CompletionReason reason,
      CompletionSuccessClass success_class,
      CompletionActor actor,
      std::optional<TimeoutKind> timeout_kind,
      std::optional<EventId> terminal_error_event_id,
      const std::vector<SourceRange>& discarded_ranges) {
    if (session_completion_.has_value() || next_event_id_ == 0 ||
        next_session_sequence_ == 0) {
      return;
    }
    CompletionEvent completion;
    completion.scope = EventScope::kSession;
    completion.reason = reason;
    completion.terminal_error_event_id = terminal_error_event_id;
    completion.timeout_kind = timeout_kind;
    completion.success_class = success_class;
    completion.initiating_actor = actor;
    completion.cutoff_session_frame = stop_cutoff_session_frame_;
    completion.source_error_policy = observed_source_error_policy_;
    completion.accepted_source_ranges = accepted_source_ranges_;
    completion.all_accepted_audio_submitted = AllAcceptedAudioSubmitted();
    completion.final_result_observed = final_result_observed_;
    completion.final_translation_abandoned = std::ranges::any_of(
        surfaces_, [](const SurfaceSubscription& surface) {
          return surface.final_translation_abandoned;
        });
    for (const SurfaceSubscription& surface : surfaces_) {
      completion.normal_output_abandoned |=
          surface.normal_output_abandonment_reason.has_value();
      completion.terminal_output_abandoned |=
          surface.terminal_output_abandonment_reason.has_value();
      if (!completion.abandonment_reason.has_value()) {
        completion.abandonment_reason =
            surface.normal_output_abandonment_reason.has_value()
                ? surface.normal_output_abandonment_reason
                : surface.terminal_output_abandonment_reason;
      }
    }
    completion.last_recognition_segment_id = last_recognition_segment_id_;
    completion.last_sequence = next_session_sequence_;
    completion.discarded_source_ranges = discarded_source_ranges_;

    auto event = std::make_shared<CanonicalEvent>();
    event->envelope.event_id = next_event_id_++;
    event->envelope.session_id = options_.session_id;
    event->envelope.surface_id = 0;
    event->envelope.session_sequence = next_session_sequence_++;
    event->envelope.surface_sequence = 0;
    event->envelope.event_created_at_ns =
        base::TimeTicks::Now().since_origin().InNanoseconds();
    event->envelope.kind = CanonicalEventKind::kCompletion;
    event->envelope.trace_graph_id = NextTraceGraphId();
    event->payload = std::move(completion);
    session_completion_ = TerminalJournalRecord{
        std::move(event), TerminalDeliveryStatus::kGenerated};
  }

  void DeliverSessionTerminalEvents() {
    if (!session_completion_.has_value() || !session_completion_->event) {
      return;
    }
    const std::optional<size_t> completion_bytes =
        EstimateCanonicalEventBytes(*session_completion_->event);
    const std::optional<size_t> error_bytes =
        session_terminal_error_.has_value() && session_terminal_error_->event
            ? EstimateCanonicalEventBytes(*session_terminal_error_->event)
            : std::optional<size_t>();
    if (!completion_bytes.has_value() ||
        (session_terminal_error_.has_value() && !error_bytes.has_value())) {
      session_completion_->delivery_status =
          TerminalDeliveryStatus::kDeliveryImpossible;
      if (session_terminal_error_.has_value()) {
        session_terminal_error_->delivery_status =
            TerminalDeliveryStatus::kDeliveryImpossible;
      }
      return;
    }

    for (SurfaceSubscription& surface : surfaces_) {
      surface.dispatcher->ActivateForTerminalDelivery();
      SurfaceEnqueueStatus status;
      if (session_terminal_error_.has_value() &&
          session_terminal_error_->event) {
        status = surface.dispatcher->EnqueueTerminalPair(
            session_terminal_error_->event, *error_bytes,
            session_completion_->event, *completion_bytes);
      } else {
        status = surface.dispatcher->EnqueueTerminal(
            session_completion_->event, *completion_bytes,
            TerminalSlot::kCompletion);
      }
      if (status == SurfaceEnqueueStatus::kAccepted) {
        surface.session_completion_delivery_pending = true;
        ++session_completion_pending_deliveries_;
        if (session_terminal_error_.has_value()) {
          surface.session_error_delivery_pending = true;
          ++session_error_pending_deliveries_;
          session_terminal_error_->delivery_status =
              TerminalDeliveryStatus::kQueued;
        }
        session_completion_->delivery_status = TerminalDeliveryStatus::kQueued;
      }
    }
    if (session_completion_pending_deliveries_ == 0) {
      session_completion_->delivery_status =
          TerminalDeliveryStatus::kDeliveryImpossible;
    }
    if (session_terminal_error_.has_value() &&
        session_error_pending_deliveries_ == 0) {
      session_terminal_error_->delivery_status =
          TerminalDeliveryStatus::kDeliveryImpossible;
    }
  }

  void FinalizeTranslatedSurfaceForSessionFinish(
      SurfaceSubscription& surface,
      const TranslationDrainResult& drain_result) {
    CHECK(pending_session_finish_.has_value());
    if (surface.completion.has_value()) {
      return;
    }
    const PendingSessionFinish& finish = *pending_session_finish_;
    if (drain_result.failed) {
      const CaptionRevision* source_caption =
          drain_result.source_event
              ? std::get_if<CaptionRevision>(
                    &drain_result.source_event->payload)
              : nullptr;
      const bool valid_code =
          drain_result.error_code == ErrorCode::kTranslationQueueOverflow ||
          drain_result.error_code == ErrorCode::kTranslatorFailed ||
          drain_result.error_code == ErrorCode::kTranslatorTextEncoding;
      const bool valid_terminal_boundary =
          !drain_result.terminal_boundary.has_value() ||
          (drain_result.request.has_value() && source_caption &&
           drain_result.terminal_boundary->segment_id ==
               drain_result.request->translated_segment_id &&
           drain_result.terminal_boundary->last_revision != 0 &&
           drain_result.terminal_boundary->reason ==
               SegmentBoundaryReason::kSurfacePolicy &&
           drain_result.terminal_boundary->next_session_frame ==
               source_caption->audio_end_frame.value_or(0));
      const bool exact_error =
          valid_code && valid_terminal_boundary &&
          drain_result.request.has_value() && drain_result.source_event &&
          source_caption && drain_result.trace_graph_id != 0 &&
          drain_result.source_event->envelope.session_id ==
              options_.session_id &&
          drain_result.source_event->envelope.event_id != 0 &&
          drain_result.source_event->envelope.session_sequence != 0 &&
          drain_result.source_event->envelope.session_sequence <
              next_session_sequence_ &&
          drain_result.source_event->envelope.trace_graph_id ==
              drain_result.trace_graph_id &&
          SourceRangesEqual(
              drain_result.source_event->envelope.source_ranges,
              drain_result.source_ranges) &&
          drain_result.request->source_caption_event_id ==
              drain_result.source_event->envelope.event_id &&
          drain_result.request->source_caption_segment_id ==
              source_caption->caption_segment_id &&
          drain_result.request->source_caption_revision ==
              source_caption->revision;
      if (!exact_error) {
        TerminateSurfaceFailure(
            surface, ErrorScope::kTranslation,
            drain_result.error_code.value_or(ErrorCode::kTranslatorFailed),
            drain_result.initiating_actor,
            "Final translation drain lost its authoritative failure "
            "attribution.",
            drain_result.source_ranges, drain_result.timeout_kind,
            drain_result.request, drain_result.source_event);
        return;
      }

      surface.failure = *drain_result.error_code;
      surface.final_translation_abandoned |=
          drain_result.final_translation_abandoned;
      if (drain_result.terminal_boundary.has_value()) {
        std::shared_ptr<CanonicalEvent> boundary_event = CreateSurfaceEvent(
            surface, *drain_result.terminal_boundary,
            drain_result.source_ranges, drain_result.trace_graph_id);
        if (!boundary_event) {
          return;
        }
        boundary_event->causal_parent = drain_result.source_event;
        surface.terminal_boundary = TerminalJournalRecord{
            std::move(boundary_event), TerminalDeliveryStatus::kGenerated};
      }
      StreamingError error;
      error.scope = ErrorScope::kTranslation;
      error.code = *drain_result.error_code;
      error.diagnostic = drain_result.diagnostic;
      error.terminates_surface = true;
      error.terminates_session = false;
      error.translation_request = drain_result.request;
      error.source_ranges = drain_result.source_ranges;
      const std::optional<EventId> error_event_id = EmitTerminalError(
          surface, error, drain_result.trace_graph_id,
          drain_result.source_event);
      EmitSurfaceCompletion(
          surface,
          drain_result.timeout_kind.has_value()
              ? CompletionReason::kTimeout
              : CompletionReason::kErrorTerminated,
          CompletionSuccessClass::kFailed, drain_result.initiating_actor,
          drain_result.timeout_kind, error_event_id, {});
    } else {
      std::optional<EventId> error_event_id;
      if (finish.error.has_value()) {
        error_event_id =
            EmitTerminalError(surface, *finish.error, NextTraceGraphId());
      }
      EmitSurfaceCompletion(surface, finish.reason, finish.success_class,
                            finish.actor, finish.timeout_kind, error_event_id,
                            finish.discarded_ranges);
    }
    if (surface.translated_caption_surface) {
      surface.translated_caption_surface->Close();
    }
  }

  void MarkTranslationDrainFinished(SurfaceSubscription& surface) {
    if (!surface.translation_drain_pending ||
        !pending_session_finish_.has_value()) {
      return;
    }
    surface.translation_drain_pending = false;
    CHECK_GT(pending_session_finish_->pending_translation_drains, 0u);
    --pending_session_finish_->pending_translation_drains;
    if (pending_session_finish_->pending_translation_drains == 0 &&
        !pending_session_finish_->initializing_translation_drains) {
      CompletePendingSessionFinish();
    }
  }

  void CompletePendingSessionFinish() {
    CHECK(pending_session_finish_.has_value());
    CHECK_EQ(pending_session_finish_->pending_translation_drains, 0u);
    PendingSessionFinish finish = std::move(*pending_session_finish_);
    pending_session_finish_.reset();

    std::optional<EventId> session_error_event_id;
    if (finish.error.has_value() && next_event_id_ != 0 &&
        next_session_sequence_ != 0) {
      auto session_error = std::make_shared<CanonicalEvent>();
      session_error->envelope.event_id = next_event_id_++;
      session_error->envelope.session_id = options_.session_id;
      session_error->envelope.surface_id = 0;
      session_error->envelope.session_sequence = next_session_sequence_++;
      session_error->envelope.surface_sequence = 0;
      session_error->envelope.event_created_at_ns =
          base::TimeTicks::Now().since_origin().InNanoseconds();
      session_error->envelope.kind = CanonicalEventKind::kError;
      session_error->envelope.trace_graph_id = NextTraceGraphId();
      StreamingError bounded_session_error = *finish.error;
      bounded_session_error.diagnostic = BoundedTerminalDiagnostic(
          std::move(bounded_session_error.diagnostic));
      session_error->payload = std::move(bounded_session_error);
      session_error_event_id = session_error->envelope.event_id;
      session_terminal_error_ = TerminalJournalRecord{
          std::move(session_error), TerminalDeliveryStatus::kGenerated};
    }
    CreateSessionCompletion(
        finish.reason, finish.success_class, finish.actor, finish.timeout_kind,
        session_error_event_id, finish.discarded_ranges);
    DeliverSessionTerminalEvents();
    state_ = SessionCoordinatorState::kCompleted;
  }

  void FinishSession(CompletionReason reason,
                     CompletionSuccessClass success_class,
                     CompletionActor actor,
                     std::optional<StreamingError> error,
                     std::optional<TimeoutKind> timeout_kind,
                     std::vector<SourceRange> discarded_ranges,
                     bool abort_backend) {
    if (state_ == SessionCoordinatorState::kCompleted ||
        pending_session_finish_.has_value()) {
      return;
    }
    state_ = SessionCoordinatorState::kCompleting;
    pending_source_end_.reset();
    ++finalization_generation_;
    ++reconnect_generation_;
    finalization_timer_.Stop();
    reconnect_timer_.Stop();
    if (callback_mailbox_) {
      callback_mailbox_->Close();
    }
    if (abort_backend && !backend_abort_requested_) {
      if (ingress_) {
        std::vector<SourceRange> newly_discarded =
            ingress_->AbortAndTakeDiscardedRanges();
        discarded_ranges.insert(discarded_ranges.end(),
                                std::make_move_iterator(newly_discarded.begin()),
                                std::make_move_iterator(newly_discarded.end()));
      } else if (backend_started_ && backend_) {
        backend_->Abort();
      }
      backend_abort_requested_ = true;
    }
    CHECK(AppendDiscardedSourceRanges(discarded_ranges));
    if (error.has_value()) {
      error->source_ranges = discarded_source_ranges_;
    }

    PendingSessionFinish finish;
    finish.reason = reason;
    finish.success_class = success_class;
    finish.actor = actor;
    finish.error = std::move(error);
    finish.timeout_kind = timeout_kind;
    finish.discarded_ranges = discarded_source_ranges_;
    pending_session_finish_ = std::move(finish);

    std::vector<std::optional<EventId>> immediate_error_event_ids(
        surfaces_.size());
    if (pending_session_finish_->error.has_value()) {
      for (size_t index = 0; index < surfaces_.size(); ++index) {
        SurfaceSubscription& surface = surfaces_[index];
        if (!surface.completion.has_value() &&
            !surface.translated_caption_surface) {
          immediate_error_event_ids[index] = EmitTerminalError(
              surface, *pending_session_finish_->error, NextTraceGraphId());
        }
      }
    }
    for (size_t index = 0; index < surfaces_.size(); ++index) {
      SurfaceSubscription& surface = surfaces_[index];
      if (!surface.completion.has_value() &&
          !surface.translated_caption_surface) {
        EmitSurfaceCompletion(
            surface, pending_session_finish_->reason,
            pending_session_finish_->success_class,
            pending_session_finish_->actor,
            pending_session_finish_->timeout_kind,
            immediate_error_event_ids[index],
            pending_session_finish_->discarded_ranges);
      }
    }

    const bool abort_translation =
        reason == CompletionReason::kAborted ||
        reason == CompletionReason::kOwnerDisconnected ||
        actor == CompletionActor::kInternalDestruction;
    for (SurfaceSubscription& surface : surfaces_) {
      if (surface.completion.has_value() ||
          !surface.translated_caption_surface) {
        continue;
      }
      const bool had_pending_final =
          surface.translated_caption_surface->pending_final_request_count() != 0;
      if (abort_translation && had_pending_final) {
        surface.final_translation_abandoned = true;
      }
      const bool drained_immediately =
          surface.translated_caption_surface->BeginUpstreamCompletion(
              abort_translation);
      if (surface.completion.has_value()) {
        continue;
      }
      if (drained_immediately) {
        FinalizeTranslatedSurfaceForSessionFinish(
            surface, surface.translated_caption_surface->drain_result());
        continue;
      }
      surface.translation_drain_pending = true;
      ++pending_session_finish_->pending_translation_drains;
    }
    pending_session_finish_->initializing_translation_drains = false;
    if (pending_session_finish_->pending_translation_drains == 0) {
      CompletePendingSessionFinish();
    }
  }

  void DeferSurfaceOutputFailure(SurfaceId surface_id,
                                 ErrorCode code,
                                 std::string diagnostic) {
    owner_task_runner_->PostTask(
        FROM_HERE,
        base::BindOnce(&Impl::HandleDeferredSurfaceOutputFailure,
                       weak_factory_.GetWeakPtr(), surface_id, code,
                       std::move(diagnostic)));
  }

  void HandleDeferredSurfaceOutputFailure(SurfaceId surface_id,
                                          ErrorCode code,
                                          std::string diagnostic) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    SurfaceSubscription* surface = FindSurface(surface_id);
    if (!surface || surface->completion.has_value() ||
        state_ == SessionCoordinatorState::kAborting ||
        state_ == SessionCoordinatorState::kCompleting ||
        state_ == SessionCoordinatorState::kCompleted) {
      return;
    }
    TerminateSurfaceOutput(*surface, code, std::move(diagnostic));
  }

  void OnTranslationEmission(SurfaceId surface_id,
                             TranslationSurfaceEmission emission) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    SurfaceSubscription* surface = FindSurface(surface_id);
    if (!surface || !surface->translated_caption_surface ||
        surface->completion.has_value() || !emission.source_event ||
        emission.trace_graph_id == 0 ||
        emission.source_event->envelope.session_id != options_.session_id ||
        emission.source_event->envelope.event_id == 0 ||
        emission.source_event->envelope.session_sequence == 0 ||
        emission.source_event->envelope.session_sequence >=
            next_session_sequence_ ||
        emission.source_event->envelope.trace_graph_id !=
            emission.trace_graph_id ||
        !SourceRangesEqual(emission.source_event->envelope.source_ranges,
                           emission.source_ranges)) {
      if (surface && !surface->completion.has_value()) {
        TerminateSurfaceFailure(
            *surface, ErrorScope::kTranslation,
            ErrorCode::kTranslatorFailed, CompletionActor::kTranslator,
            "Translated caption emitted an invalid causal event.");
      }
      return;
    }

    const auto* translated =
        std::get_if<TranslatedCaptionRevision>(&emission.payload);
    const auto* boundary = std::get_if<SegmentBoundary>(&emission.payload);
    const auto* error = std::get_if<StreamingError>(&emission.payload);
    if ((!translated && !boundary && !error) ||
        (translated && translated->source_caption_event_id !=
                           emission.source_event->envelope.event_id) ||
        (error && (error->scope != ErrorScope::kTranslation ||
                   error->terminates_surface || error->terminates_session))) {
      TerminateSurfaceFailure(
          *surface, ErrorScope::kTranslation, ErrorCode::kTranslatorFailed,
          CompletionActor::kTranslator,
          "Translated caption emitted an invalid payload or causal reference.",
          emission.source_ranges, std::nullopt, std::nullopt,
          emission.source_event);
      return;
    }

    std::shared_ptr<CanonicalEvent> event = CreateSurfaceEvent(
        *surface, std::move(emission.payload),
        std::move(emission.source_ranges), emission.trace_graph_id);
    if (!event) {
      return;
    }
    event->causal_parent = std::move(emission.source_event);
    if (!EnqueueSurfaceEvent(*surface, std::move(event),
                             /*stage_for_startup=*/false) &&
        !surface->completion.has_value()) {
      TerminateSurfaceOutput(
          *surface, ErrorCode::kOutputOverflow,
          "Translated caption output could not accept an emitted event.");
    }
  }

  void OnTranslationFailure(SurfaceId surface_id,
                            TranslationSurfaceFailure failure) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    SurfaceSubscription* surface = FindSurface(surface_id);
    if (!surface || !surface->translated_caption_surface ||
        surface->completion.has_value()) {
      return;
    }
    const bool valid_code =
        failure.code == ErrorCode::kTranslationQueueOverflow ||
        failure.code == ErrorCode::kTranslatorFailed ||
        failure.code == ErrorCode::kTranslatorTextEncoding;
    const bool valid_actor =
        failure.initiating_actor == CompletionActor::kTranslator ||
        failure.initiating_actor == CompletionActor::kTimeoutPolicy;
    const bool valid_causal_source =
        failure.source_event
            ? failure.source_event->envelope.session_id == options_.session_id &&
                  failure.source_event->envelope.event_id != 0 &&
                  failure.source_event->envelope.session_sequence != 0 &&
                  failure.source_event->envelope.session_sequence <
                      next_session_sequence_ &&
                  failure.trace_graph_id != 0 &&
                  failure.source_event->envelope.trace_graph_id ==
                      failure.trace_graph_id &&
                  SourceRangesEqual(
                      failure.source_event->envelope.source_ranges,
                      failure.source_ranges)
            : failure.trace_graph_id == 0 && !failure.request.has_value();
    if (!valid_code || !valid_actor || !valid_causal_source ||
        (failure.timeout_kind.has_value() &&
         *failure.timeout_kind != TimeoutKind::kTranslation)) {
      TerminateSurfaceOutput(
          *surface, ErrorCode::kOutputWriteFailed,
          "Translated caption surface reported an invalid failure.");
      return;
    }
    TerminateSurfaceFailure(
        *surface, ErrorScope::kTranslation, failure.code,
        failure.initiating_actor, std::move(failure.diagnostic),
        std::move(failure.source_ranges), failure.timeout_kind,
        std::move(failure.request), std::move(failure.source_event));
  }

  void OnTranslationDrained(SurfaceId surface_id,
                            TranslationDrainResult result) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    SurfaceSubscription* surface = FindSurface(surface_id);
    if (!surface || !surface->translation_drain_pending ||
        !pending_session_finish_.has_value() ||
        surface->completion.has_value()) {
      return;
    }
    FinalizeTranslatedSurfaceForSessionFinish(*surface, result);
    MarkTranslationDrainFinished(*surface);
  }

  void OnSurfaceTransformFailure(SurfaceId surface_id,
                                 TextSurfaceFailure failure) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    SurfaceSubscription* surface = FindSurface(surface_id);
    if (!surface || surface->completion.has_value() ||
        state_ == SessionCoordinatorState::kAborting ||
        state_ == SessionCoordinatorState::kCompleting ||
        state_ == SessionCoordinatorState::kCompleted) {
      return;
    }

    const bool valid_caption_failure =
        failure.scope == ErrorScope::kCaption &&
        failure.code == ErrorCode::kCaptionSegmentLimit &&
        failure.initiating_actor == CompletionActor::kStabilizer;
    const bool valid_translation_failure =
        failure.scope == ErrorScope::kTranslation &&
        (failure.code == ErrorCode::kTranslationQueueOverflow ||
         failure.code == ErrorCode::kTranslatorFailed ||
         failure.code == ErrorCode::kTranslatorTextEncoding) &&
        (failure.initiating_actor == CompletionActor::kTranslator ||
         failure.initiating_actor == CompletionActor::kTimeoutPolicy);
    if (!valid_caption_failure && !valid_translation_failure) {
      TerminateSurfaceOutput(
          *surface, ErrorCode::kOutputWriteFailed,
          "Text surface reported an invalid transform failure.");
      return;
    }

    TerminateSurfaceFailure(*surface, failure.scope, failure.code,
                            failure.initiating_actor,
                            std::move(failure.diagnostic),
                            std::move(failure.source_ranges));
  }

  void TerminateSurfaceFailure(
      SurfaceSubscription& surface,
      ErrorScope scope,
      ErrorCode code,
      CompletionActor actor,
      std::string diagnostic,
      std::vector<SourceRange> source_ranges = {},
      std::optional<TimeoutKind> timeout_kind = std::nullopt,
      std::optional<TranslationRequestKey> translation_request = std::nullopt,
      std::shared_ptr<const CanonicalEvent> causal_parent = nullptr) {
    if (surface.completion.has_value()) {
      return;
    }
    surface.failure = code;
    if (surface.translated_caption_surface) {
      surface.translated_caption_surface->Close();
    }
    StreamingError error;
    error.scope = scope;
    error.code = code;
    error.diagnostic = std::move(diagnostic);
    error.terminates_surface = true;
    error.translation_request = std::move(translation_request);
    error.source_ranges = std::move(source_ranges);
    const TraceGraphId trace_graph_id =
        causal_parent ? causal_parent->envelope.trace_graph_id
                      : NextTraceGraphId();
    const std::optional<EventId> error_event_id = EmitTerminalError(
        surface, error, trace_graph_id, std::move(causal_parent));
    EmitSurfaceCompletion(
        surface,
        timeout_kind.has_value() ? CompletionReason::kTimeout
                                 : CompletionReason::kErrorTerminated,
        CompletionSuccessClass::kFailed, actor, timeout_kind, error_event_id,
        {});
    MarkTranslationDrainFinished(surface);
    const bool has_active_surface = std::ranges::any_of(
        surfaces_, [](const SurfaceSubscription& candidate) {
          return !candidate.completion.has_value();
        });
    if (!has_active_surface &&
        state_ == SessionCoordinatorState::kAcceptingAudio) {
      const bool terminal_path_available =
          surface.completion.has_value() &&
          surface.completion->delivery_status !=
              TerminalDeliveryStatus::kDeliveryImpossible;
      if (terminal_path_available && ingress_) {
        BeginDrain(CompletionActor::kCoordinatorPolicy);
        return;
      }
      StreamingError session_error;
      session_error.scope = scope;
      session_error.code = code;
      session_error.diagnostic =
          "The final text surface failed, leaving no recognition consumer.";
      session_error.terminates_session = true;
      FinishSession(CompletionReason::kErrorTerminated,
                    CompletionSuccessClass::kFailed, actor,
                    std::move(session_error), std::nullopt, {},
                    /*abort_backend=*/true);
    }
  }

  void TerminateSurfaceOutput(SurfaceSubscription& surface,
                              ErrorCode code,
                              std::string diagnostic) {
    surface.normal_output_abandonment_reason = code;
    TerminateSurfaceFailure(surface, ErrorScope::kOutput, code,
                            CompletionActor::kOutputSink,
                            std::move(diagnostic));
  }

  void FailBackend(ErrorCode code, std::string diagnostic) {
    if (state_ == SessionCoordinatorState::kCompleted ||
        state_ == SessionCoordinatorState::kCompleting) {
      return;
    }
    backend_failure_ = BackendError{code, diagnostic};
    StreamingError error;
    error.scope = ErrorScope::kBackend;
    error.code = code;
    error.diagnostic = std::move(diagnostic);
    error.terminates_surface = true;
    error.terminates_session = true;
    if (code == ErrorCode::kBackendStallTimeout) {
      FinishSession(CompletionReason::kTimeout,
                    CompletionSuccessClass::kFailed,
                    CompletionActor::kTimeoutPolicy, std::move(error),
                    TimeoutKind::kBackendStall, {}, /*abort_backend=*/true);
      return;
    }
    FinishSession(CompletionReason::kErrorTerminated,
                  CompletionSuccessClass::kFailed,
                  CompletionActor::kBackend, std::move(error), std::nullopt,
                  {}, /*abort_backend=*/true);
  }

  TraceGraphId NextTraceGraphId() {
    if (next_trace_graph_id_ == 0) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "Trace graph identifier overflowed.");
      return 0;
    }
    return next_trace_graph_id_++;
  }

  TraceNodeId NextTraceNodeId() {
    if (next_trace_node_id_ == 0) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "Trace node identifier overflowed.");
      return 0;
    }
    return next_trace_node_id_++;
  }

  bool HasActiveSurface() const {
    return std::ranges::any_of(
        surfaces_, [](const SurfaceSubscription& surface) {
          return !surface.completion.has_value();
        });
  }

  SurfaceSubscription* FindSurface(SurfaceId surface_id) {
    for (SurfaceSubscription& surface : surfaces_) {
      if (surface.options.surface_id == surface_id) {
        return &surface;
      }
    }
    return nullptr;
  }

  const SurfaceSubscription* FindSurface(SurfaceId surface_id) const {
    for (const SurfaceSubscription& surface : surfaces_) {
      if (surface.options.surface_id == surface_id) {
        return &surface;
      }
    }
    return nullptr;
  }

  void OnSurfaceWriteStarted(SurfaceId surface_id, EventId event_id) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    SurfaceSubscription* surface = FindSurface(surface_id);
    if (!surface) {
      return;
    }
    bool terminal_write_started = false;
    if (surface->terminal_boundary.has_value() &&
        surface->terminal_boundary->event &&
        surface->terminal_boundary->event->envelope.event_id == event_id &&
        surface->terminal_boundary->delivery_status ==
            TerminalDeliveryStatus::kQueued) {
      surface->terminal_boundary->delivery_status =
          TerminalDeliveryStatus::kWriteStarted;
      terminal_write_started = true;
    }
    if (surface->terminal_error.has_value() &&
        surface->terminal_error->event &&
        surface->terminal_error->event->envelope.event_id == event_id &&
        surface->terminal_error->delivery_status ==
            TerminalDeliveryStatus::kQueued) {
      surface->terminal_error->delivery_status =
          TerminalDeliveryStatus::kWriteStarted;
      terminal_write_started = true;
    }
    if (surface->completion.has_value() && surface->completion->event &&
        surface->completion->event->envelope.event_id == event_id &&
        surface->completion->delivery_status ==
            TerminalDeliveryStatus::kQueued) {
      surface->completion->delivery_status =
          TerminalDeliveryStatus::kWriteStarted;
      terminal_write_started = true;
    }
    if (surface->session_error_delivery_pending &&
        session_terminal_error_.has_value() &&
        session_terminal_error_->event &&
        session_terminal_error_->event->envelope.event_id == event_id &&
        session_terminal_error_->delivery_status ==
            TerminalDeliveryStatus::kQueued) {
      session_terminal_error_->delivery_status =
          TerminalDeliveryStatus::kWriteStarted;
      terminal_write_started = true;
    }
    if (surface->session_completion_delivery_pending &&
        session_completion_.has_value() && session_completion_->event &&
        session_completion_->event->envelope.event_id == event_id &&
        session_completion_->delivery_status == TerminalDeliveryStatus::kQueued) {
      session_completion_->delivery_status =
          TerminalDeliveryStatus::kWriteStarted;
      terminal_write_started = true;
    }
    if (terminal_write_started) {
      ArmTerminalOutputTimeout(*surface, event_id);
    }
  }

  void OnSurfaceDelivery(SurfaceId surface_id,
                         EventId event_id,
                         SinkDeliveryResult result) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    SurfaceSubscription* surface = FindSurface(surface_id);
    if (!surface) {
      return;
    }
    if (surface->terminal_output_attempt_event_id == event_id) {
      if (surface->terminal_output_timer) {
        surface->terminal_output_timer->Stop();
      }
      surface->terminal_output_attempt_event_id.reset();
    }
    if (surface->terminal_boundary.has_value() &&
        surface->terminal_boundary->event &&
        surface->terminal_boundary->event->envelope.event_id == event_id &&
        surface->terminal_boundary->delivery_status !=
            TerminalDeliveryStatus::kDeliveryImpossible) {
      surface->terminal_boundary->delivery_status =
          result == SinkDeliveryResult::kDelivered
              ? TerminalDeliveryStatus::kDelivered
              : TerminalDeliveryStatus::kDeliveryImpossible;
    }
    if (surface->terminal_error.has_value() &&
        surface->terminal_error->event &&
        surface->terminal_error->event->envelope.event_id == event_id &&
        surface->terminal_error->delivery_status !=
            TerminalDeliveryStatus::kDeliveryImpossible) {
      surface->terminal_error->delivery_status =
          result == SinkDeliveryResult::kDelivered
              ? TerminalDeliveryStatus::kDelivered
              : TerminalDeliveryStatus::kDeliveryImpossible;
    }
    if (surface->completion.has_value() && surface->completion->event &&
        surface->completion->event->envelope.event_id == event_id &&
        surface->completion->delivery_status !=
            TerminalDeliveryStatus::kDeliveryImpossible) {
      surface->completion->delivery_status =
          result == SinkDeliveryResult::kDelivered
              ? TerminalDeliveryStatus::kDelivered
              : TerminalDeliveryStatus::kDeliveryImpossible;
    }
    if (surface->session_error_delivery_pending &&
        session_terminal_error_.has_value() &&
        session_terminal_error_->event &&
        session_terminal_error_->event->envelope.event_id == event_id) {
      surface->session_error_delivery_pending = false;
      CHECK_GT(session_error_pending_deliveries_, 0u);
      --session_error_pending_deliveries_;
      if (result == SinkDeliveryResult::kDelivered) {
        session_terminal_error_->delivery_status =
            TerminalDeliveryStatus::kDelivered;
      } else if (session_error_pending_deliveries_ == 0 &&
                 session_terminal_error_->delivery_status !=
                     TerminalDeliveryStatus::kDelivered) {
        session_terminal_error_->delivery_status =
            TerminalDeliveryStatus::kDeliveryImpossible;
      }
    }
    if (surface->session_completion_delivery_pending &&
        session_completion_.has_value() && session_completion_->event &&
        session_completion_->event->envelope.event_id == event_id) {
      surface->session_completion_delivery_pending = false;
      CHECK_GT(session_completion_pending_deliveries_, 0u);
      --session_completion_pending_deliveries_;
      if (result == SinkDeliveryResult::kDelivered) {
        session_completion_->delivery_status =
            TerminalDeliveryStatus::kDelivered;
      } else if (session_completion_pending_deliveries_ == 0 &&
                 session_completion_->delivery_status !=
                     TerminalDeliveryStatus::kDelivered) {
        session_completion_->delivery_status =
            TerminalDeliveryStatus::kDeliveryImpossible;
      }
    }
    const bool terminal_finished =
        (!surface->terminal_boundary.has_value() ||
         surface->terminal_boundary->delivery_status ==
             TerminalDeliveryStatus::kDelivered ||
         surface->terminal_boundary->delivery_status ==
             TerminalDeliveryStatus::kDeliveryImpossible) &&
        (!surface->terminal_error.has_value() ||
         surface->terminal_error->delivery_status ==
             TerminalDeliveryStatus::kDelivered ||
         surface->terminal_error->delivery_status ==
             TerminalDeliveryStatus::kDeliveryImpossible) &&
        (!surface->completion.has_value() ||
         surface->completion->delivery_status ==
             TerminalDeliveryStatus::kDelivered ||
         surface->completion->delivery_status ==
             TerminalDeliveryStatus::kDeliveryImpossible) &&
        !surface->session_error_delivery_pending &&
        !surface->session_completion_delivery_pending;
    if (terminal_finished && surface->terminal_output_timer) {
      surface->terminal_output_timer->Stop();
      surface->terminal_output_attempt_event_id.reset();
    }
    if (result != SinkDeliveryResult::kDelivered &&
        !surface->completion.has_value()) {
      ErrorCode error_code = ErrorCode::kOutputWriteFailed;
      if (result == SinkDeliveryResult::kDisconnected) {
        error_code = ErrorCode::kOutputDisconnected;
      } else if (result == SinkDeliveryResult::kDeadline) {
        error_code = ErrorCode::kOutputDeadline;
      }
      TerminateSurfaceOutput(*surface, error_code,
                             "Text surface sink failed while delivering an "
                             "event.");
    }
  }

  void OnIngressWritable(uint64_t writable_frames) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (ingress_writable_callback_) {
      ingress_writable_callback_.Run(writable_frames);
    }
  }

  bool OnIngressAudioAccepted(SourceRange range) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return AppendCoalescedSourceRange(
        std::move(range), options_.max_accepted_source_ranges,
        &accepted_source_ranges_);
  }

  bool OnIngressAudioSubmitted(SourceRange range) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return AppendCoalescedSourceRange(
        std::move(range), options_.max_submitted_source_ranges,
        &submitted_source_ranges_);
  }

  void OnIngressBackendError(BackendError error) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    FailBackend(error.code, std::move(error.diagnostic));
  }

  void OnIngressSourceBoundaryAccepted(SourceBoundary boundary) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (reconnect_waiting_ &&
        boundary.ending_epoch == reconnect_ending_epoch_ &&
        boundary.reason == reconnect_boundary_reason_) {
      reconnect_boundary_accepted_ = true;
      if (open_segment_id_.has_value()) {
        SegmentBoundary segment_boundary;
        segment_boundary.segment_id = *open_segment_id_;
        segment_boundary.last_revision = open_segment_revision_;
        segment_boundary.reason = SegmentBoundaryReason::kSourceDiscontinuity;
        segment_boundary.next_session_frame = boundary.next_session_frame;
        const TraceGraphId trace_graph_id = NextTraceGraphId();
        for (SurfaceSubscription& surface : surfaces_) {
          if (!surface.completion.has_value()) {
            EmitToSurface(surface, segment_boundary,
                          open_segment_source_ranges_, trace_graph_id);
          }
        }
        open_segment_id_.reset();
        open_segment_revision_ = 0;
        open_segment_source_ranges_.clear();
      }
      SourceEvent event;
      event.kind = SourceEventKind::kDiscontinuity;
      event.source_epoch = boundary.ending_epoch;
      event.session_frame_boundary = boundary.next_session_frame;
      event.eof_policy = SourceEofPolicy::kAwaitReconnect;
      event.clean = boundary.reason == SourceBoundaryReason::kReconnect;
      event.reason = boundary.reason == SourceBoundaryReason::kReconnect
                         ? "The reconnect boundary was accepted by the backend."
                         : "The source-error boundary was accepted by the backend.";
      BroadcastSourceEvent(std::move(event));
      if (source_epoch_ready_callback_ &&
          !owner_task_runner_->PostTask(
              FROM_HERE,
              base::BindOnce(&Impl::NotifySourceEpochReady,
                             weak_factory_.GetWeakPtr()))) {
        FailBackend(ErrorCode::kSourceIoFailed,
                    "Unable to notify the PCM source that its reconnect "
                    "boundary was accepted.");
      }
    }
  }

  void OnIngressEndOfAudioAccepted(int64_t accepted_at_ns) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != SessionCoordinatorState::kDraining) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "End-of-audio was accepted outside stop-and-drain.");
      return;
    }
    const int64_t now_ns =
        base::TimeTicks::Now().since_origin().InNanoseconds();
    if (accepted_at_ns > now_ns) {
      FailBackend(ErrorCode::kBackendResultProtocolError,
                  "End-of-audio acceptance time is in the future.");
      return;
    }
    const base::TimeDelta elapsed = base::Nanoseconds(now_ns - accepted_at_ns);
    const base::TimeDelta remaining = options_.finalization_timeout - elapsed;
    const uint64_t generation = ++finalization_generation_;
    if (!remaining.is_positive()) {
      OnFinalizationTimeout(generation);
      return;
    }
    finalization_timer_.Start(
        FROM_HERE, remaining,
        base::BindOnce(&Impl::OnFinalizationTimeout,
                       weak_factory_.GetWeakPtr(), generation));
  }

  const SessionCoordinatorOptions options_;
  std::unique_ptr<RecognitionBackend> backend_;
  const scoped_refptr<base::SequencedTaskRunner> owner_task_runner_;
  TypeValidationResult configuration_validation_;
  SessionCoordinatorState state_ = SessionCoordinatorState::kCreated;
  RecognitionBackendOptions negotiated_backend_options_;
  std::optional<BackendCapabilities> backend_capabilities_;
  const BackendStreamToken backend_token_{1, 1};
  bool backend_started_ = false;
  bool backend_abort_requested_ = false;
  std::shared_ptr<BackendCallbackMailbox> callback_mailbox_;
  std::unique_ptr<PcmIngress> ingress_;
  PcmSourceReadyCallback source_ready_callback_;
  base::RepeatingCallback<void(uint64_t)> ingress_writable_callback_;
  PcmSourceEpochReadyCallback source_epoch_ready_callback_;
  std::vector<SurfaceSubscription> surfaces_;
  std::vector<SourceRange> accepted_source_ranges_;
  std::vector<SourceRange> submitted_source_ranges_;
  std::vector<SourceRange> discarded_source_ranges_;
  std::optional<SourceErrorPolicy> observed_source_error_policy_;
  std::optional<BackendError> backend_failure_;
  std::optional<TerminalJournalRecord> session_terminal_error_;
  std::optional<TerminalJournalRecord> session_completion_;
  size_t session_error_pending_deliveries_ = 0;
  size_t session_completion_pending_deliveries_ = 0;
  std::optional<SessionFrameIndex> stop_cutoff_session_frame_;
  bool pending_stop_ = false;
  CompletionActor pending_stop_actor_ = CompletionActor::kSessionOwner;
  bool final_result_observed_ = false;
  bool backend_stop_observed_ = false;
  CompletionActor drain_actor_ = CompletionActor::kSessionOwner;
  std::optional<RecognitionContextUpdate> pending_context_update_;
  std::optional<PendingSourceEnd> pending_source_end_;
  std::optional<PendingSessionFinish> pending_session_finish_;
  bool reconnect_waiting_ = false;
  bool reconnect_boundary_accepted_ = false;
  SourceEpochId reconnect_ending_epoch_ = 0;
  SourceBoundaryReason reconnect_boundary_reason_ =
      SourceBoundaryReason::kReconnect;
  uint64_t finalization_generation_ = 0;
  uint64_t reconnect_generation_ = 0;
  base::OneShotTimer finalization_timer_;
  base::OneShotTimer reconnect_timer_;
  SegmentId next_segment_id_ = 1;
  std::optional<SegmentId> open_segment_id_;
  std::optional<SegmentId> last_recognition_segment_id_;
  uint64_t open_segment_revision_ = 0;
  std::vector<SourceRange> open_segment_source_ranges_;
  std::optional<SessionFrameIndex> last_sealed_audio_end_frame_;
  std::optional<SessionFrameIndex> last_sealed_source_end_frame_;
  EventId next_event_id_ = 1;
  uint64_t next_session_sequence_ = 1;
  TraceGraphId next_trace_graph_id_ = 1;
  TraceNodeId next_trace_node_id_ = 1;

  SEQUENCE_CHECKER(sequence_checker_);
  base::WeakPtrFactory<Impl> weak_factory_{this};
};

RecognitionSessionCoordinator::RecognitionSessionCoordinator(
    SessionCoordinatorOptions options,
    std::unique_ptr<RecognitionBackend> backend)
    : impl_(std::make_unique<Impl>(std::move(options), std::move(backend))) {}

RecognitionSessionCoordinator::~RecognitionSessionCoordinator() = default;

TypeValidationResult
RecognitionSessionCoordinator::configuration_validation() const {
  return impl_->configuration_validation();
}

TypeValidationResult RecognitionSessionCoordinator::AttachRawSurface(
    RawTextSurfaceOptions options,
    std::shared_ptr<TextSurfaceSink> sink,
    scoped_refptr<base::SequencedTaskRunner> sink_task_runner) {
  return impl_->AttachRawSurface(std::move(options), std::move(sink),
                                 std::move(sink_task_runner));
}

TypeValidationResult RecognitionSessionCoordinator::AttachCaptionSurface(
    CaptionTextSurfaceOptions options,
    std::shared_ptr<TextSurfaceSink> sink,
    scoped_refptr<base::SequencedTaskRunner> sink_task_runner) {
  return impl_->AttachCaptionSurface(std::move(options), std::move(sink),
                                     std::move(sink_task_runner));
}

TypeValidationResult
RecognitionSessionCoordinator::AttachTranslatedCaptionSurface(
    TranslatedCaptionSurfaceOptions options,
    std::unique_ptr<Translator> translator,
    std::shared_ptr<TextSurfaceSink> sink,
    scoped_refptr<base::SequencedTaskRunner> sink_task_runner) {
  return impl_->AttachTranslatedCaptionSurface(
      std::move(options), std::move(translator), std::move(sink),
      std::move(sink_task_runner));
}

BackendStartResult RecognitionSessionCoordinator::Start() {
  return impl_->Start();
}

SessionCommandResult RecognitionSessionCoordinator::StopAndDrain() {
  return impl_->StopAndDrain();
}

SessionCommandResult RecognitionSessionCoordinator::Abort() {
  return impl_->Abort();
}

SessionCommandResult RecognitionSessionCoordinator::SurfaceStopAndDrain(
    SurfaceId surface_id) {
  return impl_->SurfaceStopAndDrain(surface_id);
}

SessionCommandResult RecognitionSessionCoordinator::SurfaceDetach(
    SurfaceId surface_id) {
  return impl_->SurfaceDetach(surface_id);
}

BackendCommandResult RecognitionSessionCoordinator::UpdateContext(
    RecognitionContextUpdate update) {
  return impl_->UpdateContext(std::move(update));
}

BackendCommandResult RecognitionSessionCoordinator::UpdateTranslationTarget(
    SurfaceId surface_id,
    std::string target_language) {
  return impl_->UpdateTranslationTarget(surface_id, std::move(target_language));
}

BackendCommandResult RecognitionSessionCoordinator::SetTranslationEnabled(
    SurfaceId surface_id,
    bool enabled) {
  return impl_->SetTranslationEnabled(surface_id, enabled);
}

base::WeakPtr<PcmSourceSession> RecognitionSessionCoordinator::GetWeakPtr() {
  return weak_factory_.GetWeakPtr();
}

const PcmStreamDescriptor& RecognitionSessionCoordinator::pcm_descriptor()
    const {
  return impl_->pcm_descriptor();
}

uint64_t RecognitionSessionCoordinator::max_queued_audio_frames() const {
  return impl_->max_queued_audio_frames();
}

bool RecognitionSessionCoordinator::ready_for_source() const {
  return impl_->ready_for_source();
}

SourceEofPolicy RecognitionSessionCoordinator::source_eof_policy() const {
  return impl_->source_eof_policy();
}

SourceErrorPolicy RecognitionSessionCoordinator::source_error_policy() const {
  return impl_->source_error_policy();
}

BackendCommandResult RecognitionSessionCoordinator::SetSourceReadyCallback(
    PcmSourceReadyCallback callback) {
  return impl_->SetSourceReadyCallback(std::move(callback));
}

SessionCommandResult
RecognitionSessionCoordinator::FailSourceAdapterStartup(
    std::string diagnostic) {
  return impl_->FailSourceAdapterStartup(std::move(diagnostic));
}

SessionCommandResult
RecognitionSessionCoordinator::FailSourceAdapterRuntime(
    ErrorCode code,
    std::string diagnostic) {
  return impl_->FailSourceAdapterRuntime(code, std::move(diagnostic));
}

BackendCommandResult RecognitionSessionCoordinator::OpenSourceEpoch(
    SourceEpochId source_epoch,
    SourceEpochTiming timing) {
  return impl_->OpenSourceEpoch(source_epoch, std::move(timing));
}

IngressAcceptResult RecognitionSessionCoordinator::SubmitAudio(
    PcmAudioFrame* frame) {
  return impl_->SubmitAudio(frame);
}

uint64_t RecognitionSessionCoordinator::writable_audio_frames() const {
  return impl_->writable_audio_frames();
}

BackendCommandResult
RecognitionSessionCoordinator::RequestAudioWritableNotification(
    uint64_t required_frames) {
  return impl_->RequestAudioWritableNotification(required_frames);
}

SessionCommandResult RecognitionSessionCoordinator::HandleSourceEnd(
    SourceEpochId ending_epoch,
    bool clean,
    std::string reason) {
  return impl_->HandleSourceEnd(ending_epoch, clean, std::move(reason));
}

SessionCommandResult RecognitionSessionCoordinator::HandleSourceError(
    SourceEpochId source_epoch,
    ErrorCode code,
    std::string diagnostic) {
  return impl_->HandleSourceError(source_epoch, code, std::move(diagnostic));
}

SessionCommandResult RecognitionSessionCoordinator::BeginReconnectWait(
    SourceEpochId ending_epoch,
    bool clean,
    std::string reason) {
  return impl_->BeginReconnectWait(ending_epoch, clean, std::move(reason));
}

SessionCommandResult RecognitionSessionCoordinator::ReconnectSource(
    SourceEpochId source_epoch,
    SourceEpochTiming timing) {
  return impl_->ReconnectSource(source_epoch, std::move(timing));
}

void RecognitionSessionCoordinator::SetIngressWritableCallback(
    base::RepeatingCallback<void(uint64_t)> callback) {
  impl_->SetIngressWritableCallback(std::move(callback));
}

void RecognitionSessionCoordinator::SetSourceEpochReadyCallback(
    PcmSourceEpochReadyCallback callback) {
  impl_->SetSourceEpochReadyCallback(std::move(callback));
}

SessionCoordinatorState RecognitionSessionCoordinator::state() const {
  return impl_->state();
}

bool RecognitionSessionCoordinator::backend_ready() const {
  return impl_->backend_ready();
}

const PcmIngress* RecognitionSessionCoordinator::pcm_ingress_for_testing()
    const {
  return impl_->pcm_ingress_for_testing();
}

std::optional<BackendError>
RecognitionSessionCoordinator::backend_failure() const {
  return impl_->backend_failure();
}

std::optional<ErrorCode> RecognitionSessionCoordinator::surface_failure(
    SurfaceId surface_id) const {
  return impl_->surface_failure(surface_id);
}

std::optional<SurfaceQueueStats>
RecognitionSessionCoordinator::surface_queue_stats(SurfaceId surface_id) const {
  return impl_->surface_queue_stats(surface_id);
}

std::optional<TerminalJournalRecord>
RecognitionSessionCoordinator::surface_terminal_error(
    SurfaceId surface_id) const {
  return impl_->surface_terminal_error(surface_id);
}

std::optional<TerminalJournalRecord>
RecognitionSessionCoordinator::surface_completion(SurfaceId surface_id) const {
  return impl_->surface_completion(surface_id);
}

std::optional<TerminalJournalRecord>
RecognitionSessionCoordinator::session_terminal_error() const {
  return impl_->session_terminal_error();
}

std::optional<TerminalJournalRecord>
RecognitionSessionCoordinator::session_completion() const {
  return impl_->session_completion();
}

size_t RecognitionSessionCoordinator::backend_callback_high_water_events()
    const {
  return impl_->backend_callback_high_water_events();
}

size_t RecognitionSessionCoordinator::backend_callback_high_water_bytes()
    const {
  return impl_->backend_callback_high_water_bytes();
}

}  // namespace speech_harness
