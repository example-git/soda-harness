#include "tools/speech_harness/translated_caption_surface.h"

#include <algorithm>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <string>
#include <utility>

#include "base/functional/bind.h"
#include "base/location.h"
#include "base/memory/weak_ptr.h"
#include "base/strings/string_util.h"
#include "base/synchronization/lock.h"
#include "base/task/sequenced_task_runner.h"
#include "base/time/time.h"
#include "base/timer/timer.h"

namespace speech_harness {
namespace {

constexpr size_t kMaximumFinalRequests = 1024;
constexpr size_t kMaximumReorderRecords = 2048;
constexpr size_t kMaximumRetainedTextBytes = 16 * 1024 * 1024;
constexpr uint32_t kMaximumRetries = 8;
constexpr base::TimeDelta kMaximumRequestTimeout = base::Minutes(10);
constexpr char kCallbackOutputTooLarge[] =
    "Translator callback output exceeded its request byte limit.";
constexpr char kCallbackDiagnosticTooLarge[] =
    "Translator callback diagnostic exceeded its finite byte limit.";

TypeValidationResult InvalidTranslationSurface(std::string diagnostic) {
  return {TypeValidationStatus::kInvalidArgument, std::move(diagnostic)};
}

bool CheckedAdd(size_t amount, size_t* total) {
  if (amount > std::numeric_limits<size_t>::max() - *total) {
    return false;
  }
  *total += amount;
  return true;
}

size_t CountUnicodeScalars(std::string_view text) {
  return static_cast<size_t>(std::count_if(
      text.begin(), text.end(), [](unsigned char byte) {
        return (byte & 0xc0u) != 0x80u;
      }));
}

std::string_view PrimaryLanguageSubtag(std::string_view language) {
  return language.substr(0, language.find_first_of("-_"));
}

bool SamePrimaryLanguage(std::string_view first, std::string_view second) {
  return base::EqualsCaseInsensitiveASCII(PrimaryLanguageSubtag(first),
                                          PrimaryLanguageSubtag(second));
}

TranslatorFailure InternalTranslatorFailure(std::string diagnostic) {
  return {TranslatorFailureCode::kInternal, false, std::move(diagnostic)};
}

TranslatorFailure TimeoutTranslatorFailure() {
  return {TranslatorFailureCode::kTimeout, false,
          "Translation did not complete before its absolute deadline."};
}

enum class TranslationCallbackIngressError {
  kNone,
  kOutputTooLarge,
  kDiagnosticTooLarge,
};

struct QueuedTranslationCallback {
  TranslationRequestToken expected_token;
  TranslationRequestToken returned_token;
  TranslationResult result;
  TranslationCallbackIngressError ingress_error =
      TranslationCallbackIngressError::kNone;
  size_t owned_bytes = 0;
};

// Translator callbacks may race cancellation and translator destruction. This
// independently lived mailbox rejects inactive tokens before posting to the
// owner sequence, bounds accepted callback storage, and coalesces every batch
// behind one owner task.
class TranslationCallbackMailbox
    : public std::enable_shared_from_this<TranslationCallbackMailbox> {
 public:
  using DrainCallback = base::RepeatingCallback<void(
      std::vector<QueuedTranslationCallback>, bool)>;

  TranslationCallbackMailbox(
      size_t max_events,
      size_t max_bytes,
      scoped_refptr<base::SequencedTaskRunner> owner_task_runner)
      : max_events_(max_events),
        max_bytes_(max_bytes),
        owner_task_runner_(std::move(owner_task_runner)) {}

  TranslationCallbackMailbox(const TranslationCallbackMailbox&) = delete;
  TranslationCallbackMailbox& operator=(const TranslationCallbackMailbox&) =
      delete;

  void SetDrainCallback(DrainCallback callback) {
    base::AutoLock lock(lock_);
    CHECK(!drain_callback_);
    CHECK(!closed_);
    drain_callback_ = std::move(callback);
  }

  bool Activate(TranslationRequestToken token, size_t max_output_utf8_bytes) {
    base::AutoLock lock(lock_);
    if (closed_ || !accepting_ || token.request_id == 0 ||
        max_output_utf8_bytes == 0 || charged_events_ >= max_events_ ||
        active_.size() >= max_events_ - charged_events_ ||
        std::ranges::any_of(active_, [&token](const ActiveRequest& active) {
          return active.token == token;
        })) {
      return false;
    }
    active_.push_back({token, max_output_utf8_bytes});
    return true;
  }

  void Deactivate(TranslationRequestToken token) {
    base::AutoLock lock(lock_);
    auto active = std::ranges::find_if(
        active_, [&token](const ActiveRequest& request) {
          return request.token == token;
        });
    if (active != active_.end()) {
      active_.erase(active);
    }
    auto queued = std::ranges::find_if(
        queue_, [&token](const QueuedTranslationCallback& callback) {
          return callback.expected_token == token;
        });
    if (queued != queue_.end()) {
      CHECK_LE(queued->owned_bytes, charged_bytes_);
      CHECK_GT(charged_events_, 0u);
      charged_bytes_ -= queued->owned_bytes;
      --charged_events_;
      queue_.erase(queued);
    }
  }

  void Close() {
    base::AutoLock lock(lock_);
    if (closed_) {
      return;
    }
    closed_ = true;
    accepting_ = false;
    active_.clear();
    for (const QueuedTranslationCallback& callback : queue_) {
      CHECK_LE(callback.owned_bytes, charged_bytes_);
      CHECK_GT(charged_events_, 0u);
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

  void OnResult(TranslationRequestToken expected_token,
                TranslationRequestToken returned_token,
                TranslationResult result) {
    size_t max_output_utf8_bytes = 0;
    {
      base::AutoLock lock(lock_);
      if (closed_ || !accepting_) {
        return;
      }
      auto active = std::ranges::find_if(
          active_, [&expected_token](const ActiveRequest& request) {
            return request.token == expected_token;
          });
      if (active == active_.end() || active->callback_in_progress) {
        return;
      }
      active->callback_in_progress = true;
      max_output_utf8_bytes = active->max_output_utf8_bytes;
    }

    QueuedTranslationCallback queued;
    queued.expected_token = expected_token;
    queued.returned_token = returned_token;
    if (auto* success = std::get_if<TranslationSuccess>(&result)) {
      if (success->text.size() > max_output_utf8_bytes) {
        queued.ingress_error =
            TranslationCallbackIngressError::kOutputTooLarge;
        queued.result = InternalTranslatorFailure(kCallbackOutputTooLarge);
      } else {
        queued.result = TranslationSuccess{
            std::string(success->text.data(), success->text.size())};
      }
    } else {
      const TranslatorFailure& failure = std::get<TranslatorFailure>(result);
      if (failure.diagnostic.size() > kMaximumTranslatorDiagnosticBytes) {
        queued.ingress_error =
            TranslationCallbackIngressError::kDiagnosticTooLarge;
        queued.result = InternalTranslatorFailure(kCallbackDiagnosticTooLarge);
      } else {
        TranslatorFailure bounded_failure = failure;
        bounded_failure.diagnostic = std::string(
            failure.diagnostic.data(), failure.diagnostic.size());
        queued.result = std::move(bounded_failure);
      }
    }
    queued.owned_bytes = sizeof(QueuedTranslationCallback);
    if (const auto* success = std::get_if<TranslationSuccess>(&queued.result)) {
      if (!CheckedAdd(success->text.capacity(), &queued.owned_bytes)) {
        ReportOverflow(expected_token);
        return;
      }
    } else if (!CheckedAdd(
                   std::get<TranslatorFailure>(queued.result)
                       .diagnostic.capacity(),
                   &queued.owned_bytes)) {
      ReportOverflow(expected_token);
      return;
    }

    base::AutoLock lock(lock_);
    if (closed_ || !accepting_) {
      return;
    }
    auto active = std::ranges::find_if(
        active_, [&expected_token](const ActiveRequest& request) {
          return request.token == expected_token;
        });
    if (active == active_.end() || !active->callback_in_progress) {
      return;
    }
    if (active_.size() > max_events_ -
                             std::min(charged_events_, max_events_) ||
        queued.owned_bytes > max_bytes_ -
                                 std::min(charged_bytes_, max_bytes_)) {
      OverflowLocked();
      return;
    }
    active_.erase(active);
    charged_bytes_ += queued.owned_bytes;
    ++charged_events_;
    high_water_events_ = std::max(high_water_events_, charged_events_);
    high_water_bytes_ = std::max(high_water_bytes_, charged_bytes_);
    queue_.push_back(std::move(queued));
    ScheduleDrainLocked();
  }

 private:
  struct ActiveRequest {
    TranslationRequestToken token;
    size_t max_output_utf8_bytes = 0;
    bool callback_in_progress = false;
  };

  void ReportOverflow(TranslationRequestToken expected_token) {
    base::AutoLock lock(lock_);
    auto active = std::ranges::find_if(
        active_, [&expected_token](const ActiveRequest& request) {
          return request.token == expected_token;
        });
    if (!closed_ && active != active_.end() &&
        active->callback_in_progress) {
      OverflowLocked();
    }
  }

  void OverflowLocked() EXCLUSIVE_LOCKS_REQUIRED(lock_) {
    if (overflowed_) {
      return;
    }
    overflowed_ = true;
    accepting_ = false;
    active_.clear();
    for (const QueuedTranslationCallback& callback : queue_) {
      CHECK_LE(callback.owned_bytes, charged_bytes_);
      CHECK_GT(charged_events_, 0u);
      charged_bytes_ -= callback.owned_bytes;
      --charged_events_;
    }
    queue_.clear();
    ScheduleDrainLocked();
  }

  void ScheduleDrainLocked() EXCLUSIVE_LOCKS_REQUIRED(lock_) {
    if (drain_scheduled_ || closed_) {
      return;
    }
    drain_scheduled_ = true;
    if (!owner_task_runner_->PostTask(
            FROM_HERE,
            base::BindOnce(&TranslationCallbackMailbox::Drain,
                           shared_from_this()))) {
      closed_ = true;
      active_.clear();
      queue_.clear();
      charged_events_ = 0;
      charged_bytes_ = 0;
      drain_scheduled_ = false;
      drain_callback_.Reset();
    }
  }

  void Drain() {
    std::vector<QueuedTranslationCallback> batch;
    size_t batch_events = 0;
    size_t batch_bytes = 0;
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
    CHECK_LE(batch_events, charged_events_);
    CHECK_LE(batch_bytes, charged_bytes_);
    charged_events_ -= batch_events;
    charged_bytes_ -= batch_bytes;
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

  const size_t max_events_;
  const size_t max_bytes_;
  const scoped_refptr<base::SequencedTaskRunner> owner_task_runner_;

  mutable base::Lock lock_;
  DrainCallback drain_callback_ GUARDED_BY(lock_);
  std::vector<ActiveRequest> active_ GUARDED_BY(lock_);
  std::deque<QueuedTranslationCallback> queue_ GUARDED_BY(lock_);
  size_t charged_events_ GUARDED_BY(lock_) = 0;
  size_t charged_bytes_ GUARDED_BY(lock_) = 0;
  size_t high_water_events_ GUARDED_BY(lock_) = 0;
  size_t high_water_bytes_ GUARDED_BY(lock_) = 0;
  bool drain_scheduled_ GUARDED_BY(lock_) = false;
  bool accepting_ GUARDED_BY(lock_) = true;
  bool overflowed_ GUARDED_BY(lock_) = false;
  bool closed_ GUARDED_BY(lock_) = false;
};

}  // namespace

TypeValidationResult ValidateTranslatedCaptionSurfaceOptions(
    const TranslatedCaptionSurfaceOptions& options) {
  CaptionTextSurfaceOptions caption_options;
  caption_options.surface_id = options.surface_id;
  caption_options.continuous = options.continuous;
  caption_options.requires_independent_stop_and_drain =
      options.requires_independent_stop_and_drain;
  caption_options.stabilizer = options.stabilizer;
  caption_options.output_queue = options.output_queue;
  caption_options.terminal_error_reserve_bytes =
      options.terminal_error_reserve_bytes;
  caption_options.terminal_completion_reserve_bytes =
      options.terminal_completion_reserve_bytes;
  TypeValidationResult caption_validation =
      ValidateCaptionTextSurfaceOptions(caption_options);
  if (!caption_validation.ok()) {
    return caption_validation;
  }
  if (options.stabilizer.display_format.normalize_spacing ||
      options.stabilizer.display_format.capitalize_sentences ||
      options.stabilizer.display_format.append_period_to_final) {
    return InvalidTranslationSurface(
        "Translated caption source stabilization cannot apply display "
        "formatting before translation.");
  }
  if (!ValidateLanguageTag(options.source_language).ok() ||
      !ValidateLanguageTag(options.target_language).ok()) {
    return InvalidTranslationSurface(
        "Translated captions require valid source and target language tags.");
  }
  switch (options.failure_policy) {
    case TranslationFailurePolicy::kContinue:
    case TranslationFailurePolicy::kSourceTextFallback:
    case TranslationFailurePolicy::kCompleteSurface:
      break;
    default:
      return InvalidTranslationSurface(
          "Translated caption failure policy is invalid.");
  }
  if (!options.request_timeout.is_positive() ||
      options.request_timeout > kMaximumRequestTimeout) {
    return InvalidTranslationSurface(
        "Translation request timeout must be positive and finite.");
  }
  if (options.max_retries > kMaximumRetries ||
      options.retry_backoff.is_negative() ||
      options.retry_backoff >= options.request_timeout) {
    return InvalidTranslationSurface(
        "Translation retry count and backoff must be finite and remain within "
        "the absolute request deadline.");
  }
  if (options.max_active_final_requests == 0 ||
      options.max_active_final_requests > kMaximumFinalRequests ||
      options.max_queued_final_requests > kMaximumFinalRequests ||
      options.max_active_final_requests + options.max_queued_final_requests >
          kMaximumFinalRequests) {
    return InvalidTranslationSurface(
        "Translation final-request limits are invalid or exceed the finite "
        "implementation cap.");
  }
  if (options.max_reorder_records == 0 ||
      options.max_reorder_records > kMaximumReorderRecords ||
      options.max_reorder_records < options.max_active_final_requests +
                                        options.max_queued_final_requests + 1) {
    return InvalidTranslationSurface(
        "Translation reorder capacity cannot hold its bounded final and "
        "interim request state.");
  }
  if (options.max_retained_text_bytes == 0 ||
      options.max_retained_text_bytes > kMaximumRetainedTextBytes ||
      options.max_output_utf8_bytes == 0 ||
      options.max_output_utf8_bytes > kMaximumTranslationTextBytes ||
      options.max_output_unicode_scalars == 0 ||
      options.max_output_unicode_scalars > kMaximumTranslationTextBytes ||
      options.stabilizer.max_utf8_bytes > kMaximumTranslationTextBytes) {
    return InvalidTranslationSurface(
        "Translation byte and scalar limits must be positive and within the "
        "finite interface caps.");
  }
  if (options.failure_policy ==
          TranslationFailurePolicy::kSourceTextFallback &&
      (options.max_output_utf8_bytes < options.stabilizer.max_utf8_bytes ||
       options.max_output_unicode_scalars <
           options.stabilizer.max_unicode_scalars)) {
    return InvalidTranslationSurface(
        "Source-text fallback output limits must cover every accepted caption "
        "source revision without truncation.");
  }
  return {};
}

class TranslatedCaptionSurface::Impl {
 public:
  Impl(TranslatedCaptionSurfaceOptions options,
       std::unique_ptr<Translator> translator,
       scoped_refptr<base::SequencedTaskRunner> owner_task_runner,
       TranslationSurfaceEmissionCallback emission_callback,
       TranslationSurfaceFailureCallback failure_callback,
       TranslationSurfaceDrainedCallback drained_callback)
      : options_(std::move(options)),
        translator_(std::move(translator)),
        owner_task_runner_(std::move(owner_task_runner)),
        callback_mailbox_(std::make_shared<TranslationCallbackMailbox>(
            options_.max_reorder_records,
            options_.max_retained_text_bytes,
            owner_task_runner_)),
        emission_callback_(std::move(emission_callback)),
        failure_callback_(std::move(failure_callback)),
        drained_callback_(std::move(drained_callback)),
        source_language_(options_.source_language),
        target_language_(options_.target_language),
        enabled_(options_.initially_enabled),
        configuration_validation_(ValidateConfiguration()) {
    callback_mailbox_->SetDrainCallback(base::BindRepeating(
        &Impl::OnTranslationCallbackBatch, weak_factory_.GetWeakPtr()));
  }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;

  ~Impl() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    Close();
  }

  TypeValidationResult configuration_validation() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return configuration_validation_;
  }

  TranslatedCaptionInputStatus OnCaptionEvent(
      std::shared_ptr<const CanonicalEvent> event) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (closed_ || upstream_completing_) {
      return TranslatedCaptionInputStatus::kClosed;
    }
    if (!configuration_validation_.ok()) {
      return TranslatedCaptionInputStatus::kFailed;
    }
    const CaptionRevision* caption =
        event ? std::get_if<CaptionRevision>(&event->payload) : nullptr;
    if (!event || event->envelope.kind != CanonicalEventKind::kCaptionRevision ||
        event->envelope.event_id == 0 ||
        event->envelope.session_sequence == 0 ||
        event->envelope.trace_graph_id == 0 || !caption ||
        caption->caption_segment_id == 0 || caption->revision == 0 ||
        caption->source_recognition_event_id == 0 ||
        caption->source_recognition_segment_id == 0 ||
        caption->source_recognition_revision == 0 || caption->text.empty() ||
        caption->text.size() > options_.stabilizer.max_utf8_bytes ||
        !base::IsStringUTF8(caption->text) ||
        CountUnicodeScalars(caption->text) >
            options_.stabilizer.max_unicode_scalars) {
      FailSurface(ErrorCode::kTranslatorFailed, CompletionActor::kTranslator,
                  std::nullopt, std::nullopt,
                  "Translated caption input is not a valid canonical caption "
                  "revision.",
                  event ? event->envelope.source_ranges
                        : std::vector<SourceRange>());
      return TranslatedCaptionInputStatus::kFailed;
    }
    if (event->envelope.session_sequence <= last_source_session_sequence_) {
      FailSurface(ErrorCode::kTranslatorFailed, CompletionActor::kTranslator,
                  std::nullopt, std::nullopt,
                  "Translated caption source sequence is not increasing.",
                  event->envelope.source_ranges);
      return TranslatedCaptionInputStatus::kFailed;
    }
    last_source_session_sequence_ = event->envelope.session_sequence;

    const std::string caption_language =
        caption->language.value_or(source_language_);
    if (!ValidateLanguageTag(caption_language).ok()) {
      FailSurface(ErrorCode::kTranslatorFailed, CompletionActor::kTranslator,
                  std::nullopt, std::nullopt,
                  "Translated caption source language is invalid.",
                  event->envelope.source_ranges);
      return TranslatedCaptionInputStatus::kFailed;
    }
    if (!enabled_) {
      source_language_ = caption_language;
      return TranslatedCaptionInputStatus::kSuppressed;
    }
    if (!ApplyLanguageBarrierIfNeeded(caption_language, target_language_,
                                      event)) {
      return TranslatedCaptionInputStatus::kFailed;
    }
    if (SamePrimaryLanguage(caption_language, target_language_)) {
      return TranslatedCaptionInputStatus::kSuppressed;
    }

    if (!EnsureOpenSegment(*caption, event)) {
      return TranslatedCaptionInputStatus::kFailed;
    }
    last_source_caption_event_ = event;
    CHECK(open_segment_.has_value());
    if (caption->revision <= open_segment_->last_source_revision) {
      FailSurface(ErrorCode::kTranslatorFailed, CompletionActor::kTranslator,
                  std::nullopt, std::nullopt,
                  "Translated caption source revision is not increasing.",
                  event->envelope.source_ranges);
      return TranslatedCaptionInputStatus::kFailed;
    }
    open_segment_->last_source_revision = caption->revision;

    if (caption->is_final) {
      return AcceptFinal(*caption, std::move(event));
    }
    return AcceptInterim(*caption, std::move(event));
  }

  TranslatedCaptionInputStatus OnCaptionBoundary(
      std::shared_ptr<const CanonicalEvent> event) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (closed_ || upstream_completing_) {
      return TranslatedCaptionInputStatus::kClosed;
    }
    const SegmentBoundary* boundary =
        event ? std::get_if<SegmentBoundary>(&event->payload) : nullptr;
    if (!event || event->envelope.kind != CanonicalEventKind::kSegmentBoundary ||
        event->envelope.event_id == 0 ||
        event->envelope.session_sequence == 0 || !boundary ||
        boundary->segment_id == 0) {
      FailSurface(ErrorCode::kTranslatorFailed, CompletionActor::kTranslator,
                  std::nullopt, std::nullopt,
                  "Translated caption boundary is invalid.", {});
      return TranslatedCaptionInputStatus::kFailed;
    }
    if (event->envelope.session_sequence <= last_source_session_sequence_) {
      FailSurface(ErrorCode::kTranslatorFailed, CompletionActor::kTranslator,
                  std::nullopt, std::nullopt,
                  "Translated caption boundary sequence is not increasing.",
                  event->envelope.source_ranges);
      return TranslatedCaptionInputStatus::kFailed;
    }
    last_source_session_sequence_ = event->envelope.session_sequence;
    if (!enabled_ || !open_segment_.has_value()) {
      return TranslatedCaptionInputStatus::kSuppressed;
    }
    if (open_segment_->source_caption_segment_id != boundary->segment_id ||
        open_segment_->last_source_revision > boundary->last_revision) {
      FailSurface(ErrorCode::kTranslatorFailed, CompletionActor::kTranslator,
                  std::nullopt, std::nullopt,
                  "Translated caption boundary does not match its open "
                  "caption segment.",
                  event->envelope.source_ranges);
      return TranslatedCaptionInputStatus::kFailed;
    }

    CancelInterim();
    ClearCache();
    const uint64_t last_revision = open_segment_->next_revision - 1;
    if (last_revision != 0) {
      SegmentBoundary translated_boundary;
      translated_boundary.segment_id = open_segment_->translated_segment_id;
      translated_boundary.last_revision = last_revision;
      translated_boundary.reason = boundary->reason;
      translated_boundary.next_session_frame = boundary->next_session_frame;
      EmitPayload(std::move(translated_boundary), event->envelope.source_ranges,
                  event->envelope.trace_graph_id, event);
    }
    open_segment_.reset();
    return last_revision == 0 ? TranslatedCaptionInputStatus::kSuppressed
                              : TranslatedCaptionInputStatus::kAccepted;
  }

  TypeValidationResult ObserveSourceLanguage(
      std::string language,
      std::shared_ptr<const CanonicalEvent> barrier_event) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    TypeValidationResult validation = ValidateLanguageTag(language);
    if (!validation.ok()) {
      return validation;
    }
    if (closed_ || upstream_completing_) {
      return {TypeValidationStatus::kUnsupported,
              "Translated caption surface no longer accepts language updates."};
    }
    if (barrier_event) {
      const LanguageUpdate* update =
          std::get_if<LanguageUpdate>(&barrier_event->payload);
      if (barrier_event->envelope.kind != CanonicalEventKind::kLanguageUpdate ||
          barrier_event->envelope.event_id == 0 ||
          barrier_event->envelope.session_sequence == 0 ||
          barrier_event->envelope.trace_graph_id == 0 || !update ||
          update->language != language ||
          barrier_event->envelope.session_sequence <=
              last_source_session_sequence_) {
        return InvalidTranslationSurface(
            "Translated caption source-language barrier event is invalid or "
            "out of order.");
      }
    }
    if (!enabled_) {
      source_language_ = std::move(language);
      if (barrier_event) {
        last_source_session_sequence_ =
            barrier_event->envelope.session_sequence;
      }
      return {};
    }
    const bool has_translation_work =
        open_segment_.has_value() || !finals_.empty() || interim_ ||
        last_source_caption_event_;
    if (!has_translation_work) {
      source_language_ = std::move(language);
      if (barrier_event) {
        last_source_session_sequence_ =
            barrier_event->envelope.session_sequence;
      }
      return {};
    }
    if (barrier_event) {
      last_source_session_sequence_ = barrier_event->envelope.session_sequence;
    }
    if (!ApplyLanguageBarrierIfNeeded(language, target_language_,
                                      std::move(barrier_event))) {
      return {TypeValidationStatus::kUnsupported,
              "Translated caption source-language barrier failed."};
    }
    return {};
  }

  TypeValidationResult UpdateTargetLanguage(std::string language) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    TypeValidationResult validation = ValidateLanguageTag(language);
    if (!validation.ok()) {
      return validation;
    }
    if (closed_ || upstream_completing_) {
      return {TypeValidationStatus::kUnsupported,
              "Translated caption surface no longer accepts target updates."};
    }
    if (last_source_session_sequence_ == 0 && !open_segment_ &&
        finals_.empty() && !interim_) {
      target_language_ = std::move(language);
      return {};
    }
    if (!ApplyLanguageBarrierIfNeeded(source_language_, language, nullptr)) {
      return {TypeValidationStatus::kUnsupported,
              "Translated caption target-language barrier failed."};
    }
    return {};
  }

  TypeValidationResult SetEnabled(bool enabled) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (closed_ || upstream_completing_) {
      return {TypeValidationStatus::kUnsupported,
              "Translated caption surface no longer accepts enable updates."};
    }
    if (enabled_ == enabled) {
      return {};
    }
    if (translation_generation_ == std::numeric_limits<uint64_t>::max()) {
      return {TypeValidationStatus::kUnsupported,
              "Translation generation overflowed while changing enable state."};
    }
    CancelInterim();
    CancelFinals();
    ClearCache();
    open_segment_.reset();
    last_source_caption_event_.reset();
    ++translation_generation_;
    enabled_ = enabled;
    return {};
  }

  bool enabled() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return enabled_;
  }

  bool BeginUpstreamCompletion(bool abort) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (closed_) {
      return true;
    }
    upstream_completing_ = true;
    begin_completion_in_progress_ = true;
    CancelInterim();
    ClearCache();
    open_segment_.reset();
    if (abort) {
      CancelFinals();
      begin_completion_in_progress_ = false;
      drain_notified_ = true;
      return true;
    }
    Advance();
    begin_completion_in_progress_ = false;
    if (finals_.empty()) {
      drain_notified_ = true;
      return true;
    }
    return false;
  }

  TranslationDrainResult drain_result() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return drain_result_;
  }

  void Close() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (closed_) {
      return;
    }
    closed_ = true;
    callback_mailbox_->Close();
    CancelInterim();
    CancelFinals();
    ClearCache();
    open_segment_.reset();
    last_source_caption_event_.reset();
    weak_factory_.InvalidateWeakPtrs();
    translator_.reset();
  }

  bool closed() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return closed_;
  }

  size_t pending_final_request_count() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return finals_.size();
  }

  bool has_pending_interim_request() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return interim_ != nullptr;
  }

  size_t callback_mailbox_high_water_events() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return callback_mailbox_->high_water_events();
  }

  size_t callback_mailbox_high_water_bytes() const {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    return callback_mailbox_->high_water_bytes();
  }

 private:
  enum class RecordState {
    kQueued,
    kSubmitted,
    kRetryWaiting,
    kResolved,
  };

  struct OpenSegment {
    SegmentId source_caption_segment_id = 0;
    SegmentId translated_segment_id = 0;
    TranslationGeneration translation_generation = 0;
    uint64_t last_source_revision = 0;
    uint64_t next_revision = 1;
  };

  struct RequestRecord {
    TranslationRequestKey key;
    TranslationRequestToken token;
    std::string source_text;
    bool is_final = false;
    base::TimeTicks absolute_deadline;
    std::optional<SessionFrameIndex> audio_start_frame;
    std::optional<SessionFrameIndex> audio_end_frame;
    std::vector<SourceRange> source_ranges;
    TraceGraphId trace_graph_id = 0;
    std::shared_ptr<const CanonicalEvent> source_caption_event;
    uint64_t next_translated_revision = 1;
    RecordState state = RecordState::kQueued;
    bool final_slot_reserved = false;
    bool timed_out = false;
    ErrorCode failure_error_code = ErrorCode::kTranslatorFailed;
    std::optional<TranslatorFailure> failure;
    std::optional<std::string> translated_text;
    base::OneShotTimer deadline_timer;
    base::OneShotTimer retry_timer;
  };

  struct CacheEntry {
    TranslationGeneration translation_generation = 0;
    std::string source_language;
    std::string target_language;
    std::string source_text;
    std::string translated_text;
  };

  TypeValidationResult ValidateConfiguration() const {
    TypeValidationResult options_validation =
        ValidateTranslatedCaptionSurfaceOptions(options_);
    if (!options_validation.ok()) {
      return options_validation;
    }
    if (!translator_ || !owner_task_runner_ || !emission_callback_ ||
        !failure_callback_ || !drained_callback_) {
      return InvalidTranslationSurface(
          "Translated caption surface requires a translator, owner runner, "
          "and all coordinator callbacks.");
    }
    if (!owner_task_runner_->RunsTasksInCurrentSequence()) {
      return InvalidTranslationSurface(
          "Translated caption surface must be created on its owner runner.");
    }
    return {};
  }

  bool ApplyLanguageBarrierIfNeeded(
      const std::string& source_language,
      const std::string& target_language,
      std::shared_ptr<const CanonicalEvent> barrier_event) {
    const bool source_changed = source_language != source_language_;
    const bool target_changed = target_language != target_language_;
    if (!source_changed && !target_changed) {
      return true;
    }
    if (translation_generation_ == std::numeric_limits<uint64_t>::max() ||
        (source_changed &&
         source_language_generation_ == std::numeric_limits<uint64_t>::max()) ||
        (target_changed &&
         target_language_generation_ == std::numeric_limits<uint64_t>::max())) {
      FailSurface(ErrorCode::kTranslatorFailed, CompletionActor::kTranslator,
                  std::nullopt, std::nullopt,
                  "Translation language generation overflowed.",
                  last_source_caption_event_
                      ? last_source_caption_event_->envelope.source_ranges
                      : std::vector<SourceRange>(),
                  last_source_caption_event_);
      return false;
    }

    CancelInterim();
    ClearCache();
    if (open_segment_.has_value()) {
      if (!last_source_caption_event_) {
        FailSurface(ErrorCode::kTranslatorFailed,
                    CompletionActor::kTranslator, std::nullopt, std::nullopt,
                    "Translation language barrier lost its caption source.",
                    {});
        return false;
      }
      const std::shared_ptr<const CanonicalEvent> causal_event =
          barrier_event ? std::move(barrier_event)
                        : last_source_caption_event_;
      if (!causal_event || causal_event->envelope.trace_graph_id == 0) {
        FailSurface(ErrorCode::kTranslatorFailed,
                    CompletionActor::kTranslator, std::nullopt, std::nullopt,
                    "Translation language barrier lost its causal source.",
                    last_source_caption_event_->envelope.source_ranges,
                    last_source_caption_event_);
        return false;
      }
      const uint64_t last_revision = open_segment_->next_revision - 1;
      if (last_revision != 0) {
        SegmentBoundary boundary;
        boundary.segment_id = open_segment_->translated_segment_id;
        boundary.last_revision = last_revision;
        boundary.reason = SegmentBoundaryReason::kLanguageGenerationChange;
        boundary.next_session_frame =
            last_source_caption_event_->envelope.source_ranges.empty()
                ? 0
                : last_source_caption_event_->envelope.source_ranges.back()
                      .end_session_frame;
        EmitPayload(std::move(boundary), causal_event->envelope.source_ranges,
                    causal_event->envelope.trace_graph_id, causal_event);
        if (closed_) {
          return false;
        }
      }
      open_segment_.reset();
    }
    ++translation_generation_;
    if (source_changed) {
      ++source_language_generation_;
      source_language_ = source_language;
    }
    if (target_changed) {
      ++target_language_generation_;
      target_language_ = target_language;
    }
    return true;
  }

  bool EnsureOpenSegment(
      const CaptionRevision& caption,
      const std::shared_ptr<const CanonicalEvent>& source_event) {
    if (open_segment_.has_value()) {
      if (open_segment_->source_caption_segment_id ==
          caption.caption_segment_id) {
        return true;
      }
      FailSurface(ErrorCode::kTranslatorFailed, CompletionActor::kTranslator,
                  std::nullopt, std::nullopt,
                  "A translated caption segment changed before final or "
                  "boundary.",
                  source_event->envelope.source_ranges, source_event);
      return false;
    }
    if (next_translated_segment_id_ == 0) {
      FailSurface(ErrorCode::kTranslatorFailed, CompletionActor::kTranslator,
                  std::nullopt, std::nullopt,
                  "Translated caption segment identifier overflowed.",
                  source_event->envelope.source_ranges, source_event);
      return false;
    }
    OpenSegment segment;
    segment.source_caption_segment_id = caption.caption_segment_id;
    segment.translated_segment_id = next_translated_segment_id_++;
    segment.translation_generation = translation_generation_;
    if (next_translated_segment_id_ == 0) {
      // The assigned maximum identifier remains valid. A subsequent segment
      // will fail before accepting work.
    }
    open_segment_ = std::move(segment);
    return true;
  }

  TranslatedCaptionInputStatus AcceptInterim(
      const CaptionRevision& caption,
      std::shared_ptr<const CanonicalEvent> source_event) {
    CancelInterim();
    std::unique_ptr<RequestRecord> record =
        CreateRecord(caption, source_event, /*is_final=*/false);
    if (!record) {
      return closed_ ? TranslatedCaptionInputStatus::kFailed
                     : TranslatedCaptionInputStatus::kSuppressed;
    }

    if (CacheMatches(*record)) {
      record->translated_text = cache_->translated_text;
      record->state = RecordState::kResolved;
      interim_ = std::move(record);
      Advance();
      return closed_ ? TranslatedCaptionInputStatus::kFailed
                     : TranslatedCaptionInputStatus::kAccepted;
    }
    interim_ = std::move(record);
    StartDeadline(*interim_);
    SubmitRecord(*interim_);
    Advance();
    return closed_ ? TranslatedCaptionInputStatus::kFailed
                   : TranslatedCaptionInputStatus::kAccepted;
  }

  TranslatedCaptionInputStatus AcceptFinal(
      const CaptionRevision& caption,
      std::shared_ptr<const CanonicalEvent> source_event) {
    CancelInterim();
    const bool cache_hit =
        cache_.has_value() && open_segment_.has_value() &&
        cache_->translation_generation == open_segment_->translation_generation &&
        cache_->source_language == source_language_ &&
        cache_->target_language == target_language_ &&
        cache_->source_text == caption.text;

    const size_t maximum_final_records =
        options_.max_active_final_requests +
        options_.max_queued_final_requests;
    if (finals_.size() >= maximum_final_records ||
        TotalRecordCount() >= options_.max_reorder_records) {
      FailSurface(ErrorCode::kTranslationQueueOverflow,
                  CompletionActor::kTranslator, std::nullopt, std::nullopt,
                  "Final translation exceeded its bounded request or reorder "
                  "queue.",
                  source_event->envelope.source_ranges, source_event);
      return TranslatedCaptionInputStatus::kFailed;
    }

    std::unique_ptr<RequestRecord> record =
        CreateRecord(caption, source_event, /*is_final=*/true);
    if (!record) {
      if (!closed_) {
        FailSurface(ErrorCode::kTranslationQueueOverflow,
                    CompletionActor::kTranslator, std::nullopt, std::nullopt,
                    "Final translation exceeded its bounded retained-text "
                    "budget.",
                    source_event->envelope.source_ranges, source_event);
      }
      return TranslatedCaptionInputStatus::kFailed;
    }
    if (cache_hit) {
      record->translated_text = cache_->translated_text;
      record->state = RecordState::kResolved;
    }
    ClearCache();
    open_segment_.reset();
    const bool needs_deadline = record->state != RecordState::kResolved;
    finals_.push_back(std::move(record));
    if (needs_deadline) {
      StartDeadline(*finals_.back());
    }
    Advance();
    return closed_ ? TranslatedCaptionInputStatus::kFailed
                   : TranslatedCaptionInputStatus::kAccepted;
  }

  std::unique_ptr<RequestRecord> CreateRecord(
      const CaptionRevision& caption,
      std::shared_ptr<const CanonicalEvent> source_event,
      bool is_final) {
    CHECK(open_segment_.has_value());
    if (next_request_id_ == 0 ||
        TotalRecordCount() >= options_.max_reorder_records) {
      if (is_final) {
        FailSurface(ErrorCode::kTranslationQueueOverflow,
                    CompletionActor::kTranslator, std::nullopt, std::nullopt,
                    "Translation request identifiers or reorder capacity were "
                    "exhausted.",
                    source_event->envelope.source_ranges, source_event);
      } else {
        EmitQueueOverflowForInterim(caption, source_event);
      }
      return nullptr;
    }
    const base::TimeTicks now = base::TimeTicks::Now();
    if (now.is_null()) {
      FailSurface(ErrorCode::kTranslatorFailed, CompletionActor::kTranslator,
                  std::nullopt, std::nullopt,
                  "Process-monotonic translation clock is unavailable.",
                  source_event->envelope.source_ranges, source_event);
      return nullptr;
    }

    auto record = std::make_unique<RequestRecord>();
    record->key.surface_id = options_.surface_id;
    record->key.translated_segment_id =
        open_segment_->translated_segment_id;
    record->key.translation_generation =
        open_segment_->translation_generation;
    record->key.source_language_generation = source_language_generation_;
    record->key.target_language_generation = target_language_generation_;
    record->key.source_caption_event_id = source_event->envelope.event_id;
    record->key.source_caption_segment_id = caption.caption_segment_id;
    record->key.source_caption_revision = caption.revision;
    record->key.source_language = source_language_;
    record->key.target_language = target_language_;
    record->source_text = caption.text;
    record->key.source_text_sha256 =
        ComputeTranslationSourceDigest(record->source_text);
    record->token = {next_request_id_++, 0};
    record->is_final = is_final;
    record->absolute_deadline = now + options_.request_timeout;
    record->audio_start_frame = caption.audio_start_frame;
    record->audio_end_frame = caption.audio_end_frame;
    record->source_ranges = source_event->envelope.source_ranges;
    record->trace_graph_id = source_event->envelope.trace_graph_id;
    record->source_caption_event = source_event;
    record->next_translated_revision = open_segment_->next_revision;

    const std::optional<size_t> retained = RetainedTextBytes();
    if (!retained.has_value() ||
        record->source_text.capacity() >
            options_.max_retained_text_bytes -
                std::min(*retained, options_.max_retained_text_bytes)) {
      if (is_final) {
        return nullptr;
      }
      EmitQueueOverflowForInterim(caption, source_event);
      return nullptr;
    }
    return record;
  }

  void EmitQueueOverflowForInterim(
      const CaptionRevision& caption,
      const std::shared_ptr<const CanonicalEvent>& source_event) {
    StreamingError error;
    error.scope = ErrorScope::kTranslation;
    error.code = ErrorCode::kTranslationQueueOverflow;
    error.diagnostic =
        "Replaceable interim translation exceeded its bounded state budget.";
    error.terminates_surface = false;
    error.terminates_session = false;
    error.source_ranges = source_event->envelope.source_ranges;
    if (open_segment_.has_value() && next_request_id_ != 0) {
      TranslationRequestKey key;
      key.surface_id = options_.surface_id;
      key.translated_segment_id = open_segment_->translated_segment_id;
      key.translation_generation = open_segment_->translation_generation;
      key.source_language_generation = source_language_generation_;
      key.target_language_generation = target_language_generation_;
      key.source_caption_event_id = source_event->envelope.event_id;
      key.source_caption_segment_id = caption.caption_segment_id;
      key.source_caption_revision = caption.revision;
      key.source_text_sha256 =
          ComputeTranslationSourceDigest(caption.text);
      key.source_language = source_language_;
      key.target_language = target_language_;
      error.translation_request = std::move(key);
    }
    EmitPayload(std::move(error), source_event->envelope.source_ranges,
                source_event->envelope.trace_graph_id, source_event);
  }

  void StartDeadline(RequestRecord& record) {
    const TranslationRequestId request_id = record.token.request_id;
    const base::TimeDelta remaining =
        record.absolute_deadline - base::TimeTicks::Now();
    if (!remaining.is_positive()) {
      ResolveFailure(record, TimeoutTranslatorFailure(),
                     ErrorCode::kTranslatorFailed, /*timed_out=*/true);
      return;
    }
    record.deadline_timer.Start(
        FROM_HERE, remaining,
        base::BindOnce(&Impl::OnDeadline, weak_factory_.GetWeakPtr(),
                       request_id));
  }

  TranslationRequest BuildRequest(const RequestRecord& record) const {
    TranslationRequest request;
    request.token = record.token;
    request.key = record.key;
    request.source_text = record.source_text;
    request.is_final = record.is_final;
    request.absolute_deadline = record.absolute_deadline;
    request.max_output_utf8_bytes = options_.max_output_utf8_bytes;
    return request;
  }

  void SubmitRecord(RequestRecord& record) {
    if (closed_ || record.state == RecordState::kResolved) {
      return;
    }
    if (base::TimeTicks::Now() >= record.absolute_deadline) {
      ResolveFailure(record, TimeoutTranslatorFailure(),
                     ErrorCode::kTranslatorFailed, /*timed_out=*/true);
      return;
    }
    if (record.is_final && !record.final_slot_reserved) {
      record.final_slot_reserved = true;
      ++active_final_requests_;
    }
    record.state = RecordState::kSubmitted;
    const TranslationRequestToken expected_token = record.token;
    TranslationRequest request = BuildRequest(record);
    if (!callback_mailbox_->Activate(expected_token,
                                     options_.max_output_utf8_bytes)) {
      ResolveFailure(
          record,
          InternalTranslatorFailure(
              "Translation callback mailbox could not reserve bounded state."),
          ErrorCode::kTranslationQueueOverflow, /*timed_out=*/false);
      return;
    }
    TranslationCallback callback = base::BindOnce(
        &TranslationCallbackMailbox::OnResult, callback_mailbox_,
        expected_token);
    TranslationSubmitResult submit_result =
        translator_->Translate(std::move(request), std::move(callback));
    TypeValidationResult validation =
        ValidateTranslationSubmitResult(submit_result);
    if (!validation.ok()) {
      callback_mailbox_->Deactivate(expected_token);
      ResolveFailure(record, InternalTranslatorFailure(validation.diagnostic),
                     ErrorCode::kTranslatorFailed, /*timed_out=*/false);
      return;
    }
    if (submit_result.status != TranslationSubmitStatus::kAccepted) {
      callback_mailbox_->Deactivate(expected_token);
      HandleAttemptFailure(record, *submit_result.failure);
    }
  }

  void OnTranslationCallbackBatch(
      std::vector<QueuedTranslationCallback> callbacks,
      bool overflowed) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (closed_) {
      return;
    }
    for (QueuedTranslationCallback& callback : callbacks) {
      OnTranslationResult(callback.expected_token, callback.returned_token,
                          std::move(callback.result), callback.ingress_error);
      if (closed_) {
        return;
      }
    }
    if (overflowed && !closed_) {
      FailSurface(
          ErrorCode::kTranslationQueueOverflow,
          CompletionActor::kTranslator, std::nullopt, std::nullopt,
          "Translation callback mailbox exceeded its bounded count or byte "
          "budget.",
          last_source_caption_event_
              ? last_source_caption_event_->envelope.source_ranges
              : std::vector<SourceRange>(),
          last_source_caption_event_);
    }
  }

  void OnTranslationResult(
      TranslationRequestToken expected_token,
      TranslationRequestToken returned_token,
      TranslationResult result,
      TranslationCallbackIngressError ingress_error) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (closed_) {
      return;
    }
    RequestRecord* record = FindRecord(expected_token.request_id);
    if (!record || record->token != expected_token ||
        record->state != RecordState::kSubmitted) {
      return;
    }
    if (returned_token != expected_token) {
      ResolveFailure(*record,
                     InternalTranslatorFailure(
                         "Translator callback token did not match its request."),
                     ErrorCode::kTranslatorFailed, /*timed_out=*/false);
      Advance();
      return;
    }
    if (ingress_error != TranslationCallbackIngressError::kNone) {
      ResolveFailure(
          *record,
          InternalTranslatorFailure(
              ingress_error == TranslationCallbackIngressError::kOutputTooLarge
                  ? kCallbackOutputTooLarge
                  : kCallbackDiagnosticTooLarge),
          ingress_error == TranslationCallbackIngressError::kOutputTooLarge
              ? ErrorCode::kTranslatorTextEncoding
              : ErrorCode::kTranslatorFailed,
          /*timed_out=*/false);
      Advance();
      return;
    }
    if (base::TimeTicks::Now() >= record->absolute_deadline) {
      ResolveFailure(*record, TimeoutTranslatorFailure(),
                     ErrorCode::kTranslatorFailed, /*timed_out=*/true);
      Advance();
      return;
    }

    TranslationRequest request = BuildRequest(*record);
    TypeValidationResult validation =
        ValidateTranslationResultForRequest(request, result);
    if (!validation.ok()) {
      const bool text_failure = std::holds_alternative<TranslationSuccess>(result);
      ResolveFailure(
          *record, InternalTranslatorFailure(validation.diagnostic),
          text_failure ? ErrorCode::kTranslatorTextEncoding
                       : ErrorCode::kTranslatorFailed,
          /*timed_out=*/false);
      Advance();
      return;
    }
    if (auto* failure = std::get_if<TranslatorFailure>(&result)) {
      HandleAttemptFailure(*record, std::move(*failure));
      Advance();
      return;
    }

    std::string translated_text =
        std::get<TranslationSuccess>(std::move(result)).text;
    std::string bounded_copy(translated_text.data(), translated_text.size());
    const std::optional<size_t> retained = RetainedTextBytes();
    if (!retained.has_value() ||
        bounded_copy.capacity() >
            options_.max_retained_text_bytes -
                std::min(*retained, options_.max_retained_text_bytes)) {
      ResolveFailure(
          *record,
          InternalTranslatorFailure(
              "Translated result exceeded the bounded retained-text budget."),
          ErrorCode::kTranslationQueueOverflow, /*timed_out=*/false);
      Advance();
      return;
    }
    ResolveSuccess(*record, std::move(bounded_copy));
    Advance();
  }

  void HandleAttemptFailure(RequestRecord& record, TranslatorFailure failure) {
    const bool timed_out = failure.code == TranslatorFailureCode::kTimeout;
    const base::TimeTicks now = base::TimeTicks::Now();
    const bool can_retry =
        failure.retryable && record.token.attempt < options_.max_retries &&
        !now.is_null() && now < record.absolute_deadline &&
        options_.retry_backoff < record.absolute_deadline - now;
    if (!can_retry) {
      ResolveFailure(record, std::move(failure),
                     ErrorCode::kTranslatorFailed, timed_out);
      return;
    }
    record.state = RecordState::kRetryWaiting;
    record.retry_timer.Start(
        FROM_HERE, options_.retry_backoff,
        base::BindOnce(&Impl::OnRetry, weak_factory_.GetWeakPtr(),
                       record.token.request_id, record.token.attempt));
  }

  void OnRetry(TranslationRequestId request_id, uint32_t previous_attempt) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    RequestRecord* record = FindRecord(request_id);
    if (!record || record->state != RecordState::kRetryWaiting ||
        record->token.attempt != previous_attempt || closed_) {
      return;
    }
    if (record->token.attempt == std::numeric_limits<uint32_t>::max()) {
      ResolveFailure(
          *record,
          InternalTranslatorFailure("Translation retry token overflowed."),
          ErrorCode::kTranslatorFailed, /*timed_out=*/false);
      Advance();
      return;
    }
    ++record->token.attempt;
    SubmitRecord(*record);
    Advance();
  }

  void OnDeadline(TranslationRequestId request_id) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    RequestRecord* record = FindRecord(request_id);
    if (!record || record->state == RecordState::kResolved || closed_) {
      return;
    }
    if (record->state == RecordState::kSubmitted) {
      callback_mailbox_->Deactivate(record->token);
      translator_->Cancel(record->token);
    }
    ResolveFailure(*record, TimeoutTranslatorFailure(),
                   ErrorCode::kTranslatorFailed, /*timed_out=*/true);
    Advance();
  }

  void ResolveSuccess(RequestRecord& record, std::string translated_text) {
    ReleaseFinalSlot(record);
    record.deadline_timer.Stop();
    record.retry_timer.Stop();
    record.translated_text = std::move(translated_text);
    record.failure.reset();
    record.state = RecordState::kResolved;
  }

  void ResolveFailure(RequestRecord& record,
                      TranslatorFailure failure,
                      ErrorCode error_code,
                      bool timed_out) {
    ReleaseFinalSlot(record);
    record.deadline_timer.Stop();
    record.retry_timer.Stop();
    record.failure = std::move(failure);
    record.failure_error_code = error_code;
    record.timed_out = timed_out;
    record.translated_text.reset();
    record.state = RecordState::kResolved;
  }

  void ReleaseFinalSlot(RequestRecord& record) {
    if (!record.final_slot_reserved) {
      return;
    }
    CHECK_GT(active_final_requests_, 0u);
    --active_final_requests_;
    record.final_slot_reserved = false;
  }

  void Advance() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (closed_) {
      return;
    }
    if (advancing_) {
      advance_again_ = true;
      return;
    }
    advancing_ = true;
    do {
      advance_again_ = false;
      SubmitQueuedFinals();
      while (!closed_ && !finals_.empty() &&
             finals_.front()->state == RecordState::kResolved) {
        std::unique_ptr<RequestRecord> record = std::move(finals_.front());
        finals_.pop_front();
        PublishResolved(*record);
        SubmitQueuedFinals();
      }
      if (!closed_ && finals_.empty() && interim_ &&
          interim_->state == RecordState::kResolved) {
        std::unique_ptr<RequestRecord> record = std::move(interim_);
        PublishResolved(*record);
      }
    } while (!closed_ && advance_again_);
    advancing_ = false;
    MaybeNotifyDrained();
  }

  void SubmitQueuedFinals() {
    while (!closed_ &&
           active_final_requests_ < options_.max_active_final_requests) {
      auto queued = std::ranges::find_if(
          finals_, [](const std::unique_ptr<RequestRecord>& record) {
            return record->state == RecordState::kQueued;
          });
      if (queued == finals_.end()) {
        return;
      }
      SubmitRecord(**queued);
      if ((*queued)->state == RecordState::kQueued) {
        return;
      }
    }
  }

  void PublishResolved(RequestRecord& record) {
    if (record.translated_text.has_value()) {
      EmitRevision(record, *record.translated_text,
                   TranslationStatus::kTranslated);
      if (!record.is_final && !closed_) {
        CacheEntry cache;
        cache.translation_generation = record.key.translation_generation;
        cache.source_language = record.key.source_language;
        cache.target_language = record.key.target_language;
        cache.source_text = std::move(record.source_text);
        cache.translated_text = std::move(*record.translated_text);
        cache_ = std::move(cache);
      }
      return;
    }
    CHECK(record.failure.has_value());
    if (!record.is_final) {
      EmitTranslationError(record, /*terminates_surface=*/false);
      return;
    }
    if (options_.failure_policy ==
        TranslationFailurePolicy::kCompleteSurface) {
      FailSurface(record.failure_error_code,
                  record.timed_out ? CompletionActor::kTimeoutPolicy
                                   : CompletionActor::kTranslator,
                  record.timed_out
                      ? std::optional<TimeoutKind>(TimeoutKind::kTranslation)
                      : std::nullopt,
                  record.key, record.failure->diagnostic,
                  record.source_ranges, record.source_caption_event);
      return;
    }

    const bool final_continue_while_completing =
        upstream_completing_ &&
        options_.failure_policy == TranslationFailurePolicy::kContinue;
    if (final_continue_while_completing) {
      // No future source segment can recover this surface. Preserve the first
      // source-ordered failure for the coordinator's reserved terminal pair
      // and let this failure policy cancel any later accepted finals.
      if (!drain_result_.failed) {
        drain_result_.failed = true;
        drain_result_.timeout_kind =
            record.timed_out
                ? std::optional<TimeoutKind>(TimeoutKind::kTranslation)
                : std::nullopt;
        drain_result_.initiating_actor =
            record.timed_out ? CompletionActor::kTimeoutPolicy
                             : CompletionActor::kTranslator;
        drain_result_.error_code = record.failure_error_code;
        drain_result_.request = record.key;
        drain_result_.diagnostic = record.failure->diagnostic;
        drain_result_.source_ranges = record.source_ranges;
        drain_result_.trace_graph_id = record.trace_graph_id;
        drain_result_.source_event = record.source_caption_event;
        drain_result_.final_translation_abandoned = !finals_.empty();

        const uint64_t last_revision = record.next_translated_revision - 1;
        if (last_revision != 0) {
          SegmentBoundary boundary;
          boundary.segment_id = record.key.translated_segment_id;
          boundary.last_revision = last_revision;
          boundary.reason = SegmentBoundaryReason::kSurfacePolicy;
          boundary.next_session_frame = record.audio_end_frame.value_or(0);
          drain_result_.terminal_boundary = std::move(boundary);
        }
        CancelFinals();
      }
      return;
    }

    EmitTranslationError(record, /*terminates_surface=*/false);
    if (closed_) {
      return;
    }
    if (options_.failure_policy ==
        TranslationFailurePolicy::kSourceTextFallback) {
      EmitRevision(record, record.source_text,
                   TranslationStatus::kSourceTextFallback);
      return;
    }

    const uint64_t last_revision = record.next_translated_revision - 1;
    if (last_revision != 0) {
      SegmentBoundary boundary;
      boundary.segment_id = record.key.translated_segment_id;
      boundary.last_revision = last_revision;
      boundary.reason = SegmentBoundaryReason::kSurfacePolicy;
      boundary.next_session_frame = record.audio_end_frame.value_or(0);
      EmitPayload(std::move(boundary), record.source_ranges,
                  record.trace_graph_id, record.source_caption_event);
    }
  }

  void EmitRevision(RequestRecord& record,
                    const std::string& text,
                    TranslationStatus status) {
    std::string display_text = text;
    if (status == TranslationStatus::kTranslated &&
        IsEnglishCaptionLanguage(record.key.target_language)) {
      TypeValidationResult formatting = FormatCaptionDisplayText(
          text, record.is_final, options_.target_display_format,
          options_.max_output_utf8_bytes, options_.max_output_unicode_scalars,
          &display_text);
      if (!formatting.ok()) {
        FailSurface(ErrorCode::kTranslatorTextEncoding,
                    CompletionActor::kTranslator, std::nullopt, record.key,
                    std::move(formatting.diagnostic), record.source_ranges,
                    record.source_caption_event);
        return;
      }
    }

    uint64_t revision = 0;
    if (record.is_final) {
      revision = record.next_translated_revision;
      if (revision == 0) {
        FailSurface(ErrorCode::kTranslatorFailed,
                    CompletionActor::kTranslator, std::nullopt, record.key,
                    "Final translated revision identifier overflowed.",
                    record.source_ranges, record.source_caption_event);
        return;
      }
    } else {
      if (!open_segment_.has_value() ||
          open_segment_->translated_segment_id !=
              record.key.translated_segment_id ||
          open_segment_->translation_generation !=
              record.key.translation_generation ||
          open_segment_->next_revision == 0) {
        return;
      }
      revision = open_segment_->next_revision++;
    }

    TranslatedCaptionRevision translated;
    translated.translated_segment_id = record.key.translated_segment_id;
    translated.translation_generation = record.key.translation_generation;
    translated.source_caption_event_id = record.key.source_caption_event_id;
    translated.source_caption_segment_id =
        record.key.source_caption_segment_id;
    translated.source_caption_revision = record.key.source_caption_revision;
    translated.source_text_sha256 = record.key.source_text_sha256;
    translated.translated_revision = revision;
    translated.source_language = record.key.source_language;
    translated.target_language = record.key.target_language;
    translated.text = std::move(display_text);
    translated.is_final = record.is_final;
    translated.status = status;
    translated.audio_start_frame = record.audio_start_frame;
    translated.audio_end_frame = record.audio_end_frame;
    TypeValidationResult validation = ValidateTranslatedCaptionRevision(
        translated, options_.max_output_utf8_bytes,
        options_.max_output_unicode_scalars);
    if (!validation.ok() ||
        (status == TranslationStatus::kSourceTextFallback &&
         ComputeTranslationSourceDigest(text) !=
             record.key.source_text_sha256)) {
      FailSurface(
          ErrorCode::kTranslatorTextEncoding, CompletionActor::kTranslator,
          std::nullopt, record.key,
          validation.ok()
              ? "Source-text fallback digest does not match its exact source."
              : std::move(validation.diagnostic),
          record.source_ranges, record.source_caption_event);
      return;
    }
    EmitPayload(std::move(translated), record.source_ranges,
                record.trace_graph_id, record.source_caption_event);
  }

  void EmitTranslationError(const RequestRecord& record,
                            bool terminates_surface) {
    StreamingError error;
    error.scope = ErrorScope::kTranslation;
    error.code = record.failure_error_code;
    error.diagnostic = record.failure->diagnostic;
    error.terminates_surface = terminates_surface;
    error.terminates_session = false;
    error.translation_request = record.key;
    error.source_ranges = record.source_ranges;
    EmitPayload(std::move(error), record.source_ranges, record.trace_graph_id,
                record.source_caption_event);
  }

  template <typename Payload>
  void EmitPayload(
      Payload payload,
      std::vector<SourceRange> source_ranges,
      TraceGraphId trace_graph_id,
      std::shared_ptr<const CanonicalEvent> source_event = nullptr) {
    if (closed_) {
      return;
    }
    TranslationSurfaceEmission emission;
    emission.payload = std::move(payload);
    emission.source_ranges = std::move(source_ranges);
    emission.trace_graph_id = trace_graph_id;
    emission.source_event = std::move(source_event);
    emission_callback_.Run(std::move(emission));
  }

  void FailSurface(
      ErrorCode code,
      CompletionActor actor,
      std::optional<TimeoutKind> timeout_kind,
      std::optional<TranslationRequestKey> request,
      std::string diagnostic,
      std::vector<SourceRange> source_ranges,
      std::shared_ptr<const CanonicalEvent> source_event = nullptr) {
    if (closed_ || terminal_failure_reported_) {
      return;
    }
    terminal_failure_reported_ = true;
    TranslationSurfaceFailure failure;
    failure.code = code;
    failure.initiating_actor = actor;
    failure.timeout_kind = timeout_kind;
    failure.request = std::move(request);
    failure.diagnostic = std::move(diagnostic);
    failure.source_ranges = std::move(source_ranges);
    failure.trace_graph_id =
        source_event ? source_event->envelope.trace_graph_id : 0;
    failure.source_event = std::move(source_event);
    Close();
    failure_callback_.Run(std::move(failure));
  }

  bool CacheMatches(const RequestRecord& record) const {
    return cache_.has_value() &&
           cache_->translation_generation == record.key.translation_generation &&
           cache_->source_language == record.key.source_language &&
           cache_->target_language == record.key.target_language &&
           cache_->source_text == record.source_text;
  }

  void ClearCache() { cache_.reset(); }

  void CancelInterim() {
    if (!interim_) {
      return;
    }
    if (translator_ && interim_->state == RecordState::kSubmitted) {
      callback_mailbox_->Deactivate(interim_->token);
      translator_->Cancel(interim_->token);
    }
    interim_->deadline_timer.Stop();
    interim_->retry_timer.Stop();
    interim_.reset();
  }

  void CancelFinals() {
    for (const std::unique_ptr<RequestRecord>& record : finals_) {
      if (translator_ && record->state == RecordState::kSubmitted) {
        callback_mailbox_->Deactivate(record->token);
        translator_->Cancel(record->token);
      }
      record->deadline_timer.Stop();
      record->retry_timer.Stop();
    }
    finals_.clear();
    active_final_requests_ = 0;
  }

  RequestRecord* FindRecord(TranslationRequestId request_id) {
    if (interim_ && interim_->token.request_id == request_id) {
      return interim_.get();
    }
    for (const std::unique_ptr<RequestRecord>& record : finals_) {
      if (record->token.request_id == request_id) {
        return record.get();
      }
    }
    return nullptr;
  }

  size_t TotalRecordCount() const {
    return finals_.size() + (interim_ ? 1u : 0u);
  }

  std::optional<size_t> RetainedTextBytes() const {
    size_t total = 0;
    auto add_record = [&total](const RequestRecord& record) {
      return CheckedAdd(record.source_text.capacity(), &total) &&
             (!record.translated_text.has_value() ||
              CheckedAdd(record.translated_text->capacity(), &total));
    };
    if (interim_ && !add_record(*interim_)) {
      return std::nullopt;
    }
    for (const std::unique_ptr<RequestRecord>& record : finals_) {
      if (!add_record(*record)) {
        return std::nullopt;
      }
    }
    if (cache_.has_value() &&
        (!CheckedAdd(cache_->source_text.capacity(), &total) ||
         !CheckedAdd(cache_->translated_text.capacity(), &total))) {
      return std::nullopt;
    }
    return total;
  }

  void MaybeNotifyDrained() {
    if (closed_ || !upstream_completing_ || begin_completion_in_progress_ ||
        drain_notified_ || !finals_.empty()) {
      return;
    }
    drain_notified_ = true;
    drained_callback_.Run(drain_result());
  }

  const TranslatedCaptionSurfaceOptions options_;
  std::unique_ptr<Translator> translator_;
  const scoped_refptr<base::SequencedTaskRunner> owner_task_runner_;
  const std::shared_ptr<TranslationCallbackMailbox> callback_mailbox_;
  const TranslationSurfaceEmissionCallback emission_callback_;
  const TranslationSurfaceFailureCallback failure_callback_;
  const TranslationSurfaceDrainedCallback drained_callback_;
  std::string source_language_;
  std::string target_language_;
  bool enabled_ = true;
  TypeValidationResult configuration_validation_;

  std::optional<OpenSegment> open_segment_;
  std::shared_ptr<const CanonicalEvent> last_source_caption_event_;
  std::unique_ptr<RequestRecord> interim_;
  std::deque<std::unique_ptr<RequestRecord>> finals_;
  std::optional<CacheEntry> cache_;
  size_t active_final_requests_ = 0;
  SegmentId next_translated_segment_id_ = 1;
  TranslationRequestId next_request_id_ = 1;
  TranslationGeneration translation_generation_ = 1;
  LanguageGeneration source_language_generation_ = 1;
  LanguageGeneration target_language_generation_ = 1;
  uint64_t last_source_session_sequence_ = 0;
  bool upstream_completing_ = false;
  bool begin_completion_in_progress_ = false;
  bool drain_notified_ = false;
  TranslationDrainResult drain_result_;
  bool advancing_ = false;
  bool advance_again_ = false;
  bool terminal_failure_reported_ = false;
  bool closed_ = false;

  SEQUENCE_CHECKER(sequence_checker_);
  base::WeakPtrFactory<Impl> weak_factory_{this};
};

TranslatedCaptionSurface::TranslatedCaptionSurface(
    TranslatedCaptionSurfaceOptions options,
    std::unique_ptr<Translator> translator,
    scoped_refptr<base::SequencedTaskRunner> owner_task_runner,
    TranslationSurfaceEmissionCallback emission_callback,
    TranslationSurfaceFailureCallback failure_callback,
    TranslationSurfaceDrainedCallback drained_callback)
    : impl_(std::make_unique<Impl>(
          std::move(options), std::move(translator),
          std::move(owner_task_runner), std::move(emission_callback),
          std::move(failure_callback), std::move(drained_callback))) {}

TranslatedCaptionSurface::~TranslatedCaptionSurface() = default;

TypeValidationResult
TranslatedCaptionSurface::configuration_validation() const {
  return impl_->configuration_validation();
}

TranslatedCaptionInputStatus TranslatedCaptionSurface::OnCaptionEvent(
    std::shared_ptr<const CanonicalEvent> event) {
  return impl_->OnCaptionEvent(std::move(event));
}

TranslatedCaptionInputStatus TranslatedCaptionSurface::OnCaptionBoundary(
    std::shared_ptr<const CanonicalEvent> event) {
  return impl_->OnCaptionBoundary(std::move(event));
}

TypeValidationResult TranslatedCaptionSurface::ObserveSourceLanguage(
    std::string language,
    std::shared_ptr<const CanonicalEvent> barrier_event) {
  return impl_->ObserveSourceLanguage(std::move(language),
                                      std::move(barrier_event));
}

TypeValidationResult TranslatedCaptionSurface::UpdateTargetLanguage(
    std::string language) {
  return impl_->UpdateTargetLanguage(std::move(language));
}

TypeValidationResult TranslatedCaptionSurface::SetEnabled(bool enabled) {
  return impl_->SetEnabled(enabled);
}

bool TranslatedCaptionSurface::enabled() const {
  return impl_->enabled();
}

bool TranslatedCaptionSurface::BeginUpstreamCompletion(bool abort) {
  return impl_->BeginUpstreamCompletion(abort);
}

TranslationDrainResult TranslatedCaptionSurface::drain_result() const {
  return impl_->drain_result();
}

void TranslatedCaptionSurface::Close() {
  impl_->Close();
}

bool TranslatedCaptionSurface::closed() const {
  return impl_->closed();
}

size_t TranslatedCaptionSurface::pending_final_request_count() const {
  return impl_->pending_final_request_count();
}

bool TranslatedCaptionSurface::has_pending_interim_request() const {
  return impl_->has_pending_interim_request();
}

size_t TranslatedCaptionSurface::callback_mailbox_high_water_events() const {
  return impl_->callback_mailbox_high_water_events();
}

size_t TranslatedCaptionSurface::callback_mailbox_high_water_bytes() const {
  return impl_->callback_mailbox_high_water_bytes();
}

}  // namespace speech_harness
