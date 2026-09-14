#include "tools/speech_harness/recognition_session_coordinator.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "base/functional/bind.h"
#include "base/run_loop.h"
#include "base/synchronization/lock.h"
#include "base/synchronization/waitable_event.h"
#include "base/task/sequenced_task_runner.h"
#include "base/task/single_thread_task_executor.h"
#include "base/threading/thread.h"
#include "base/time/time.h"
#include "tools/speech_harness/live_caption_stabilizer.h"
#include "tools/speech_harness/scripted_translator.h"

namespace speech_harness {
namespace {

#define TEST_CHECK(condition)                                                \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::cerr << __func__ << ":" << __LINE__ << ": check failed: "       \
                << #condition << std::endl;                                  \
      return false;                                                          \
    }                                                                        \
  } while (false)

PcmStreamDescriptor MonoDescriptor() {
  return {PcmSampleFormat::kS16Le, 16000, 1, PcmChannelLayout::kMono};
}

SessionCoordinatorOptions DefaultCoordinatorOptions() {
  SessionCoordinatorOptions options;
  options.session_id = 1;
  options.backend_options.pcm = MonoDescriptor();
  options.backend_options.primary_language = "en-US";
  options.backend_options.continuous = true;
  options.backend_options.interim_results = true;
  options.backend_options.max_alternatives = 1;
  options.max_queued_audio_frames = 64;
  options.backend_stall_timeout = base::Seconds(5);
  options.finalization_timeout = base::Seconds(5);
  options.reconnect_timeout = base::Seconds(30);
  options.terminal_output_timeout = base::Seconds(5);
  options.backend_callback_queue = {32, 64 * 1024};
  options.max_accepted_source_ranges = 64;
  options.max_submitted_source_ranges = 64;
  options.max_discarded_source_ranges = 64;
  return options;
}

RawTextSurfaceOptions SurfaceOptions(SurfaceId surface_id,
                                     bool interim_results = true,
                                     uint32_t max_alternatives = 1) {
  RawTextSurfaceOptions options;
  options.surface_id = surface_id;
  options.interim_results = interim_results;
  options.max_alternatives = max_alternatives;
  options.continuous = true;
  options.output_queue = {32, 64 * 1024};
  return options;
}

TranslatedCaptionSurfaceOptions TranslatedSurfaceOptions(
    SurfaceId surface_id,
    TranslationFailurePolicy failure_policy =
        TranslationFailurePolicy::kContinue) {
  TranslatedCaptionSurfaceOptions options;
  options.surface_id = surface_id;
  options.source_language = "en-US";
  options.target_language = "es";
  options.failure_policy = failure_policy;
  options.stabilizer = {0, 1024, 256};
  options.output_queue = {32, 64 * 1024};
  return options;
}

ScriptedTranslatorScript AnyValidTranslationScript(size_t request_count) {
  ScriptedTranslatorScript script;
  script.expectations.resize(request_count);
  for (ScriptedTranslationExpectation& expectation : script.expectations) {
    expectation.match_mode = ScriptedTranslationMatchMode::kAnyValid;
  }
  return script;
}

BackendCapabilities DefaultCapabilities(uint64_t initial_writable_frames = 64) {
  BackendCapabilities capabilities;
  capabilities.max_submission_frames = 64;
  capabilities.audio_capacity_frames = 64;
  capabilities.initial_writable_frames = initial_writable_frames;
  capabilities.reports_result_timing = true;
  capabilities.reports_language = true;
  capabilities.max_alternatives = 4;
  return capabilities;
}

SourceRange MakeSourceRange(uint64_t first_frame, uint64_t end_frame) {
  SourceRange range;
  range.source_epoch = 1;
  range.first_epoch_frame = first_frame;
  range.end_epoch_frame = end_frame;
  range.first_session_frame = first_frame;
  range.end_session_frame = end_frame;
  return range;
}

bool SameSourceRanges(const std::vector<SourceRange>& left,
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

BackendRecognitionResult MakeResult(
    std::string text,
    bool is_final,
    uint64_t first_frame,
    uint64_t end_frame,
    std::optional<std::string> second_alternative = std::nullopt) {
  BackendRecognitionResult result;
  result.hypotheses.push_back({std::move(text), 0.9f});
  if (second_alternative.has_value()) {
    result.hypotheses.push_back({std::move(*second_alternative), 0.5f});
  }
  result.is_final = is_final;
  result.audio_start_frame = first_frame;
  result.audio_end_frame = end_frame;
  result.source_ranges.push_back(MakeSourceRange(first_frame, end_frame));
  return result;
}

BackendLanguageUpdate MakeLanguage(std::string language,
                                   uint64_t applies_from_frame) {
  BackendLanguageUpdate update;
  update.language = std::move(language);
  update.confidence = 0.75f;
  update.application_status = LanguageApplicationStatus::kApplied;
  update.applies_from_frame = applies_from_frame;
  return update;
}

BackendNoMatchEvent MakeNoMatch(uint64_t first_frame, uint64_t end_frame) {
  BackendNoMatchEvent no_match;
  no_match.reason = BackendNoMatchReason::kBackendNoMatch;
  no_match.audio_start_frame = first_frame;
  no_match.audio_end_frame = end_frame;
  no_match.source_ranges.push_back(MakeSourceRange(first_frame, end_frame));
  return no_match;
}

PcmAudioFrame MakeAudioFrame(uint64_t first_frame, uint64_t frame_count) {
  PcmAudioFrame frame;
  frame.source_epoch = 1;
  frame.first_frame_index = first_frame;
  frame.frame_count = frame_count;
  auto samples = std::make_shared<std::vector<int16_t>>();
  for (uint64_t index = 0; index < frame_count; ++index) {
    samples->push_back(static_cast<int16_t>(first_frame + index));
  }
  frame.samples = std::move(samples);
  return frame;
}

bool OpenAndSubmitAudio(RecognitionSessionCoordinator* coordinator,
                        uint64_t frame_count) {
  if (coordinator->OpenSourceEpoch(1, {}).status !=
      BackendCommandStatus::kAccepted) {
    return false;
  }
  PcmAudioFrame frame = MakeAudioFrame(0, frame_count);
  return coordinator->SubmitAudio(&frame).status ==
             AudioSubmitStatus::kAccepted &&
         !frame.samples;
}

struct FakeBackendLifetimeState {
  int abort_count = 0;
  int destruction_count = 0;
};

class FakeBackend final : public RecognitionBackend {
 public:
  explicit FakeBackend(
      std::shared_ptr<FakeBackendLifetimeState> lifetime_state = nullptr)
      : lifetime_state_(std::move(lifetime_state)) {}

  ~FakeBackend() override {
    if (lifetime_state_) {
      ++lifetime_state_->destruction_count;
    }
  }

  BackendStartResult Start(
      const RecognitionBackendOptions& options,
      BackendStreamToken token,
      std::weak_ptr<RecognitionBackendClient> client) override {
    ++start_count;
    started_options = options;
    token_ = token;
    client_ = std::move(client);
    return start_result;
  }

  AudioSubmitResult SubmitAudio(const BackendAudioFrame& frame) override {
    ++submit_count;
    if (!frame.samples || frame.first_sample > frame.samples->size() ||
        frame.frame_count > frame.samples->size() - frame.first_sample) {
      return {AudioSubmitStatus::kProtocolError, 0, 0,
              "Fake backend received an invalid audio view."};
    }
    submitted_session_frames.push_back(frame.first_session_frame);
    submitted_frame_counts.push_back(frame.frame_count);
    return {AudioSubmitStatus::kAccepted, 0, 0, {}};
  }

  BackendCommandResult UpdateContext(RecognitionContextUpdate update) override {
    ++context_update_count;
    last_context_update = std::move(update);
    return context_update_result;
  }

  BackendCommandResult SourceBoundaryBarrier(SourceBoundary boundary) override {
    source_boundaries.push_back(boundary);
    return {BackendCommandStatus::kAccepted, {}};
  }

  EndOfAudioResult EndOfAudio() override {
    ++end_of_audio_count;
    return {EndOfAudioStatus::kAccepted, {}};
  }

  void Abort() override {
    ++abort_count;
    if (lifetime_state_) {
      ++lifetime_state_->abort_count;
    }
    if (on_abort) {
      on_abort.Run();
    }
  }

  bool EmitReady(BackendCapabilities capabilities) {
    return EmitReadyForToken(token_, std::move(capabilities));
  }

  bool EmitReadyForToken(BackendStreamToken token,
                         BackendCapabilities capabilities) {
    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    if (!client) {
      return false;
    }
    client->OnBackendReady(token, std::move(capabilities));
    return true;
  }

  bool EmitWritable(uint64_t writable_frames) {
    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    if (!client) {
      return false;
    }
    client->OnBackendWritable(token_, writable_frames);
    return true;
  }

  bool EmitResults(std::vector<BackendRecognitionResult> results) {
    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    if (!client) {
      return false;
    }
    client->OnBackendResults(token_, std::move(results));
    return true;
  }

  bool EmitLanguage(BackendLanguageUpdate language) {
    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    if (!client) {
      return false;
    }
    client->OnBackendLanguage(token_, std::move(language));
    return true;
  }

  bool EmitNoMatch(BackendNoMatchEvent no_match) {
    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    if (!client) {
      return false;
    }
    client->OnBackendNoMatch(token_, std::move(no_match));
    return true;
  }

  bool EmitContextResult(ContextUpdateResult result) {
    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    if (!client) {
      return false;
    }
    client->OnBackendContextUpdated(token_, std::move(result));
    return true;
  }

  bool EmitStopped(BackendStopEvent stop) {
    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    if (!client) {
      return false;
    }
    client->OnBackendStopped(token_, std::move(stop));
    return true;
  }

  bool EmitError(BackendError error) {
    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    if (!client) {
      return false;
    }
    client->OnBackendError(token_, std::move(error));
    return true;
  }

  bool EmitDisconnected() {
    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    if (!client) {
      return false;
    }
    client->OnBackendDisconnected(token_);
    return true;
  }

  std::weak_ptr<RecognitionBackendClient> client_for_testing() const {
    return client_;
  }

  BackendStartResult start_result = {BackendStartStatus::kPending, {}};
  RecognitionBackendOptions started_options;
  int start_count = 0;
  int submit_count = 0;
  int context_update_count = 0;
  int end_of_audio_count = 0;
  int abort_count = 0;
  base::RepeatingClosure on_abort;
  BackendCommandResult context_update_result = {
      BackendCommandStatus::kAccepted, {}};
  std::optional<RecognitionContextUpdate> last_context_update;
  std::vector<SourceBoundary> source_boundaries;
  std::vector<SessionFrameIndex> submitted_session_frames;
  std::vector<uint64_t> submitted_frame_counts;

 private:
  const std::shared_ptr<FakeBackendLifetimeState> lifetime_state_;
  BackendStreamToken token_;
  std::weak_ptr<RecognitionBackendClient> client_;
};

class RecordingSink final : public TextSurfaceSink {
 public:
  explicit RecordingSink(
      scoped_refptr<base::SequencedTaskRunner> expected_task_runner,
      bool block_first_callback = false)
      : expected_task_runner_(std::move(expected_task_runner)),
        block_on_callback_(block_first_callback ? std::optional<size_t>(1)
                                                : std::nullopt),
        changed_(base::WaitableEvent::ResetPolicy::AUTOMATIC,
                 base::WaitableEvent::InitialState::NOT_SIGNALED),
        entered_block_(base::WaitableEvent::ResetPolicy::MANUAL,
                       base::WaitableEvent::InitialState::NOT_SIGNALED),
        release_block_(base::WaitableEvent::ResetPolicy::MANUAL,
                       base::WaitableEvent::InitialState::NOT_SIGNALED) {}

  SinkDeliveryResult OnCanonicalEvent(
      std::shared_ptr<const CanonicalEvent> event) override {
    bool should_block = false;
    SinkDeliveryResult result = SinkDeliveryResult::kDelivered;
    {
      base::AutoLock lock(lock_);
      callbacks_on_expected_runner_ &=
          expected_task_runner_->RunsTasksInCurrentSequence();
      events_.push_back(std::move(event));
      const size_t callback_index = events_.size();
      should_block = block_on_callback_ == callback_index;
      if (fail_on_callback_ == callback_index) {
        result = failure_result_;
      }
    }
    changed_.Signal();
    if (should_block) {
      entered_block_.Signal();
      release_block_.Wait();
      returned_block_.Signal();
    }
    return result;
  }

  size_t event_count() const {
    base::AutoLock lock(lock_);
    return events_.size();
  }

  std::vector<std::shared_ptr<const CanonicalEvent>> events() const {
    base::AutoLock lock(lock_);
    return events_;
  }

  bool callbacks_on_expected_runner() const {
    base::AutoLock lock(lock_);
    return callbacks_on_expected_runner_;
  }

  bool WaitForEventCount(size_t expected) {
    const base::TimeTicks deadline = base::TimeTicks::Now() + base::Seconds(5);
    while (event_count() < expected) {
      const base::TimeDelta remaining = deadline - base::TimeTicks::Now();
      if (!remaining.is_positive() || !changed_.TimedWait(remaining)) {
        return event_count() >= expected;
      }
    }
    return true;
  }

  bool WaitUntilBlocked() { return entered_block_.TimedWait(base::Seconds(5)); }

  bool WaitUntilBlockReturned() {
    return returned_block_.TimedWait(base::Seconds(5));
  }

  void BlockOnCallback(size_t callback_index) {
    base::AutoLock lock(lock_);
    block_on_callback_ = callback_index;
  }

  void FailOnCallback(size_t callback_index, SinkDeliveryResult result) {
    base::AutoLock lock(lock_);
    fail_on_callback_ = callback_index;
    failure_result_ = result;
  }

  void Release() { release_block_.Signal(); }

 private:
  const scoped_refptr<base::SequencedTaskRunner> expected_task_runner_;

  mutable base::Lock lock_;
  std::vector<std::shared_ptr<const CanonicalEvent>> events_ GUARDED_BY(lock_);
  std::optional<size_t> block_on_callback_ GUARDED_BY(lock_);
  std::optional<size_t> fail_on_callback_ GUARDED_BY(lock_);
  SinkDeliveryResult failure_result_ GUARDED_BY(lock_) =
      SinkDeliveryResult::kFailed;
  bool callbacks_on_expected_runner_ GUARDED_BY(lock_) = true;
  base::WaitableEvent changed_;
  base::WaitableEvent entered_block_;
  base::WaitableEvent release_block_;
  base::WaitableEvent returned_block_{base::WaitableEvent::ResetPolicy::MANUAL,
                                      base::WaitableEvent::InitialState::NOT_SIGNALED};
};

class ScopedSinkRelease {
 public:
  explicit ScopedSinkRelease(RecordingSink* sink) : sink_(sink) {}
  ScopedSinkRelease(const ScopedSinkRelease&) = delete;
  ScopedSinkRelease& operator=(const ScopedSinkRelease&) = delete;
  ~ScopedSinkRelease() { sink_->Release(); }

 private:
  RecordingSink* const sink_;
};

void RunOwnerUntilIdle() {
  base::RunLoop().RunUntilIdle();
}

void RunOwnerFor(base::TimeDelta duration) {
  base::RunLoop run_loop;
  base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
      FROM_HERE, run_loop.QuitClosure(), duration);
  run_loop.Run();
  RunOwnerUntilIdle();
}

const SourceEvent* AsSource(
    const std::shared_ptr<const CanonicalEvent>& event) {
  return std::get_if<SourceEvent>(&event->payload);
}

const LifecycleEvent* AsLifecycle(
    const std::shared_ptr<const CanonicalEvent>& event) {
  return std::get_if<LifecycleEvent>(&event->payload);
}

const RecognitionUpdate* AsRecognition(
    const std::shared_ptr<const CanonicalEvent>& event) {
  return std::get_if<RecognitionUpdate>(&event->payload);
}

const CaptionRevision* AsCaption(
    const std::shared_ptr<const CanonicalEvent>& event) {
  return std::get_if<CaptionRevision>(&event->payload);
}

const TranslatedCaptionRevision* AsTranslatedCaption(
    const std::shared_ptr<const CanonicalEvent>& event) {
  return std::get_if<TranslatedCaptionRevision>(&event->payload);
}

const LanguageUpdate* AsLanguage(
    const std::shared_ptr<const CanonicalEvent>& event) {
  return std::get_if<LanguageUpdate>(&event->payload);
}

const NoMatch* AsNoMatch(
    const std::shared_ptr<const CanonicalEvent>& event) {
  return std::get_if<NoMatch>(&event->payload);
}

const SegmentBoundary* AsSegmentBoundary(
    const std::shared_ptr<const CanonicalEvent>& event) {
  return std::get_if<SegmentBoundary>(&event->payload);
}

const StreamingError* AsError(
    const std::shared_ptr<const CanonicalEvent>& event) {
  return std::get_if<StreamingError>(&event->payload);
}

const CompletionEvent* AsCompletion(
    const std::shared_ptr<const CanonicalEvent>& event) {
  return std::get_if<CompletionEvent>(&event->payload);
}

bool BackendCallbacksArePostedAndStaleTokensAreIgnored() {
  base::Thread sink_thread("posted-callback-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator.configuration_validation().ok());
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1, true, 2), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kStarting);
  TEST_CHECK(backend_ptr->EmitReadyForToken({99, 1}, DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kStarting);
  TEST_CHECK(sink->event_count() == 0);

  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kStarting);
  TEST_CHECK(sink->event_count() == 0);
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(coordinator.backend_ready());
  TEST_CHECK(coordinator.pcm_ingress_for_testing() != nullptr);
  TEST_CHECK(sink->WaitForEventCount(1));
  const auto events = sink->events();
  TEST_CHECK(events.size() == 1);
  TEST_CHECK(AsLifecycle(events[0]) != nullptr);
  TEST_CHECK(AsLifecycle(events[0])->kind == LifecycleEventKind::kStarted);
  TEST_CHECK(events[0]->envelope.session_sequence == 1);
  TEST_CHECK(events[0]->envelope.surface_id == 0);
  TEST_CHECK(events[0]->envelope.surface_sequence == 0);
  TEST_CHECK(sink->callbacks_on_expected_runner());
  TEST_CHECK(backend_ptr->started_options.interim_results);
  TEST_CHECK(backend_ptr->started_options.max_alternatives == 2);
  return true;
}

bool FanoutPreservesCanonicalAndPerSurfaceOrder() {
  base::Thread first_sink_thread("fanout-first-sink");
  base::Thread second_sink_thread("fanout-second-sink");
  TEST_CHECK(first_sink_thread.Start());
  TEST_CHECK(second_sink_thread.Start());
  auto first_sink =
      std::make_shared<RecordingSink>(first_sink_thread.task_runner());
  auto second_sink =
      std::make_shared<RecordingSink>(second_sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(11, true, 2), first_sink,
                                   first_sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(22, false, 1), second_sink,
                                   second_sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->started_options.interim_results);
  TEST_CHECK(backend_ptr->started_options.max_alternatives == 2);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(first_sink->WaitForEventCount(1));
  TEST_CHECK(second_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 5));

  TEST_CHECK(backend_ptr->EmitResults(
      {MakeResult("same text", false, 0, 4, "alternate interim")}));
  TEST_CHECK(backend_ptr->EmitResults(
      {MakeResult("same text", true, 0, 4, "alternate final")}));
  TEST_CHECK(backend_ptr->EmitLanguage(MakeLanguage("en-US", 4)));
  TEST_CHECK(backend_ptr->EmitNoMatch(MakeNoMatch(4, 5)));
  RunOwnerUntilIdle();
  TEST_CHECK(first_sink->WaitForEventCount(6));
  TEST_CHECK(second_sink->WaitForEventCount(5));

  const auto first = first_sink->events();
  const auto second = second_sink->events();
  TEST_CHECK(first.size() == 6);
  TEST_CHECK(second.size() == 5);
  TEST_CHECK(AsSource(first[1]) != nullptr);
  TEST_CHECK(AsSource(first[1])->kind == SourceEventKind::kAttached);
  TEST_CHECK(first[1] == second[1]);
  TEST_CHECK(AsRecognition(first[2]) != nullptr);
  TEST_CHECK(AsRecognition(first[3]) != nullptr);
  TEST_CHECK(AsRecognition(second[2]) != nullptr);
  TEST_CHECK(AsRecognition(first[2])->segment_id == 1);
  TEST_CHECK(AsRecognition(first[2])->revision == 1);
  TEST_CHECK(!AsRecognition(first[2])->is_final);
  TEST_CHECK(AsRecognition(first[3])->segment_id == 1);
  TEST_CHECK(AsRecognition(first[3])->revision == 2);
  TEST_CHECK(AsRecognition(first[3])->is_final);
  TEST_CHECK(AsRecognition(second[2])->segment_id == 1);
  TEST_CHECK(AsRecognition(second[2])->revision == 2);
  TEST_CHECK(AsRecognition(first[2])->hypotheses.size() == 2);
  TEST_CHECK(AsRecognition(first[3])->hypotheses.size() == 2);
  TEST_CHECK(AsRecognition(second[2])->hypotheses.size() == 1);
  TEST_CHECK(AsLanguage(first[4]) != nullptr);
  TEST_CHECK(AsLanguage(second[3]) != nullptr);
  TEST_CHECK(AsLanguage(first[4])->language == "en-US");
  TEST_CHECK(!AsLanguage(first[4])->applies_from_segment.has_value());
  TEST_CHECK(AsNoMatch(first[5]) != nullptr);
  TEST_CHECK(AsNoMatch(second[4]) != nullptr);

  const uint64_t expected_first_session_sequences[] = {1, 2, 3, 4, 6, 8};
  const uint64_t expected_second_session_sequences[] = {1, 2, 5, 7, 9};
  TEST_CHECK(first[0] == second[0]);
  TEST_CHECK(first[0]->envelope.surface_id == 0);
  TEST_CHECK(first[0]->envelope.surface_sequence == 0);
  for (size_t index = 0; index < first.size(); ++index) {
    TEST_CHECK(first[index]->envelope.session_sequence ==
               expected_first_session_sequences[index]);
    TEST_CHECK(first[index]->envelope.surface_sequence ==
               (index <= 1 ? 0 : index - 1));
  }
  for (size_t index = 0; index < second.size(); ++index) {
    TEST_CHECK(second[index]->envelope.session_sequence ==
               expected_second_session_sequences[index]);
    TEST_CHECK(second[index]->envelope.surface_sequence ==
               (index <= 1 ? 0 : index - 1));
  }
  TEST_CHECK(first[3]->envelope.trace_graph_id ==
             second[2]->envelope.trace_graph_id);
  TEST_CHECK(first[4]->envelope.trace_graph_id ==
             second[3]->envelope.trace_graph_id);
  TEST_CHECK(first[5]->envelope.trace_graph_id ==
             second[4]->envelope.trace_graph_id);
  TEST_CHECK(first_sink->callbacks_on_expected_runner());
  TEST_CHECK(second_sink->callbacks_on_expected_runner());
  return true;
}

bool ValidMultiResultCallbackUsesBackendOrder() {
  base::Thread sink_thread("multi-result-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 6));

  std::vector<BackendRecognitionResult> callback;
  callback.push_back(MakeResult("first final", true, 0, 2));
  callback.push_back(MakeResult("second final", true, 2, 4));
  callback.push_back(MakeResult("tail interim", false, 4, 6));
  TEST_CHECK(backend_ptr->EmitResults(std::move(callback)));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(5));
  auto events = sink->events();
  TEST_CHECK(AsSource(events[1]) != nullptr);
  TEST_CHECK(AsRecognition(events[2]) != nullptr);
  TEST_CHECK(AsRecognition(events[3]) != nullptr);
  TEST_CHECK(AsRecognition(events[4]) != nullptr);
  TEST_CHECK(AsRecognition(events[2])->segment_id == 1);
  TEST_CHECK(AsRecognition(events[2])->revision == 1);
  TEST_CHECK(AsRecognition(events[2])->is_final);
  TEST_CHECK(AsRecognition(events[3])->segment_id == 2);
  TEST_CHECK(AsRecognition(events[3])->revision == 1);
  TEST_CHECK(AsRecognition(events[3])->is_final);
  TEST_CHECK(AsRecognition(events[4])->segment_id == 3);
  TEST_CHECK(AsRecognition(events[4])->revision == 1);
  TEST_CHECK(!AsRecognition(events[4])->is_final);
  TEST_CHECK(events[2]->envelope.trace_graph_id ==
             events[3]->envelope.trace_graph_id);
  TEST_CHECK(events[3]->envelope.trace_graph_id ==
             events[4]->envelope.trace_graph_id);

  TEST_CHECK(
      backend_ptr->EmitResults({MakeResult("tail final", true, 4, 6)}));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(6));
  events = sink->events();
  TEST_CHECK(AsRecognition(events[5]) != nullptr);
  TEST_CHECK(AsRecognition(events[5])->segment_id == 3);
  TEST_CHECK(AsRecognition(events[5])->revision == 2);
  TEST_CHECK(AsRecognition(events[5])->is_final);
  return true;
}

bool MalformedResultCallbackRejectsEveryMemberAtomically() {
  base::Thread sink_thread("malformed-result-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));

  BackendRecognitionResult invalid;
  invalid.hypotheses.push_back({"valid top", 0.9f});
  invalid.hypotheses.push_back({"", 0.2f});
  invalid.is_final = true;
  std::vector<BackendRecognitionResult> callback;
  callback.push_back(MakeResult("valid prefix", true, 0, 2));
  callback.push_back(std::move(invalid));
  TEST_CHECK(backend_ptr->EmitResults(std::move(callback)));
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendResultProtocolError);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(sink->WaitForEventCount(4));
  TEST_CHECK(AsSource(sink->events()[1]) != nullptr);
  TEST_CHECK(AsError(sink->events()[2]) != nullptr);
  TEST_CHECK(AsCompletion(sink->events()[3]) != nullptr);
  TEST_CHECK(coordinator.pcm_ingress_for_testing() != nullptr);
  TEST_CHECK(!coordinator.pcm_ingress_for_testing()->accepting_audio());
  return true;
}

bool SealedResultTimingCannotOverlapAcrossCallbacks() {
  base::Thread sink_thread("overlap-result-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 25));
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("sealed", true, 10, 20)}));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(3));

  TEST_CHECK(
      backend_ptr->EmitResults({MakeResult("overlap", true, 15, 25)}));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendResultProtocolError);
  TEST_CHECK(sink->WaitForEventCount(5));
  TEST_CHECK(AsError(sink->events()[3]) != nullptr);
  TEST_CHECK(AsCompletion(sink->events()[4]) != nullptr);
  TEST_CHECK(backend_ptr->abort_count == 1);
  return true;
}

bool SlowSurfaceOverflowsLocallyWithoutBlockingAnotherSurface() {
  base::Thread slow_sink_thread("slow-surface-sink");
  base::Thread fast_sink_thread("fast-surface-sink");
  TEST_CHECK(slow_sink_thread.Start());
  TEST_CHECK(fast_sink_thread.Start());
  auto slow_sink = std::make_shared<RecordingSink>(
      slow_sink_thread.task_runner(), true);
  auto fast_sink =
      std::make_shared<RecordingSink>(fast_sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  RawTextSurfaceOptions slow_options = SurfaceOptions(1);
  slow_options.output_queue = {3, 64 * 1024};
  TEST_CHECK(coordinator
                 .AttachRawSurface(slow_options, slow_sink,
                                   slow_sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(2), fast_sink,
                                   fast_sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(slow_sink->WaitUntilBlocked());
  ScopedSinkRelease release_on_return(slow_sink.get());
  TEST_CHECK(fast_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("first", false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(fast_sink->WaitForEventCount(3));
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("second", false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(fast_sink->WaitForEventCount(4));
  TEST_CHECK(coordinator.surface_failure(1).has_value());
  TEST_CHECK(*coordinator.surface_failure(1) == ErrorCode::kOutputOverflow);
  TEST_CHECK(!coordinator.surface_failure(2).has_value());
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(!coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.surface_queue_stats(1).has_value());
  TEST_CHECK(coordinator.surface_queue_stats(1)->overflowed);
  TEST_CHECK(coordinator.surface_queue_stats(1)->high_water_events == 3);
  TEST_CHECK(coordinator.surface_completion(1).has_value());
  const CompletionEvent* overflow_completion =
      AsCompletion(coordinator.surface_completion(1)->event);
  TEST_CHECK(overflow_completion != nullptr);
  TEST_CHECK(overflow_completion->normal_output_abandoned);
  TEST_CHECK(!overflow_completion->terminal_output_abandoned);
  TEST_CHECK(overflow_completion->abandonment_reason ==
             ErrorCode::kOutputOverflow);

  slow_sink->Release();
  TEST_CHECK(slow_sink->WaitForEventCount(3));
  TEST_CHECK(fast_sink->callbacks_on_expected_runner());
  TEST_CHECK(slow_sink->callbacks_on_expected_runner());
  return true;
}

bool SharedLifecycleFanoutContinuesPastOverflowedFirstSurface() {
  base::Thread slow_thread("lifecycle-overflow-slow-sink");
  base::Thread fast_thread("lifecycle-overflow-fast-sink");
  TEST_CHECK(slow_thread.Start());
  TEST_CHECK(fast_thread.Start());
  auto slow_sink =
      std::make_shared<RecordingSink>(slow_thread.task_runner(), true);
  ScopedSinkRelease release_on_return(slow_sink.get());
  auto fast_sink = std::make_shared<RecordingSink>(fast_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  RawTextSurfaceOptions slow_options = SurfaceOptions(1);
  slow_options.output_queue.max_events = 1;
  TEST_CHECK(coordinator
                 .AttachRawSurface(slow_options, slow_sink,
                                   slow_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(2), fast_sink,
                                   fast_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(slow_sink->WaitUntilBlocked());
  TEST_CHECK(fast_sink->WaitForEventCount(1));

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  TEST_CHECK(fast_sink->WaitForEventCount(3));
  const auto fast_events = fast_sink->events();
  TEST_CHECK(AsLifecycle(fast_events[1]) != nullptr);
  TEST_CHECK(AsLifecycle(fast_events[1])->kind ==
             LifecycleEventKind::kStopRequested);
  TEST_CHECK(AsLifecycle(fast_events[2]) != nullptr);
  TEST_CHECK(AsLifecycle(fast_events[2])->kind ==
             LifecycleEventKind::kDraining);
  TEST_CHECK(coordinator.surface_failure(1) == ErrorCode::kOutputOverflow);
  TEST_CHECK(!coordinator.surface_failure(2).has_value());
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(backend_ptr->end_of_audio_count == 1);

  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  slow_sink->Release();
  TEST_CHECK(slow_sink->WaitUntilBlockReturned());
  return true;
}

bool OneFailedSinkDoesNotTerminateSharedRecognition() {
  base::Thread failing_thread("write-failure-first-sink");
  base::Thread healthy_thread("write-failure-healthy-sink");
  TEST_CHECK(failing_thread.Start());
  TEST_CHECK(healthy_thread.Start());
  auto failing_sink =
      std::make_shared<RecordingSink>(failing_thread.task_runner());
  failing_sink->FailOnCallback(3, SinkDeliveryResult::kFailed);
  auto healthy_sink =
      std::make_shared<RecordingSink>(healthy_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), failing_sink,
                                   failing_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(2), healthy_sink,
                                   healthy_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(failing_sink->WaitForEventCount(1));
  TEST_CHECK(healthy_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("interim", false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(failing_sink->WaitForEventCount(3));
  TEST_CHECK(healthy_sink->WaitForEventCount(3));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.surface_failure(1) == ErrorCode::kOutputWriteFailed);
  TEST_CHECK(!coordinator.surface_failure(2).has_value());
  TEST_CHECK(coordinator.surface_completion(1).has_value());
  const CompletionEvent* failed_output_completion =
      AsCompletion(coordinator.surface_completion(1)->event);
  TEST_CHECK(failed_output_completion != nullptr);
  TEST_CHECK(failed_output_completion->normal_output_abandoned);
  TEST_CHECK(failed_output_completion->terminal_output_abandoned);
  TEST_CHECK(failed_output_completion->abandonment_reason ==
             ErrorCode::kOutputWriteFailed);
  TEST_CHECK(coordinator.surface_completion(1)->delivery_status ==
             TerminalDeliveryStatus::kDeliveryImpossible);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(backend_ptr->abort_count == 0);

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("final", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(healthy_sink->WaitForEventCount(4));
  TEST_CHECK(failing_sink->event_count() == 3);
  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  return true;
}

bool OutputDeadlineIsTypedAndSurfaceLocal() {
  base::Thread deadline_thread("deadline-first-sink");
  base::Thread healthy_thread("deadline-healthy-sink");
  TEST_CHECK(deadline_thread.Start());
  TEST_CHECK(healthy_thread.Start());
  auto deadline_sink =
      std::make_shared<RecordingSink>(deadline_thread.task_runner());
  deadline_sink->FailOnCallback(3, SinkDeliveryResult::kDeadline);
  auto healthy_sink =
      std::make_shared<RecordingSink>(healthy_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), deadline_sink,
                                   deadline_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(2), healthy_sink,
                                   healthy_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(deadline_sink->WaitForEventCount(1));
  TEST_CHECK(healthy_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("interim", false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(deadline_sink->WaitForEventCount(3));
  TEST_CHECK(healthy_sink->WaitForEventCount(3));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.surface_failure(1) == ErrorCode::kOutputDeadline);
  TEST_CHECK(!coordinator.surface_failure(2).has_value());
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(backend_ptr->end_of_audio_count == 0);

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("final", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(healthy_sink->WaitForEventCount(4));
  TEST_CHECK(deadline_sink->event_count() == 3);
  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  return true;
}

bool CaptionLimitCompletesOnlyCaptionSurface() {
  base::Thread raw_thread("caption-limit-raw-sink");
  base::Thread caption_thread("caption-limit-caption-sink");
  TEST_CHECK(raw_thread.Start());
  TEST_CHECK(caption_thread.Start());

  auto raw_sink =
      std::make_shared<RecordingSink>(raw_thread.task_runner());
  auto caption_sink =
      std::make_shared<RecordingSink>(caption_thread.task_runner());
  CaptionTextSurfaceOptions caption_options;
  caption_options.surface_id = 22;
  caption_options.stabilizer = {0, 5, 5};
  caption_options.output_queue = {32, 64 * 1024};

  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(11), raw_sink,
                                   raw_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachCaptionSurface(caption_options, caption_sink,
                                       caption_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(1));
  TEST_CHECK(caption_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(2));
  TEST_CHECK(caption_sink->WaitForEventCount(2));

  TEST_CHECK(
      backend_ptr->EmitResults({MakeResult("too-long", false, 0, 2)}));
  TEST_CHECK(
      backend_ptr->EmitResults({MakeResult("raw-still-live", false, 0, 2)}));
  for (int attempt = 0;
       attempt < 100 && !coordinator.surface_failure(22).has_value();
       ++attempt) {
    RunOwnerFor(base::Milliseconds(1));
  }
  TEST_CHECK(coordinator.surface_failure(22) ==
             ErrorCode::kCaptionSegmentLimit);
  TEST_CHECK(!coordinator.surface_failure(11).has_value());
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(raw_sink->WaitForEventCount(4));
  TEST_CHECK(caption_sink->WaitForEventCount(4));

  const auto caption_events = caption_sink->events();
  TEST_CHECK(caption_events.size() == 4);
  TEST_CHECK(AsError(caption_events[2]) != nullptr);
  TEST_CHECK(AsError(caption_events[2])->scope == ErrorScope::kCaption);
  TEST_CHECK(AsError(caption_events[2])->code ==
             ErrorCode::kCaptionSegmentLimit);
  TEST_CHECK(AsError(caption_events[2])->source_ranges.size() == 1);
  TEST_CHECK(AsError(caption_events[2])->source_ranges[0].end_session_frame ==
             2);
  TEST_CHECK(caption_events[2]->envelope.source_ranges.size() == 1);
  TEST_CHECK(caption_events[2]->envelope.source_ranges[0].source_epoch ==
             AsError(caption_events[2])->source_ranges[0].source_epoch);
  TEST_CHECK(caption_events[2]->envelope.source_ranges[0].first_session_frame ==
             AsError(caption_events[2])->source_ranges[0].first_session_frame);
  TEST_CHECK(caption_events[2]->envelope.source_ranges[0].end_session_frame ==
             AsError(caption_events[2])->source_ranges[0].end_session_frame);
  TEST_CHECK(AsCompletion(caption_events[3]) != nullptr);
  TEST_CHECK(AsCompletion(caption_events[3])->scope == EventScope::kSurface);
  TEST_CHECK(AsCompletion(caption_events[3])->initiating_actor ==
             CompletionActor::kStabilizer);
  TEST_CHECK(AsCompletion(caption_events[3])->terminal_error_event_id ==
             caption_events[2]->envelope.event_id);

  for (int attempt = 0; attempt < 100; ++attempt) {
    const auto error = coordinator.surface_terminal_error(22);
    const auto completion = coordinator.surface_completion(22);
    if (error.has_value() && completion.has_value() &&
        error->delivery_status == TerminalDeliveryStatus::kDelivered &&
        completion->delivery_status == TerminalDeliveryStatus::kDelivered) {
      break;
    }
    RunOwnerFor(base::Milliseconds(1));
  }
  TEST_CHECK(coordinator.surface_terminal_error(22)->delivery_status ==
             TerminalDeliveryStatus::kDelivered);
  TEST_CHECK(coordinator.surface_completion(22)->delivery_status ==
             TerminalDeliveryStatus::kDelivered);

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("final", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(5));
  TEST_CHECK(AsRecognition(raw_sink->events()[4]) != nullptr);
  TEST_CHECK(AsRecognition(raw_sink->events()[4])->is_final);
  TEST_CHECK(caption_sink->event_count() == 4);

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  return true;
}

bool CaptionRevisionUsesCoordinatorCanonicalIdentity() {
  base::Thread caption_thread("caption-canonical-sink");
  TEST_CHECK(caption_thread.Start());
  auto caption_sink =
      std::make_shared<RecordingSink>(caption_thread.task_runner());
  CaptionTextSurfaceOptions caption_options;
  caption_options.surface_id = 22;
  caption_options.stabilizer = {0, 1024, 256};
  caption_options.output_queue = {32, 64 * 1024};

  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachCaptionSurface(caption_options, caption_sink,
                                       caption_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(caption_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(caption_sink->WaitForEventCount(2));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("hello", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(caption_sink->WaitForEventCount(3));
  const auto events = caption_sink->events();
  TEST_CHECK(events.size() == 3);
  TEST_CHECK(AsCaption(events[2]) != nullptr);
  TEST_CHECK(AsRecognition(events[2]) == nullptr);
  TEST_CHECK(events[2]->envelope.kind == CanonicalEventKind::kCaptionRevision);
  TEST_CHECK(events[2]->envelope.surface_id == 22);
  TEST_CHECK(events[2]->envelope.source_ranges.size() == 1);
  const CaptionRevision& caption = *AsCaption(events[2]);
  TEST_CHECK(caption.text == "hello");
  TEST_CHECK(caption.is_final);
  TEST_CHECK(caption.revision == 1);
  TEST_CHECK(caption.source_recognition_event_id != 0);
  TEST_CHECK(caption.source_recognition_event_id < events[2]->envelope.event_id);
  TEST_CHECK(caption.source_recognition_session_sequence <
             events[2]->envelope.session_sequence);
  TEST_CHECK(caption.source_recognition_surface_sequence == 0);
  TEST_CHECK(events[2]->envelope.surface_sequence == 1);
  TEST_CHECK(events[2]->causal_parent != nullptr);
  TEST_CHECK(events[2]->causal_parent->envelope.event_id ==
             caption.source_recognition_event_id);
  TEST_CHECK(events[2]->causal_parent->envelope.session_sequence ==
             caption.source_recognition_session_sequence);
  TEST_CHECK(events[2]->causal_parent->envelope.surface_id == 0);
  TEST_CHECK(events[2]->causal_parent->envelope.surface_sequence == 0);
  TEST_CHECK(events[2]->causal_parent->envelope.kind ==
             CanonicalEventKind::kRecognitionUpdate);
  TEST_CHECK(AsRecognition(events[2]->causal_parent) != nullptr);
  TEST_CHECK(events[2]->causal_parent->envelope.source_ranges.size() == 1);
  TEST_CHECK(events[2]->causal_parent->envelope.source_ranges[0]
                 .first_session_frame ==
             events[2]->envelope.source_ranges[0].first_session_frame);
  TEST_CHECK(events[2]->causal_parent->envelope.source_ranges[0]
                 .end_session_frame ==
             events[2]->envelope.source_ranges[0].end_session_frame);
  TEST_CHECK(events[2]->causal_parent->causal_parent == nullptr);
  TEST_CHECK(caption.backend_callback_trace_node_id != 0);

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  return true;
}

bool RawCaptionAndTranslatedSurfacesStreamIndependently() {
  base::Thread raw_thread("translated-fanout-raw-sink");
  base::Thread caption_thread("translated-fanout-caption-sink");
  base::Thread translated_thread("translated-fanout-translated-sink");
  TEST_CHECK(raw_thread.Start());
  TEST_CHECK(caption_thread.Start());
  TEST_CHECK(translated_thread.Start());
  auto raw_sink =
      std::make_shared<RecordingSink>(raw_thread.task_runner());
  auto caption_sink =
      std::make_shared<RecordingSink>(caption_thread.task_runner());
  auto translated_sink =
      std::make_shared<RecordingSink>(translated_thread.task_runner());

  ScriptedTranslatorPair translator_pair = CreateScriptedTranslator(
      AnyValidTranslationScript(1),
      base::SequencedTaskRunner::GetCurrentDefault());
  auto translator_controller = translator_pair.controller;
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(11), raw_sink,
                                   raw_thread.task_runner())
                 .ok());
  CaptionTextSurfaceOptions caption_options;
  caption_options.surface_id = 22;
  caption_options.stabilizer = {0, 1024, 256};
  caption_options.output_queue = {32, 64 * 1024};
  TEST_CHECK(coordinator
                 .AttachCaptionSurface(caption_options, caption_sink,
                                       caption_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachTranslatedCaptionSurface(
                     TranslatedSurfaceOptions(33),
                     std::move(translator_pair.translator), translated_sink,
                     translated_thread.task_runner())
                 .ok());

  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(1));
  TEST_CHECK(caption_sink->WaitForEventCount(1));
  TEST_CHECK(translated_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(2));
  TEST_CHECK(caption_sink->WaitForEventCount(2));
  TEST_CHECK(translated_sink->WaitForEventCount(2));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("hello", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(3));
  TEST_CHECK(caption_sink->WaitForEventCount(3));
  TEST_CHECK(translated_sink->event_count() == 2);
  const std::vector<TranslationRequest> requests =
      translator_controller->requests();
  TEST_CHECK(requests.size() == 1);
  TEST_CHECK(requests[0].source_text == "hello");
  TEST_CHECK(requests[0].key.source_language == "en-US");
  TEST_CHECK(requests[0].key.target_language == "es");

  TEST_CHECK(translator_controller->PostSuccess(requests[0].token, "hola"));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(3));
  const auto translated_events = translated_sink->events();
  const auto& translated_event = translated_events[2];
  const TranslatedCaptionRevision* translated =
      AsTranslatedCaption(translated_event);
  TEST_CHECK(translated != nullptr);
  TEST_CHECK(translated->text == "hola");
  TEST_CHECK(translated->is_final);
  TEST_CHECK(translated_event->envelope.surface_id == 33);
  TEST_CHECK(translated_event->envelope.surface_sequence == 1);
  TEST_CHECK(translated_event->causal_parent != nullptr);
  const auto& causal_caption = translated_event->causal_parent;
  TEST_CHECK(AsCaption(causal_caption) != nullptr);
  TEST_CHECK(causal_caption->envelope.surface_id == 0);
  TEST_CHECK(causal_caption->envelope.surface_sequence == 0);
  TEST_CHECK(translated->source_caption_event_id ==
             causal_caption->envelope.event_id);
  TEST_CHECK(causal_caption->causal_parent != nullptr);
  const auto& causal_recognition = causal_caption->causal_parent;
  TEST_CHECK(AsRecognition(causal_recognition) != nullptr);
  TEST_CHECK(causal_recognition->envelope.surface_id == 0);
  TEST_CHECK(causal_recognition->envelope.surface_sequence == 0);
  TEST_CHECK(AsCaption(causal_caption)->source_recognition_event_id ==
             causal_recognition->envelope.event_id);
  TEST_CHECK(translated_event->envelope.source_ranges.size() == 1);
  TEST_CHECK(causal_caption->envelope.source_ranges.size() == 1);
  TEST_CHECK(causal_recognition->envelope.source_ranges.size() == 1);
  TEST_CHECK(translated_event->envelope.source_ranges[0].source_epoch ==
             causal_caption->envelope.source_ranges[0].source_epoch);
  TEST_CHECK(translated_event->envelope.source_ranges[0].first_session_frame ==
             causal_caption->envelope.source_ranges[0].first_session_frame);
  TEST_CHECK(translated_event->envelope.source_ranges[0].end_session_frame ==
             causal_caption->envelope.source_ranges[0].end_session_frame);
  TEST_CHECK(causal_caption->envelope.source_ranges[0].source_epoch ==
             causal_recognition->envelope.source_ranges[0].source_epoch);
  TEST_CHECK(causal_caption->envelope.source_ranges[0].first_session_frame ==
             causal_recognition->envelope.source_ranges[0].first_session_frame);
  TEST_CHECK(causal_caption->envelope.source_ranges[0].end_session_frame ==
             causal_recognition->envelope.source_ranges[0].end_session_frame);
  TEST_CHECK(translator_controller->expectations_satisfied());

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  return true;
}

bool TranslationEnableControlIsSurfaceLocalAndLifecycleBounded() {
  base::Thread translated_thread("translation-enable-translated-sink");
  TEST_CHECK(translated_thread.Start());
  auto translated_sink =
      std::make_shared<RecordingSink>(translated_thread.task_runner());
  ScriptedTranslatorPair translator_pair = CreateScriptedTranslator(
      AnyValidTranslationScript(0),
      base::SequencedTaskRunner::GetCurrentDefault());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachTranslatedCaptionSurface(
                     TranslatedSurfaceOptions(2),
                     std::move(translator_pair.translator), translated_sink,
                     translated_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.SetTranslationEnabled(1, false).status ==
             BackendCommandStatus::kProtocolError);
  TEST_CHECK(coordinator.SetTranslationEnabled(2, false).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(coordinator.SetTranslationEnabled(2, false).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(coordinator.SetTranslationEnabled(2, true).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(1));
  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.SetTranslationEnabled(2, false).status ==
             BackendCommandStatus::kClosed);
  TEST_CHECK(backend_ptr->abort_count == 0);
  return true;
}

bool UpdateTranslationTargetCreatesOrderedGenerationBarrier() {
  base::Thread raw_thread("translation-target-raw-sink");
  base::Thread translated_thread("translation-target-translated-sink");
  TEST_CHECK(raw_thread.Start());
  TEST_CHECK(translated_thread.Start());
  auto raw_sink =
      std::make_shared<RecordingSink>(raw_thread.task_runner());
  auto translated_sink =
      std::make_shared<RecordingSink>(translated_thread.task_runner());

  ScriptedTranslatorPair translator_pair = CreateScriptedTranslator(
      AnyValidTranslationScript(2),
      base::SequencedTaskRunner::GetCurrentDefault());
  auto translator_controller = translator_pair.controller;
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), raw_sink,
                                   raw_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachTranslatedCaptionSurface(
                     TranslatedSurfaceOptions(2),
                     std::move(translator_pair.translator), translated_sink,
                     translated_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.UpdateTranslationTarget(2, "fr").status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(coordinator.UpdateTranslationTarget(2, "es").status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(coordinator.UpdateTranslationTarget(2, "not a language").status ==
             BackendCommandStatus::kProtocolError);
  TEST_CHECK(coordinator.UpdateTranslationTarget(1, "de").status ==
             BackendCommandStatus::kProtocolError);

  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(coordinator.UpdateTranslationTarget(2, "de").status ==
             BackendCommandStatus::kClosed);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(1));
  TEST_CHECK(translated_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(2));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("first", false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(translator_controller->requests().size() == 1);
  const TranslationRequest first_request =
      translator_controller->requests()[0];
  TEST_CHECK(first_request.key.translation_generation == 1);
  TEST_CHECK(first_request.key.target_language_generation == 1);
  TEST_CHECK(first_request.key.target_language == "es");
  TEST_CHECK(translator_controller->PostSuccess(first_request.token, "primero"));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(3));

  TEST_CHECK(coordinator.UpdateTranslationTarget(2, "de").status ==
             BackendCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(4));
  const auto after_barrier = translated_sink->events();
  const SegmentBoundary* boundary = AsSegmentBoundary(after_barrier[3]);
  TEST_CHECK(boundary != nullptr);
  TEST_CHECK(boundary->reason ==
             SegmentBoundaryReason::kLanguageGenerationChange);
  TEST_CHECK(boundary->last_revision == 1);
  TEST_CHECK(after_barrier[3]->causal_parent != nullptr);
  TEST_CHECK(after_barrier[3]->envelope.trace_graph_id ==
             after_barrier[3]->causal_parent->envelope.trace_graph_id);

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("second", true, 0, 4)}));
  RunOwnerUntilIdle();
  TEST_CHECK(translator_controller->requests().size() == 2);
  const TranslationRequest second_request =
      translator_controller->requests()[1];
  TEST_CHECK(second_request.key.translation_generation == 2);
  TEST_CHECK(second_request.key.source_language_generation == 1);
  TEST_CHECK(second_request.key.target_language_generation == 2);
  TEST_CHECK(second_request.key.target_language == "de");
  TEST_CHECK(second_request.key.translated_segment_id !=
             first_request.key.translated_segment_id);
  TEST_CHECK(translator_controller->PostSuccess(second_request.token, "zweite"));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(5));
  const TranslatedCaptionRevision* translated =
      AsTranslatedCaption(translated_sink->events()[4]);
  TEST_CHECK(translated != nullptr);
  TEST_CHECK(translated->target_language == "de");
  TEST_CHECK(translated->translated_revision == 1);
  TEST_CHECK(translator_controller->expectations_satisfied());

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator.UpdateTranslationTarget(2, "it").status ==
             BackendCommandStatus::kClosed);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  return true;
}

bool TranslationFailureCompletesOnlyTranslatedSurface() {
  base::Thread raw_thread("translation-failure-raw-sink");
  base::Thread translated_thread("translation-failure-translated-sink");
  TEST_CHECK(raw_thread.Start());
  TEST_CHECK(translated_thread.Start());
  auto raw_sink =
      std::make_shared<RecordingSink>(raw_thread.task_runner());
  auto translated_sink =
      std::make_shared<RecordingSink>(translated_thread.task_runner());

  ScriptedTranslatorPair translator_pair = CreateScriptedTranslator(
      AnyValidTranslationScript(1),
      base::SequencedTaskRunner::GetCurrentDefault());
  auto translator_controller = translator_pair.controller;
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), raw_sink,
                                   raw_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachTranslatedCaptionSurface(
                     TranslatedSurfaceOptions(
                         2, TranslationFailurePolicy::kCompleteSurface),
                     std::move(translator_pair.translator), translated_sink,
                     translated_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(1));
  TEST_CHECK(translated_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(2));
  TEST_CHECK(translated_sink->WaitForEventCount(2));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("first", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(3));
  TEST_CHECK(translator_controller->requests().size() == 1);
  TEST_CHECK(translator_controller->PostFailure(
      translator_controller->requests()[0].token,
      {TranslatorFailureCode::kNetwork, false,
       "translation backend unavailable"}));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(4));

  TEST_CHECK(coordinator.surface_failure(2) == ErrorCode::kTranslatorFailed);
  TEST_CHECK(!coordinator.surface_failure(1).has_value());
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(backend_ptr->abort_count == 0);
  const auto translated_events = translated_sink->events();
  TEST_CHECK(AsError(translated_events[2]) != nullptr);
  TEST_CHECK(AsError(translated_events[2])->scope == ErrorScope::kTranslation);
  TEST_CHECK(AsError(translated_events[2])->terminates_surface);
  TEST_CHECK(!AsError(translated_events[2])->terminates_session);
  TEST_CHECK(AsError(translated_events[2])->translation_request.has_value());
  TEST_CHECK(translated_events[2]->causal_parent != nullptr);
  TEST_CHECK(translated_events[2]->envelope.trace_graph_id ==
             translated_events[2]->causal_parent->envelope.trace_graph_id);
  TEST_CHECK(SameSourceRanges(
      translated_events[2]->envelope.source_ranges,
      translated_events[2]->causal_parent->envelope.source_ranges));
  TEST_CHECK(AsCompletion(translated_events[3]) != nullptr);
  TEST_CHECK(AsCompletion(translated_events[3])->scope == EventScope::kSurface);
  TEST_CHECK(AsCompletion(translated_events[3])->initiating_actor ==
             CompletionActor::kTranslator);
  TEST_CHECK(AsCompletion(translated_events[3])->terminal_error_event_id ==
             translated_events[2]->envelope.event_id);

  PcmAudioFrame later_audio = MakeAudioFrame(2, 2);
  TEST_CHECK(coordinator.SubmitAudio(&later_audio).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(!later_audio.samples);
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->EmitResults(
      {MakeResult("raw survives", true, 2, 4)}));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(4));
  TEST_CHECK(AsRecognition(raw_sink->events()[3]) != nullptr);
  TEST_CHECK(AsRecognition(raw_sink->events()[3])->hypotheses[0].text ==
             "raw survives");
  TEST_CHECK(translated_sink->event_count() == 4);

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  return true;
}

bool SessionCompletionWaitsForAcceptedFinalTranslation() {
  base::Thread raw_thread("translation-drain-raw-sink");
  base::Thread translated_thread("translation-drain-translated-sink");
  TEST_CHECK(raw_thread.Start());
  TEST_CHECK(translated_thread.Start());
  auto raw_sink =
      std::make_shared<RecordingSink>(raw_thread.task_runner());
  auto translated_sink =
      std::make_shared<RecordingSink>(translated_thread.task_runner());

  ScriptedTranslatorPair translator_pair = CreateScriptedTranslator(
      AnyValidTranslationScript(1),
      base::SequencedTaskRunner::GetCurrentDefault());
  auto translator_controller = translator_pair.controller;
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), raw_sink,
                                   raw_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachTranslatedCaptionSurface(
                     TranslatedSurfaceOptions(2),
                     std::move(translator_pair.translator), translated_sink,
                     translated_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(1));
  TEST_CHECK(translated_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("final", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(3));
  TEST_CHECK(translator_controller->requests().size() == 1);
  const TranslationRequestToken request_token =
      translator_controller->requests()[0].token;

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleting);
  TEST_CHECK(coordinator.surface_completion(1).has_value());
  TEST_CHECK(!coordinator.surface_completion(2).has_value());
  TEST_CHECK(!coordinator.session_completion().has_value());

  TEST_CHECK(translator_controller->PostSuccess(request_token, "final traducido"));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.surface_completion(2).has_value());
  TEST_CHECK(coordinator.session_completion().has_value());
  const CompletionEvent* session_completion =
      AsCompletion(coordinator.session_completion()->event);
  TEST_CHECK(session_completion != nullptr);
  TEST_CHECK(!session_completion->final_translation_abandoned);
  TEST_CHECK(backend_ptr->abort_count == 0);
  for (int attempt = 0; attempt < 100; ++attempt) {
    const auto completion = coordinator.session_completion();
    if (completion.has_value() &&
        completion->delivery_status == TerminalDeliveryStatus::kDelivered) {
      break;
    }
    RunOwnerFor(base::Milliseconds(1));
  }
  TEST_CHECK(coordinator.session_completion()->delivery_status ==
             TerminalDeliveryStatus::kDelivered);
  TEST_CHECK(translated_sink->WaitForEventCount(8));

  const auto translated_events = translated_sink->events();
  size_t translated_index = translated_events.size();
  size_t surface_completion_index = translated_events.size();
  size_t session_completion_index = translated_events.size();
  for (size_t index = 0; index < translated_events.size(); ++index) {
    if (AsTranslatedCaption(translated_events[index])) {
      translated_index = index;
    }
    if (const CompletionEvent* completion =
            AsCompletion(translated_events[index])) {
      if (completion->scope == EventScope::kSurface) {
        surface_completion_index = index;
      } else {
        session_completion_index = index;
      }
    }
  }
  TEST_CHECK(translated_index < surface_completion_index);
  TEST_CHECK(surface_completion_index < session_completion_index);
  return true;
}

bool FinalTranslationDrainFailureUsesExactErrorOnce() {
  base::Thread raw_thread("translation-drain-failure-raw-sink");
  base::Thread translated_thread("translation-drain-failure-translated-sink");
  TEST_CHECK(raw_thread.Start());
  TEST_CHECK(translated_thread.Start());
  auto raw_sink =
      std::make_shared<RecordingSink>(raw_thread.task_runner());
  auto translated_sink =
      std::make_shared<RecordingSink>(translated_thread.task_runner());

  ScriptedTranslatorPair translator_pair = CreateScriptedTranslator(
      AnyValidTranslationScript(1),
      base::SequencedTaskRunner::GetCurrentDefault());
  auto translator_controller = translator_pair.controller;
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), raw_sink,
                                   raw_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachTranslatedCaptionSurface(
                     TranslatedSurfaceOptions(
                         2, TranslationFailurePolicy::kContinue),
                     std::move(translator_pair.translator), translated_sink,
                     translated_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(1));
  TEST_CHECK(translated_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("final", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(3));
  TEST_CHECK(translator_controller->requests().size() == 1);
  const TranslationRequest request = translator_controller->requests()[0];

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleting);
  TEST_CHECK(coordinator.surface_completion(1).has_value());
  TEST_CHECK(!coordinator.surface_completion(2).has_value());
  TEST_CHECK(!coordinator.session_completion().has_value());

  constexpr std::string_view kDiagnostic =
      "distinct final translation failure";
  TEST_CHECK(translator_controller->PostFailure(
      request.token,
      {TranslatorFailureCode::kNetwork, false, std::string(kDiagnostic)}));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.surface_completion(2).has_value());
  TEST_CHECK(coordinator.session_completion().has_value());
  TEST_CHECK(coordinator.surface_failure(2) == ErrorCode::kTranslatorFailed);
  TEST_CHECK(!coordinator.surface_failure(1).has_value());
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(translator_controller->expectations_satisfied());
  for (int attempt = 0; attempt < 100; ++attempt) {
    const auto completion = coordinator.session_completion();
    if (completion.has_value() &&
        completion->delivery_status == TerminalDeliveryStatus::kDelivered) {
      break;
    }
    RunOwnerFor(base::Milliseconds(1));
  }
  TEST_CHECK(coordinator.session_completion()->delivery_status ==
             TerminalDeliveryStatus::kDelivered);
  TEST_CHECK(translated_sink->WaitForEventCount(8));

  const auto translated_events = translated_sink->events();
  size_t translation_error_count = 0;
  size_t error_index = translated_events.size();
  size_t surface_completion_index = translated_events.size();
  size_t session_completion_index = translated_events.size();
  std::shared_ptr<const CanonicalEvent> exact_error_event;
  const CompletionEvent* surface_completion = nullptr;
  for (size_t index = 0; index < translated_events.size(); ++index) {
    if (const StreamingError* error = AsError(translated_events[index]);
        error && error->scope == ErrorScope::kTranslation) {
      ++translation_error_count;
      error_index = index;
      exact_error_event = translated_events[index];
      TEST_CHECK(error->code == ErrorCode::kTranslatorFailed);
      TEST_CHECK(error->diagnostic == kDiagnostic);
      TEST_CHECK(error->terminates_surface);
      TEST_CHECK(!error->terminates_session);
      TEST_CHECK(error->translation_request ==
                 std::optional<TranslationRequestKey>(request.key));
      TEST_CHECK(SameSourceRanges(
          error->source_ranges,
          std::vector<SourceRange>({MakeSourceRange(0, 2)})));
      TEST_CHECK(translated_events[index]->causal_parent != nullptr);
      TEST_CHECK(translated_events[index]->envelope.trace_graph_id ==
                 translated_events[index]
                     ->causal_parent->envelope.trace_graph_id);
      TEST_CHECK(SameSourceRanges(
          translated_events[index]->envelope.source_ranges,
          translated_events[index]->causal_parent->envelope.source_ranges));
    }
    if (const StreamingError* error = AsError(translated_events[index])) {
      TEST_CHECK(error->diagnostic.find(
                     "Final translation failed while") == std::string::npos);
    }
    if (const CompletionEvent* completion =
            AsCompletion(translated_events[index])) {
      if (completion->scope == EventScope::kSurface) {
        surface_completion = completion;
        surface_completion_index = index;
      } else {
        session_completion_index = index;
      }
    }
  }
  TEST_CHECK(translation_error_count == 1);
  TEST_CHECK(exact_error_event != nullptr);
  TEST_CHECK(surface_completion != nullptr);
  TEST_CHECK(surface_completion->reason ==
             CompletionReason::kErrorTerminated);
  TEST_CHECK(surface_completion->success_class ==
             CompletionSuccessClass::kFailed);
  TEST_CHECK(surface_completion->initiating_actor ==
             CompletionActor::kTranslator);
  TEST_CHECK(surface_completion->terminal_error_event_id ==
             exact_error_event->envelope.event_id);
  TEST_CHECK(error_index < surface_completion_index);
  TEST_CHECK(surface_completion_index < session_completion_index);
  TEST_CHECK(coordinator.surface_terminal_error(2)->event ==
             exact_error_event);
  return true;
}

bool FullOutputQueueStillDeliversFinalTranslationFailurePair() {
  base::Thread translated_thread("translation-drain-full-output-sink");
  TEST_CHECK(translated_thread.Start());
  auto translated_sink = std::make_shared<RecordingSink>(
      translated_thread.task_runner(), /*block_first_callback=*/true);
  ScopedSinkRelease release_on_return(translated_sink.get());

  ScriptedTranslatorPair translator_pair = CreateScriptedTranslator(
      AnyValidTranslationScript(2),
      base::SequencedTaskRunner::GetCurrentDefault());
  auto translator_controller = translator_pair.controller;
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions coordinator_options = DefaultCoordinatorOptions();
  coordinator_options.terminal_output_timeout = base::Milliseconds(10);
  RecognitionSessionCoordinator coordinator(std::move(coordinator_options),
                                               std::move(backend));
  TranslatedCaptionSurfaceOptions translated_options =
      TranslatedSurfaceOptions(2, TranslationFailurePolicy::kContinue);
  // Keep the first callback executing and allow a visible translated interim
  // plus every normal event through backend STOP to fill the ordinary queue
  // exactly. The required boundary and authoritative error/completion pair
  // must use terminal-reserved capacity.
  translated_options.output_queue.max_events = 6;
  TEST_CHECK(coordinator
                 .AttachTranslatedCaptionSurface(
                     std::move(translated_options),
                     std::move(translator_pair.translator), translated_sink,
                     translated_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitUntilBlocked());
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("visible", false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(translator_controller->requests().size() == 1);
  const TranslationRequest interim_request =
      translator_controller->requests()[0];
  TEST_CHECK(
      translator_controller->PostSuccess(interim_request.token, "visible-es"));
  RunOwnerUntilIdle();
  TEST_CHECK(
      backend_ptr->EmitResults({MakeResult("visible final", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(translator_controller->requests().size() == 2);
  const TranslationRequest request = translator_controller->requests()[1];
  TEST_CHECK(request.key.translated_segment_id ==
             interim_request.key.translated_segment_id);
  const auto full_stats = coordinator.surface_queue_stats(2);
  TEST_CHECK(full_stats.has_value());
  TEST_CHECK(full_stats->high_water_events == 3);
  TEST_CHECK(!full_stats->overflowed);

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleting);
  const auto stopped_stats = coordinator.surface_queue_stats(2);
  TEST_CHECK(stopped_stats.has_value());
  TEST_CHECK(stopped_stats->high_water_events == 6);
  TEST_CHECK(!stopped_stats->overflowed);
  constexpr std::string_view kDiagnostic = "failure with normal queue full";
  TEST_CHECK(translator_controller->PostFailure(
      request.token,
      {TranslatorFailureCode::kNetwork, false, std::string(kDiagnostic)}));
  RunOwnerUntilIdle();

  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.surface_failure(2) == ErrorCode::kTranslatorFailed);
  TEST_CHECK(coordinator.surface_terminal_error(2).has_value());
  TEST_CHECK(coordinator.surface_completion(2).has_value());
  TEST_CHECK(coordinator.session_completion().has_value());
  TEST_CHECK(translator_controller->expectations_satisfied());

  // Terminal attempt time starts only when the sink begins that terminal
  // write. Time spent queued behind an in-flight normal callback cannot consume
  // the boundary/error/completion attempt deadline.
  RunOwnerFor(base::Milliseconds(30));
  TEST_CHECK(coordinator.surface_terminal_error(2)->delivery_status ==
             TerminalDeliveryStatus::kQueued);
  TEST_CHECK(coordinator.surface_completion(2)->delivery_status ==
             TerminalDeliveryStatus::kQueued);
  TEST_CHECK(coordinator.session_completion()->delivery_status ==
             TerminalDeliveryStatus::kQueued);

  translated_sink->Release();
  TEST_CHECK(translated_sink->WaitUntilBlockReturned());
  TEST_CHECK(translated_sink->WaitForEventCount(10));
  RunOwnerUntilIdle();
  const auto events = translated_sink->events();
  TEST_CHECK(events.size() == 10);
  TEST_CHECK(AsLifecycle(events[0]) != nullptr);
  TEST_CHECK(AsLifecycle(events[0])->kind == LifecycleEventKind::kStarted);
  TEST_CHECK(AsSource(events[1]) != nullptr);
  TEST_CHECK(AsSource(events[1])->kind == SourceEventKind::kAttached);
  const TranslatedCaptionRevision* interim = AsTranslatedCaption(events[2]);
  TEST_CHECK(interim != nullptr);
  TEST_CHECK(!interim->is_final);
  TEST_CHECK(interim->translated_revision == 1);
  TEST_CHECK(AsLifecycle(events[3]) != nullptr);
  TEST_CHECK(AsLifecycle(events[3])->kind ==
             LifecycleEventKind::kStopRequested);
  TEST_CHECK(AsLifecycle(events[4]) != nullptr);
  TEST_CHECK(AsLifecycle(events[4])->kind == LifecycleEventKind::kDraining);
  TEST_CHECK(AsLifecycle(events[5]) != nullptr);
  TEST_CHECK(AsLifecycle(events[5])->kind ==
             LifecycleEventKind::kBackendStopped);
  const SegmentBoundary* boundary = AsSegmentBoundary(events[6]);
  const StreamingError* error = AsError(events[7]);
  const CompletionEvent* surface_completion = AsCompletion(events[8]);
  const CompletionEvent* session_completion = AsCompletion(events[9]);
  TEST_CHECK(boundary != nullptr);
  TEST_CHECK(boundary->segment_id == interim->translated_segment_id);
  TEST_CHECK(boundary->last_revision == 1);
  TEST_CHECK(boundary->reason == SegmentBoundaryReason::kSurfacePolicy);
  TEST_CHECK(error != nullptr);
  TEST_CHECK(error->scope == ErrorScope::kTranslation);
  TEST_CHECK(error->code == ErrorCode::kTranslatorFailed);
  TEST_CHECK(error->diagnostic == kDiagnostic);
  TEST_CHECK(error->terminates_surface);
  TEST_CHECK(error->translation_request ==
             std::optional<TranslationRequestKey>(request.key));
  TEST_CHECK(surface_completion != nullptr);
  TEST_CHECK(surface_completion->scope == EventScope::kSurface);
  TEST_CHECK(surface_completion->terminal_error_event_id ==
             events[7]->envelope.event_id);
  TEST_CHECK(!surface_completion->normal_output_abandoned);
  TEST_CHECK(!surface_completion->terminal_output_abandoned);
  TEST_CHECK(!surface_completion->abandonment_reason.has_value());
  TEST_CHECK(session_completion != nullptr);
  TEST_CHECK(session_completion->scope == EventScope::kSession);
  for (const auto& event : events) {
    const StreamingError* candidate = AsError(event);
    TEST_CHECK(!candidate || candidate->code != ErrorCode::kOutputOverflow);
  }
  return true;
}

bool MultipleFinalTranslationFailuresUseFirstAuthority() {
  base::Thread translated_thread("translation-multiple-final-failure-sink");
  TEST_CHECK(translated_thread.Start());
  auto translated_sink =
      std::make_shared<RecordingSink>(translated_thread.task_runner());

  ScriptedTranslatorPair translator_pair = CreateScriptedTranslator(
      AnyValidTranslationScript(2),
      base::SequencedTaskRunner::GetCurrentDefault());
  auto translator_controller = translator_pair.controller;
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TranslatedCaptionSurfaceOptions translated_options =
      TranslatedSurfaceOptions(2, TranslationFailurePolicy::kContinue);
  translated_options.max_active_final_requests = 2;
  TEST_CHECK(coordinator
                 .AttachTranslatedCaptionSurface(
                     std::move(translated_options),
                     std::move(translator_pair.translator), translated_sink,
                     translated_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  RunOwnerUntilIdle();

  std::vector<BackendRecognitionResult> results;
  results.push_back(MakeResult("first final", true, 0, 2));
  results.push_back(MakeResult("second final", true, 2, 4));
  TEST_CHECK(backend_ptr->EmitResults(std::move(results)));
  RunOwnerUntilIdle();
  const std::vector<TranslationRequest> requests =
      translator_controller->requests();
  TEST_CHECK(requests.size() == 2);

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleting);

  constexpr std::string_view kDiagnostic =
      "first final failure remains authoritative";
  TEST_CHECK(translator_controller->PostFailure(
      requests[0].token,
      {TranslatorFailureCode::kNetwork, false, std::string(kDiagnostic)}));
  RunOwnerUntilIdle();

  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(translator_controller->cancellations() ==
             std::vector<TranslationRequestToken>({requests[1].token}));
  TEST_CHECK(translator_controller->expectations_satisfied());
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(coordinator.surface_failure(2) == ErrorCode::kTranslatorFailed);
  TEST_CHECK(coordinator.surface_terminal_error(2).has_value());
  TEST_CHECK(coordinator.surface_completion(2).has_value());
  TEST_CHECK(coordinator.session_completion().has_value());
  const CompletionEvent* recorded_surface_completion =
      AsCompletion(coordinator.surface_completion(2)->event);
  const CompletionEvent* recorded_session_completion =
      AsCompletion(coordinator.session_completion()->event);
  TEST_CHECK(recorded_surface_completion != nullptr);
  TEST_CHECK(recorded_session_completion != nullptr);
  TEST_CHECK(recorded_surface_completion->final_translation_abandoned);
  TEST_CHECK(recorded_session_completion->final_translation_abandoned);

  TEST_CHECK(translated_sink->WaitForEventCount(8));
  const auto events = translated_sink->events();
  size_t translation_error_count = 0;
  size_t translated_revision_count = 0;
  std::shared_ptr<const CanonicalEvent> exact_error_event;
  const CompletionEvent* delivered_surface_completion = nullptr;
  for (const auto& event : events) {
    if (AsTranslatedCaption(event)) {
      ++translated_revision_count;
    }
    if (const StreamingError* error = AsError(event);
        error && error->scope == ErrorScope::kTranslation) {
      ++translation_error_count;
      exact_error_event = event;
      TEST_CHECK(error->diagnostic == kDiagnostic);
      TEST_CHECK(error->terminates_surface);
      TEST_CHECK(error->translation_request ==
                 std::optional<TranslationRequestKey>(requests[0].key));
      TEST_CHECK(SameSourceRanges(
          error->source_ranges,
          std::vector<SourceRange>({MakeSourceRange(0, 2)})));
      TEST_CHECK(event->causal_parent != nullptr);
      TEST_CHECK(event->envelope.trace_graph_id ==
                 event->causal_parent->envelope.trace_graph_id);
    }
    if (const CompletionEvent* completion = AsCompletion(event);
        completion && completion->scope == EventScope::kSurface) {
      delivered_surface_completion = completion;
    }
  }
  TEST_CHECK(translation_error_count == 1);
  TEST_CHECK(translated_revision_count == 0);
  TEST_CHECK(exact_error_event != nullptr);
  TEST_CHECK(delivered_surface_completion != nullptr);
  TEST_CHECK(delivered_surface_completion->terminal_error_event_id ==
             exact_error_event->envelope.event_id);
  TEST_CHECK(delivered_surface_completion->final_translation_abandoned);
  return true;
}

bool SourceLanguageBarrierRejectsQueuedOldInterimCallback() {
  base::Thread translated_thread("translation-language-race-sink");
  TEST_CHECK(translated_thread.Start());
  auto translated_sink =
      std::make_shared<RecordingSink>(translated_thread.task_runner());
  ScriptedTranslatorPair translator_pair = CreateScriptedTranslator(
      AnyValidTranslationScript(2),
      base::SequencedTaskRunner::GetCurrentDefault());
  auto translator_controller = translator_pair.controller;
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachTranslatedCaptionSurface(
                     TranslatedSurfaceOptions(2),
                     std::move(translator_pair.translator), translated_sink,
                     translated_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(2));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("old", false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(translator_controller->requests().size() == 1);
  const TranslationRequest old_request =
      translator_controller->requests()[0];
  TEST_CHECK(backend_ptr->EmitLanguage(MakeLanguage("fr", 2)));
  TEST_CHECK(translator_controller->PostSuccess(old_request.token, "stale"));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(3));
  TEST_CHECK(translated_sink->event_count() == 3);
  TEST_CHECK(AsLanguage(translated_sink->events()[2]) != nullptr);
  TEST_CHECK(AsLanguage(translated_sink->events()[2])->language == "fr");
  TEST_CHECK(translator_controller->cancellations() ==
             std::vector<TranslationRequestToken>({old_request.token}));
  for (const auto& event : translated_sink->events()) {
    TEST_CHECK(AsTranslatedCaption(event) == nullptr);
    TEST_CHECK(AsSegmentBoundary(event) == nullptr);
    TEST_CHECK(AsError(event) == nullptr);
  }

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("new", true, 2, 4)}));
  RunOwnerUntilIdle();
  TEST_CHECK(translator_controller->requests().size() == 2);
  const TranslationRequest new_request =
      translator_controller->requests()[1];
  TEST_CHECK(new_request.key.translation_generation == 2);
  TEST_CHECK(new_request.key.source_language_generation == 2);
  TEST_CHECK(new_request.key.target_language_generation == 1);
  TEST_CHECK(new_request.key.source_language == "fr");
  TEST_CHECK(new_request.key.translated_segment_id !=
             old_request.key.translated_segment_id);
  TEST_CHECK(translator_controller->PostSuccess(new_request.token, "nouveau"));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(4));
  const TranslatedCaptionRevision* translated =
      AsTranslatedCaption(translated_sink->events()[3]);
  TEST_CHECK(translated != nullptr);
  TEST_CHECK(translated->text == "nouveau");
  TEST_CHECK(translated->source_language == "fr");
  TEST_CHECK(translated->translated_revision == 1);
  TEST_CHECK(translator_controller->expectations_satisfied());

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  return true;
}

bool LanguageCandidatesDoNotInterruptTranslationBeforeAppliedSwitch() {
  base::Thread translated_thread("translation-applied-language-sink");
  TEST_CHECK(translated_thread.Start());
  auto translated_sink =
      std::make_shared<RecordingSink>(translated_thread.task_runner());
  ScriptedTranslatorPair translator_pair = CreateScriptedTranslator(
      AnyValidTranslationScript(2),
      base::SequencedTaskRunner::GetCurrentDefault());
  auto translator_controller = translator_pair.controller;
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachTranslatedCaptionSurface(
                     TranslatedSurfaceOptions(2),
                     std::move(translator_pair.translator), translated_sink,
                     translated_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(2));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("first", false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(translator_controller->requests().size() == 1);
  const TranslationRequest first_request =
      translator_controller->requests()[0];
  TEST_CHECK(translator_controller->PostSuccess(first_request.token, "primero"));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(3));
  TEST_CHECK(AsTranslatedCaption(translated_sink->events()[2]) != nullptr);

  BackendLanguageUpdate candidate = MakeLanguage("ja-JP", 2);
  candidate.application_status = LanguageApplicationStatus::kNotRequested;
  candidate.applies_from_frame.reset();
  TEST_CHECK(backend_ptr->EmitLanguage(std::move(candidate)));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(4));
  TEST_CHECK(AsLanguage(translated_sink->events()[3]) != nullptr);
  TEST_CHECK(AsLanguage(translated_sink->events()[3])->application_status ==
             LanguageApplicationStatus::kNotRequested);
  TEST_CHECK(translator_controller->requests().size() == 1);
  for (const auto& event : translated_sink->events()) {
    TEST_CHECK(AsSegmentBoundary(event) == nullptr);
    TEST_CHECK(AsError(event) == nullptr);
  }

  BackendLanguageUpdate applied = MakeLanguage("fr-FR", 2);
  applied.applies_from_frame.reset();
  TEST_CHECK(backend_ptr->EmitLanguage(std::move(applied)));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(6));
  const auto after_switch = translated_sink->events();
  TEST_CHECK(AsLanguage(after_switch[4]) != nullptr);
  TEST_CHECK(AsLanguage(after_switch[4])->application_status ==
             LanguageApplicationStatus::kApplied);
  const SegmentBoundary* boundary = AsSegmentBoundary(after_switch[5]);
  TEST_CHECK(boundary != nullptr);
  TEST_CHECK(boundary->reason ==
             SegmentBoundaryReason::kLanguageGenerationChange);
  TEST_CHECK(boundary->last_revision == 1);
  TEST_CHECK(after_switch[5]->envelope.source_ranges.empty());
  TEST_CHECK(after_switch[5]->causal_parent == after_switch[4]);
  TEST_CHECK(coordinator.surface_failure(2) == std::nullopt);

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("second", true, 2, 4)}));
  RunOwnerUntilIdle();
  TEST_CHECK(translator_controller->requests().size() == 2);
  const TranslationRequest second_request =
      translator_controller->requests()[1];
  TEST_CHECK(second_request.key.translation_generation == 2);
  TEST_CHECK(second_request.key.source_language_generation == 2);
  TEST_CHECK(second_request.key.source_language == "fr-FR");
  TEST_CHECK(translator_controller->PostSuccess(second_request.token, "deux"));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(7));
  const TranslatedCaptionRevision* translated =
      AsTranslatedCaption(translated_sink->events()[6]);
  TEST_CHECK(translated != nullptr);
  TEST_CHECK(translated->text == "deux");
  TEST_CHECK(translated->source_language == "fr-FR");
  TEST_CHECK(translator_controller->expectations_satisfied());

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.surface_failure(2) == std::nullopt);
  return true;
}

bool AbortCancelsFinalTranslationWithoutWaiting() {
  base::Thread translated_thread("translation-abort-sink");
  TEST_CHECK(translated_thread.Start());
  auto translated_sink =
      std::make_shared<RecordingSink>(translated_thread.task_runner());
  ScriptedTranslatorPair translator_pair = CreateScriptedTranslator(
      AnyValidTranslationScript(1),
      base::SequencedTaskRunner::GetCurrentDefault());
  auto translator_controller = translator_pair.controller;
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachTranslatedCaptionSurface(
                     TranslatedSurfaceOptions(2),
                     std::move(translator_pair.translator), translated_sink,
                     translated_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("pending", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(translator_controller->requests().size() == 1);
  const TranslationRequestToken request_token =
      translator_controller->requests()[0].token;

  TEST_CHECK(coordinator.Abort().status == SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(translator_controller->cancellations() ==
             std::vector<TranslationRequestToken>({request_token}));
  TEST_CHECK(coordinator.surface_completion(2).has_value());
  TEST_CHECK(coordinator.session_completion().has_value());
  const CompletionEvent* surface_completion =
      AsCompletion(coordinator.surface_completion(2)->event);
  const CompletionEvent* session_completion =
      AsCompletion(coordinator.session_completion()->event);
  TEST_CHECK(surface_completion != nullptr);
  TEST_CHECK(session_completion != nullptr);
  TEST_CHECK(surface_completion->final_translation_abandoned);
  TEST_CHECK(session_completion->final_translation_abandoned);
  TEST_CHECK(surface_completion->reason == CompletionReason::kAborted);
  return true;
}

bool SurfaceDetachCancelsOnlyDetachedTranslation() {
  base::Thread raw_thread("surface-detach-raw-sink");
  base::Thread translated_thread("surface-detach-translated-sink");
  TEST_CHECK(raw_thread.Start());
  TEST_CHECK(translated_thread.Start());
  auto raw_sink =
      std::make_shared<RecordingSink>(raw_thread.task_runner());
  auto translated_sink =
      std::make_shared<RecordingSink>(translated_thread.task_runner());

  ScriptedTranslatorPair translator_pair = CreateScriptedTranslator(
      AnyValidTranslationScript(1),
      base::SequencedTaskRunner::GetCurrentDefault());
  auto translator_controller = translator_pair.controller;
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), raw_sink,
                                   raw_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachTranslatedCaptionSurface(
                     TranslatedSurfaceOptions(2),
                     std::move(translator_pair.translator), translated_sink,
                     translated_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(1));
  TEST_CHECK(translated_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(2));
  TEST_CHECK(translated_sink->WaitForEventCount(2));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("pending", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(3));
  TEST_CHECK(translator_controller->requests().size() == 1);
  const TranslationRequestToken token =
      translator_controller->requests()[0].token;

  TEST_CHECK(coordinator.SurfaceDetach(2).status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  TEST_CHECK(translated_sink->WaitForEventCount(3));
  TEST_CHECK(translator_controller->cancellations() ==
             std::vector<TranslationRequestToken>({token}));
  TEST_CHECK(translator_controller->expectations_satisfied());
  TEST_CHECK(backend_ptr->end_of_audio_count == 0);
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(!coordinator.surface_failure(2).has_value());
  TEST_CHECK(!coordinator.surface_terminal_error(2).has_value());
  const auto detached_events = translated_sink->events();
  const CompletionEvent* detached = AsCompletion(detached_events[2]);
  TEST_CHECK(detached != nullptr);
  TEST_CHECK(detached->scope == EventScope::kSurface);
  TEST_CHECK(detached->reason == CompletionReason::kDetached);
  TEST_CHECK(detached->success_class == CompletionSuccessClass::kCancelled);
  TEST_CHECK(detached->initiating_actor == CompletionActor::kSurfaceOwner);
  TEST_CHECK(detached->final_translation_abandoned);
  TEST_CHECK(!detached->terminal_error_event_id.has_value());

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("raw survives", true, 2, 4)}));
  RunOwnerUntilIdle();
  TEST_CHECK(raw_sink->WaitForEventCount(4));
  TEST_CHECK(AsRecognition(raw_sink->events()[3]) != nullptr);
  TEST_CHECK(AsRecognition(raw_sink->events()[3])->hypotheses[0].text ==
             "raw survives");
  TEST_CHECK(translated_sink->event_count() == 3);
  TEST_CHECK(coordinator.SurfaceDetach(2).status ==
             SessionCommandStatus::kCompleted);
  TEST_CHECK(translated_sink->event_count() == 3);

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  return true;
}

bool SurfaceStopAndDrainRejectsSharedStreamWithoutSideEffects() {
  base::Thread first_thread("surface-stop-first-sink");
  base::Thread second_thread("surface-stop-second-sink");
  TEST_CHECK(first_thread.Start());
  TEST_CHECK(second_thread.Start());
  auto first_sink =
      std::make_shared<RecordingSink>(first_thread.task_runner());
  auto second_sink =
      std::make_shared<RecordingSink>(second_thread.task_runner());

  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), first_sink,
                                   first_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(2), second_sink,
                                   second_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.SurfaceStopAndDrain(99).status ==
             SessionCommandStatus::kInvalidState);
  TEST_CHECK(coordinator.SurfaceStopAndDrain(1).status ==
             SessionCommandStatus::kIncompatibleSharedStream);
  TEST_CHECK(!coordinator.surface_completion(1).has_value());

  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(first_sink->WaitForEventCount(1));
  TEST_CHECK(second_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(first_sink->WaitForEventCount(2));
  TEST_CHECK(second_sink->WaitForEventCount(2));

  TEST_CHECK(coordinator.SurfaceStopAndDrain(1).status ==
             SessionCommandStatus::kIncompatibleSharedStream);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(!coordinator.surface_completion(1).has_value());
  TEST_CHECK(backend_ptr->end_of_audio_count == 0);
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("shared", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(first_sink->WaitForEventCount(3));
  TEST_CHECK(second_sink->WaitForEventCount(3));
  TEST_CHECK(AsRecognition(first_sink->events()[2]) != nullptr);
  TEST_CHECK(AsRecognition(second_sink->events()[2]) != nullptr);

  const SessionCommandResult session_stop = coordinator.StopAndDrain();
  TEST_CHECK(session_stop.status == SessionCommandStatus::kAccepted);
  const SessionCommandResult subsumed_stop =
      coordinator.SurfaceStopAndDrain(1);
  TEST_CHECK(subsumed_stop.status == SessionCommandStatus::kAccepted);
  TEST_CHECK(subsumed_stop.cutoff_session_frame ==
             session_stop.cutoff_session_frame);
  TEST_CHECK(backend_ptr->end_of_audio_count == 1);
  TEST_CHECK(backend_ptr->abort_count == 0);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  return true;
}

bool OnlyCaptionLimitUsesStopAndDrainWhenTerminalPathRemains() {
  base::Thread caption_thread("last-caption-limit-sink");
  TEST_CHECK(caption_thread.Start());
  auto caption_sink =
      std::make_shared<RecordingSink>(caption_thread.task_runner());
  CaptionTextSurfaceOptions caption_options;
  caption_options.surface_id = 1;
  caption_options.stabilizer = {0, 5, 5};
  caption_options.output_queue = {32, 64 * 1024};

  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachCaptionSurface(caption_options, caption_sink,
                                       caption_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(caption_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(caption_sink->WaitForEventCount(2));

  TEST_CHECK(
      backend_ptr->EmitResults({MakeResult("too-long", false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.surface_failure(1) ==
             ErrorCode::kCaptionSegmentLimit);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kDraining);
  TEST_CHECK(backend_ptr->end_of_audio_count == 1);
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(caption_sink->WaitForEventCount(4));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("final", true, 0, 2)}));
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  return true;
}

bool OnlySurfaceOverflowUsesStopAndDrainWhenTerminalPathRemains() {
  base::Thread sink_thread("last-surface-overflow-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink =
      std::make_shared<RecordingSink>(sink_thread.task_runner(), true);
  ScopedSinkRelease release_on_return(sink.get());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  RawTextSurfaceOptions options = SurfaceOptions(1);
  options.output_queue.max_events = 2;
  TEST_CHECK(coordinator
                 .AttachRawSurface(options, sink, sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitUntilBlocked());
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("overflow", false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.surface_failure(1) == ErrorCode::kOutputOverflow);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kDraining);
  TEST_CHECK(backend_ptr->end_of_audio_count == 1);
  TEST_CHECK(backend_ptr->abort_count == 0);

  sink->Release();
  TEST_CHECK(sink->WaitUntilBlockReturned());
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("final", true, 0, 2)}));
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  return true;
}

bool BackendCallbackMailboxOverflowIsBoundedAndObservable() {
  base::Thread sink_thread("mailbox-overflow-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.backend_callback_queue = {2, 64 * 1024};
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));

  TEST_CHECK(backend_ptr->EmitLanguage(MakeLanguage("en-US", 0)));
  TEST_CHECK(backend_ptr->EmitLanguage(MakeLanguage("fr-FR", 1)));
  TEST_CHECK(backend_ptr->EmitLanguage(MakeLanguage("de-DE", 2)));
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(3));
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendCallbackOverflow);
  TEST_CHECK(coordinator.backend_callback_high_water_events() == 2);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(!coordinator.pcm_ingress_for_testing()->accepting_audio());

  TEST_CHECK(backend_ptr->EmitLanguage(MakeLanguage("es-ES", 3)));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(5));
  TEST_CHECK(AsError(sink->events()[3]) != nullptr);
  TEST_CHECK(AsCompletion(sink->events()[4]) != nullptr);
  return true;
}

bool TerminalBackendCallbackUsesReservedMailboxSlot() {
  base::Thread sink_thread("mailbox-terminal-reserve-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.backend_callback_queue = {1, 64 * 1024};
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));

  TEST_CHECK(backend_ptr->EmitLanguage(MakeLanguage("en-US", 0)));
  TEST_CHECK(backend_ptr->EmitError(
      {ErrorCode::kNetwork, "backend network failure"}));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code == ErrorCode::kNetwork);
  TEST_CHECK(coordinator.backend_callback_high_water_events() == 2);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(sink->WaitForEventCount(6));
  TEST_CHECK(AsLanguage(sink->events()[1]) != nullptr);
  TEST_CHECK(AsError(sink->events()[2]) != nullptr);
  return true;
}

bool NormalCallbackOverflowCannotBeMaskedByTerminalCallback() {
  base::Thread sink_thread("mailbox-overflow-terminal-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.backend_callback_queue = {1, 64 * 1024};
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));

  TEST_CHECK(backend_ptr->EmitLanguage(MakeLanguage("en-US", 0)));
  TEST_CHECK(backend_ptr->EmitLanguage(MakeLanguage("fr-FR", 1)));
  TEST_CHECK(backend_ptr->EmitError(
      {ErrorCode::kNetwork, "must not mask callback loss"}));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendCallbackOverflow);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(sink->WaitForEventCount(6));
  TEST_CHECK(AsLanguage(sink->events()[1]) != nullptr);
  TEST_CHECK(AsError(sink->events()[2]) != nullptr);
  TEST_CHECK(AsError(sink->events()[2])->code ==
             ErrorCode::kBackendCallbackOverflow);
  return true;
}

bool OversizedTerminalBackendCallbackReportsOverflow() {
  base::Thread sink_thread("mailbox-oversized-terminal-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.backend_callback_queue = {32, 1024};
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));

  TEST_CHECK(backend_ptr->EmitError(
      {ErrorCode::kNetwork, std::string(4096, 'x')}));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendCallbackOverflow);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(sink->WaitForEventCount(5));
  TEST_CHECK(AsError(sink->events()[1]) != nullptr);
  TEST_CHECK(AsError(sink->events()[1])->code ==
             ErrorCode::kBackendCallbackOverflow);
  return true;
}

bool BackendCallbackByteLimitRejectsOversizedResult() {
  base::Thread sink_thread("mailbox-byte-limit-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.backend_callback_queue = {32, 1024};
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));

  TEST_CHECK(backend_ptr->EmitResults(
      {MakeResult(std::string(4096, 'x'), false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendCallbackOverflow);
  TEST_CHECK(sink->WaitForEventCount(4));
  TEST_CHECK(AsSource(sink->events()[1]) != nullptr);
  TEST_CHECK(AsError(sink->events()[2]) != nullptr);
  TEST_CHECK(AsCompletion(sink->events()[3]) != nullptr);
  TEST_CHECK(backend_ptr->abort_count == 1);
  return true;
}

bool SurfaceByteLimitFailsOnlyThatSurface() {
  base::Thread bounded_sink_thread("surface-byte-limit-sink");
  base::Thread normal_sink_thread("surface-byte-normal-sink");
  TEST_CHECK(bounded_sink_thread.Start());
  TEST_CHECK(normal_sink_thread.Start());
  auto bounded_sink =
      std::make_shared<RecordingSink>(bounded_sink_thread.task_runner());
  auto normal_sink =
      std::make_shared<RecordingSink>(normal_sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  RawTextSurfaceOptions bounded_options = SurfaceOptions(1);
  bounded_options.output_queue = {32, 1024};
  TEST_CHECK(coordinator
                 .AttachRawSurface(bounded_options, bounded_sink,
                                   bounded_sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(2), normal_sink,
                                   normal_sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(bounded_sink->WaitForEventCount(1));
  TEST_CHECK(normal_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));

  TEST_CHECK(backend_ptr->EmitResults(
      {MakeResult(std::string(4096, 'x'), false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(normal_sink->WaitForEventCount(3));
  TEST_CHECK(bounded_sink->WaitForEventCount(4));
  TEST_CHECK(AsSource(bounded_sink->events()[1]) != nullptr);
  TEST_CHECK(AsError(bounded_sink->events()[2]) != nullptr);
  TEST_CHECK(AsCompletion(bounded_sink->events()[3]) != nullptr);
  TEST_CHECK(coordinator.surface_failure(1).has_value());
  TEST_CHECK(*coordinator.surface_failure(1) == ErrorCode::kOutputOverflow);
  TEST_CHECK(!coordinator.surface_failure(2).has_value());
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(!coordinator.backend_failure().has_value());
  return true;
}

bool ReadyBuildsIngressAndWritableCreditReturnsToSource() {
  base::Thread sink_thread("ingress-integration-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.max_queued_audio_frames = 16;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  std::vector<uint64_t> writable_notifications;
  coordinator.SetIngressWritableCallback(base::BindRepeating(
      [](std::vector<uint64_t>* values, uint64_t writable_frames) {
        values->push_back(writable_frames);
      },
      &writable_notifications));
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  BackendCapabilities capabilities = DefaultCapabilities(0);
  capabilities.max_submission_frames = 8;
  capabilities.audio_capacity_frames = 16;
  TEST_CHECK(backend_ptr->EmitReady(std::move(capabilities)));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(coordinator.pcm_ingress_for_testing() != nullptr);
  TEST_CHECK(coordinator.OpenSourceEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  PcmAudioFrame frame = MakeAudioFrame(0, 16);
  TEST_CHECK(coordinator.SubmitAudio(&frame).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(!frame.samples);
  TEST_CHECK(coordinator.writable_audio_frames() == 0);
  TEST_CHECK(backend_ptr->submit_count == 0);
  TEST_CHECK(coordinator.RequestAudioWritableNotification(1).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(writable_notifications.empty());
  TEST_CHECK(backend_ptr->EmitWritable(16));
  RunOwnerUntilIdle();
  TEST_CHECK(writable_notifications.size() == 1);
  TEST_CHECK(writable_notifications[0] == 16);
  TEST_CHECK(backend_ptr->submit_count == 2);
  TEST_CHECK(backend_ptr->submitted_session_frames ==
             std::vector<SessionFrameIndex>({0, 8}));
  TEST_CHECK(backend_ptr->submitted_frame_counts ==
             std::vector<uint64_t>({8, 8}));
  return true;
}

bool StartupFailsBeforeAcceptingWhenStartedCannotBeQueued() {
  base::Thread staged_sink_thread("startup-staged-sink");
  base::Thread failing_sink_thread("startup-failing-sink");
  TEST_CHECK(staged_sink_thread.Start());
  TEST_CHECK(failing_sink_thread.Start());
  auto staged_sink =
      std::make_shared<RecordingSink>(staged_sink_thread.task_runner());
  auto failing_sink =
      std::make_shared<RecordingSink>(failing_sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), staged_sink,
                                   staged_sink_thread.task_runner())
                 .ok());
  RawTextSurfaceOptions failing_options = SurfaceOptions(2);
  failing_options.output_queue = {1, 1};
  TEST_CHECK(coordinator
                 .AttachRawSurface(failing_options, failing_sink,
                                   failing_sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kOutputStartupFailed);
  TEST_CHECK(staged_sink->WaitForEventCount(2));
  TEST_CHECK(failing_sink->WaitForEventCount(2));
  TEST_CHECK(AsError(staged_sink->events()[0]) != nullptr);
  TEST_CHECK(AsCompletion(staged_sink->events()[1]) != nullptr);
  TEST_CHECK(AsError(failing_sink->events()[0]) != nullptr);
  TEST_CHECK(AsCompletion(failing_sink->events()[1]) != nullptr);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(coordinator.pcm_ingress_for_testing() != nullptr);
  TEST_CHECK(!coordinator.pcm_ingress_for_testing()->accepting_audio());
  return true;
}

bool EmptyRecognitionOutcomesProjectNoMatch() {
  base::Thread sink_thread("empty-result-no-match-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));

  BackendRecognitionResult empty_list;
  empty_list.is_final = true;
  empty_list.audio_start_frame = 0;
  empty_list.audio_end_frame = 2;
  empty_list.source_ranges.push_back(MakeSourceRange(0, 2));
  BackendRecognitionResult empty_top = MakeResult("", true, 2, 4);
  TEST_CHECK(backend_ptr->EmitResults({std::move(empty_list)}));
  TEST_CHECK(backend_ptr->EmitResults({std::move(empty_top)}));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(4));
  const auto events = sink->events();
  TEST_CHECK(AsSource(events[1]) != nullptr);
  TEST_CHECK(AsNoMatch(events[2]) != nullptr);
  TEST_CHECK(AsNoMatch(events[3]) != nullptr);
  TEST_CHECK(AsNoMatch(events[2])->reason ==
             BackendNoMatchReason::kNoHypothesis);
  TEST_CHECK(AsNoMatch(events[3])->reason ==
             BackendNoMatchReason::kNoHypothesis);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(!coordinator.backend_failure().has_value());
  return true;
}

bool ExplicitNoMatchSupersedesOpenProvisionalSegment() {
  base::Thread sink_thread("no-match-supersedes-interim-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("partial", false, 0, 2)}));
  TEST_CHECK(backend_ptr->EmitNoMatch(MakeNoMatch(2, 4)));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(5));
  auto events = sink->events();
  TEST_CHECK(AsSource(events[1]) != nullptr);
  const RecognitionUpdate* provisional = AsRecognition(events[2]);
  TEST_CHECK(provisional != nullptr);
  TEST_CHECK(!provisional->is_final);
  TEST_CHECK(provisional->segment_id == 1);
  const SegmentBoundary* boundary = AsSegmentBoundary(events[3]);
  TEST_CHECK(boundary != nullptr);
  TEST_CHECK(boundary->segment_id == 1);
  TEST_CHECK(boundary->last_revision == 1);
  TEST_CHECK(boundary->reason == SegmentBoundaryReason::kSuperseded);
  TEST_CHECK(boundary->next_session_frame == 2);
  const NoMatch* no_match = AsNoMatch(events[4]);
  TEST_CHECK(no_match != nullptr);
  TEST_CHECK(no_match->reason == BackendNoMatchReason::kBackendNoMatch);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(!coordinator.backend_failure().has_value());

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("next", true, 2, 4)}));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(6));
  events = sink->events();
  const RecognitionUpdate* next = AsRecognition(events[5]);
  TEST_CHECK(next != nullptr);
  TEST_CHECK(next->is_final);
  TEST_CHECK(next->segment_id == 2);
  TEST_CHECK(next->revision == 1);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(!coordinator.backend_failure().has_value());
  return true;
}

bool FatalIngressCallbackStopsLaterMailboxResults() {
  base::Thread sink_thread("fatal-ingress-batch-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));

  TEST_CHECK(backend_ptr->EmitWritable(65));
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("must not emit", true, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendResultProtocolError);
  TEST_CHECK(sink->WaitForEventCount(4));
  TEST_CHECK(AsSource(sink->events()[1]) != nullptr);
  TEST_CHECK(AsError(sink->events()[2]) != nullptr);
  TEST_CHECK(AsCompletion(sink->events()[3]) != nullptr);
  TEST_CHECK(backend_ptr->abort_count == 1);
  return true;
}

bool ResultAttributionMustReferenceSubmittedAudio() {
  base::Thread sink_thread("submitted-attribution-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));

  TEST_CHECK(backend_ptr->EmitResults({MakeResult("future", true, 0, 3)}));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendResultProtocolError);
  TEST_CHECK(sink->WaitForEventCount(4));
  TEST_CHECK(AsSource(sink->events()[1]) != nullptr);
  TEST_CHECK(AsError(sink->events()[2]) != nullptr);
  TEST_CHECK(AsCompletion(sink->events()[3]) != nullptr);
  TEST_CHECK(backend_ptr->abort_count == 1);
  return true;
}

bool InvalidLanguageTagFailsBeforeCanonicalPublication() {
  base::Thread sink_thread("invalid-language-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));

  TEST_CHECK(backend_ptr->EmitLanguage(MakeLanguage("not a tag", 0)));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendResultProtocolError);
  TEST_CHECK(sink->WaitForEventCount(3));
  TEST_CHECK(AsError(sink->events()[1]) != nullptr);
  TEST_CHECK(AsCompletion(sink->events()[2]) != nullptr);
  TEST_CHECK(backend_ptr->abort_count == 1);
  return true;
}

bool ReservedBackendCapacityCountsAgainstMailboxBytes() {
  base::Thread sink_thread("reserved-capacity-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.backend_callback_queue = {32, 1024};
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));

  BackendRecognitionResult result = MakeResult("x", true, 0, 2);
  result.hypotheses[0].text.reserve(4096);
  std::vector<BackendRecognitionResult> results;
  results.push_back(std::move(result));
  TEST_CHECK(backend_ptr->EmitResults(std::move(results)));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendCallbackOverflow);
  TEST_CHECK(sink->WaitForEventCount(4));
  TEST_CHECK(AsSource(sink->events()[1]) != nullptr);
  TEST_CHECK(AsError(sink->events()[2]) != nullptr);
  TEST_CHECK(AsCompletion(sink->events()[3]) != nullptr);
  TEST_CHECK(backend_ptr->abort_count == 1);
  return true;
}

bool CoordinatorDestructionExpiresBackendCallbackEndpoint() {
  base::Thread sink_thread("endpoint-lifetime-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  auto coordinator = std::make_unique<RecognitionSessionCoordinator>(
      DefaultCoordinatorOptions(), std::move(backend));
  TEST_CHECK(coordinator
                 ->AttachRawSurface(SurfaceOptions(1), sink,
                                    sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator->Start().status == BackendStartStatus::kPending);
  std::weak_ptr<RecognitionBackendClient> endpoint =
      backend_ptr->client_for_testing();
  TEST_CHECK(!endpoint.expired());
  coordinator.reset();
  TEST_CHECK(endpoint.expired());
  return true;
}

bool CoordinatorDestructionAbortsLiveBackendAndDrainsDetachedOutput() {
  base::Thread sink_thread("destruction-detached-output-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  sink->BlockOnCallback(1);
  ScopedSinkRelease release_on_return(sink.get());
  auto lifetime_state = std::make_shared<FakeBackendLifetimeState>();
  auto backend = std::make_unique<FakeBackend>(lifetime_state);
  FakeBackend* backend_ptr = backend.get();
  auto coordinator = std::make_unique<RecognitionSessionCoordinator>(
      DefaultCoordinatorOptions(), std::move(backend));
  TEST_CHECK(coordinator
                 ->AttachRawSurface(SurfaceOptions(1), sink,
                                    sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator->Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitUntilBlocked());
  TEST_CHECK(coordinator->state() ==
             SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(OpenAndSubmitAudio(coordinator.get(), 2));
  std::weak_ptr<RecognitionBackendClient> endpoint =
      backend_ptr->client_for_testing();

  coordinator.reset();
  TEST_CHECK(endpoint.expired());
  TEST_CHECK(lifetime_state->abort_count == 1);
  TEST_CHECK(lifetime_state->destruction_count == 1);

  sink->Release();
  TEST_CHECK(sink->WaitUntilBlockReturned());
  TEST_CHECK(sink->WaitForEventCount(4));
  const auto events = sink->events();
  TEST_CHECK(events.size() == 4);
  TEST_CHECK(AsLifecycle(events[0]) != nullptr);
  TEST_CHECK(AsLifecycle(events[0])->kind == LifecycleEventKind::kStarted);
  TEST_CHECK(AsSource(events[1]) != nullptr);
  TEST_CHECK(AsSource(events[1])->kind == SourceEventKind::kAttached);
  const CompletionEvent* surface_completion = AsCompletion(events[2]);
  const CompletionEvent* session_completion = AsCompletion(events[3]);
  TEST_CHECK(surface_completion != nullptr);
  TEST_CHECK(surface_completion->scope == EventScope::kSurface);
  TEST_CHECK(surface_completion->reason ==
             CompletionReason::kOwnerDisconnected);
  TEST_CHECK(surface_completion->success_class ==
             CompletionSuccessClass::kCancelled);
  TEST_CHECK(surface_completion->initiating_actor ==
             CompletionActor::kInternalDestruction);
  TEST_CHECK(session_completion != nullptr);
  TEST_CHECK(session_completion->scope == EventScope::kSession);
  TEST_CHECK(session_completion->reason ==
             CompletionReason::kOwnerDisconnected);
  TEST_CHECK(session_completion->initiating_actor ==
             CompletionActor::kInternalDestruction);
  RunOwnerUntilIdle();
  return true;
}

bool PendingStopDrainsAfterBackendReadiness() {
  base::Thread sink_thread("pending-stop-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(coordinator.StopAndDrain().status == SessionCommandStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kDraining);
  TEST_CHECK(backend_ptr->end_of_audio_count == 1);
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  return true;
}

bool StopAndDrainWaitsForFinalAndExplicitStop() {
  base::Thread sink_thread("stop-and-drain-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  RunOwnerUntilIdle();

  SessionCommandResult stop = coordinator.StopAndDrain();
  TEST_CHECK(stop.status == SessionCommandStatus::kAccepted);
  TEST_CHECK(stop.cutoff_session_frame == 4);
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->end_of_audio_count == 1);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kDraining);
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("done", true, 0, 4)}));
  BackendStopEvent backend_stop;
  backend_stop.reason = BackendStopReason::kEndOfAudio;
  backend_stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(backend_stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  const std::optional<TerminalJournalRecord> completion =
      coordinator.surface_completion(1);
  TEST_CHECK(completion.has_value());
  const CompletionEvent* payload = AsCompletion(completion->event);
  TEST_CHECK(payload != nullptr);
  TEST_CHECK(payload->reason == CompletionReason::kDrained);
  TEST_CHECK(payload->success_class == CompletionSuccessClass::kSucceeded);
  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kCompleted);
  return true;
}

bool CleanStopClosesOpenProvisionalWithEndOfAudioBoundary() {
  base::Thread sink_thread("end-of-audio-boundary-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("partial", false, 0, 4)}));
  RunOwnerUntilIdle();

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();

  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(sink->WaitForEventCount(8));
  const auto events = sink->events();
  size_t recognition_index = events.size();
  size_t boundary_index = events.size();
  size_t completion_index = events.size();
  for (size_t index = 0; index < events.size(); ++index) {
    if (AsRecognition(events[index])) {
      recognition_index = index;
    } else if (AsSegmentBoundary(events[index])) {
      boundary_index = index;
    } else if (AsCompletion(events[index])) {
      completion_index = index;
    }
  }
  TEST_CHECK(recognition_index < events.size());
  TEST_CHECK(boundary_index < events.size());
  TEST_CHECK(completion_index < events.size());
  TEST_CHECK(recognition_index < boundary_index);
  TEST_CHECK(boundary_index < completion_index);
  const RecognitionUpdate* recognition = AsRecognition(events[recognition_index]);
  TEST_CHECK(recognition != nullptr);
  TEST_CHECK(!recognition->is_final);
  const SegmentBoundary* boundary = AsSegmentBoundary(events[boundary_index]);
  TEST_CHECK(boundary != nullptr);
  TEST_CHECK(boundary->segment_id == recognition->segment_id);
  TEST_CHECK(boundary->last_revision == recognition->revision);
  TEST_CHECK(boundary->reason == SegmentBoundaryReason::kEndOfAudio);
  TEST_CHECK(boundary->next_session_frame == 4);
  TEST_CHECK(events[boundary_index]->envelope.source_ranges.size() == 1);
  TEST_CHECK(events[boundary_index]
                 ->envelope.source_ranges[0]
                 .first_session_frame == 0);
  TEST_CHECK(events[boundary_index]
                 ->envelope.source_ranges[0]
                 .end_session_frame == 4);
  const CompletionEvent* completion = AsCompletion(events[completion_index]);
  TEST_CHECK(completion != nullptr);
  TEST_CHECK(completion->reason == CompletionReason::kDrained);
  TEST_CHECK(completion->success_class == CompletionSuccessClass::kSucceeded);
  return true;
}

bool AbortDiscardsQueuedAudioAndEmitsTerminalPair() {
  base::Thread sink_thread("abort-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities(0)));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  TEST_CHECK(backend_ptr->submit_count == 0);

  TEST_CHECK(coordinator.Abort().status == SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(sink->WaitForEventCount(5));
  const auto events = sink->events();
  TEST_CHECK(AsSource(events[1]) != nullptr);
  TEST_CHECK(AsLifecycle(events[2]) != nullptr);
  const StreamingError* error = AsError(events[3]);
  const CompletionEvent* completion = AsCompletion(events[4]);
  TEST_CHECK(error != nullptr && error->code == ErrorCode::kAborted);
  TEST_CHECK(error->scope == ErrorScope::kRecognition);
  TEST_CHECK(completion != nullptr);
  TEST_CHECK(completion->reason == CompletionReason::kAborted);
  TEST_CHECK(completion->discarded_source_ranges.size() == 1);
  TEST_CHECK(completion->discarded_source_ranges[0].first_session_frame == 0);
  TEST_CHECK(completion->discarded_source_ranges[0].end_session_frame == 4);
  return true;
}

bool AbortBeforeStartPublishesOrderedTerminalEvents() {
  base::Thread sink_thread("abort-before-start-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());

  TEST_CHECK(coordinator.Abort().status == SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->start_count == 0);
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(sink->WaitForEventCount(5));
  const auto events = sink->events();
  TEST_CHECK(events.size() == 5);
  TEST_CHECK(AsLifecycle(events[0]) != nullptr);
  TEST_CHECK(AsLifecycle(events[0])->kind ==
             LifecycleEventKind::kAbortRequested);
  TEST_CHECK(events[0]->envelope.surface_id == 0);
  TEST_CHECK(AsError(events[1]) != nullptr);
  TEST_CHECK(AsError(events[1])->code == ErrorCode::kAborted);
  TEST_CHECK(AsError(events[1])->scope == ErrorScope::kRecognition);
  TEST_CHECK(events[1]->envelope.surface_id == 1);
  TEST_CHECK(AsCompletion(events[2]) != nullptr);
  TEST_CHECK(AsCompletion(events[2])->scope == EventScope::kSurface);
  TEST_CHECK(AsCompletion(events[2])->reason == CompletionReason::kAborted);
  TEST_CHECK(AsCompletion(events[2])->initiating_actor ==
             CompletionActor::kSessionOwner);
  TEST_CHECK(AsError(events[3]) != nullptr);
  TEST_CHECK(events[3]->envelope.surface_id == 0);
  TEST_CHECK(AsCompletion(events[4]) != nullptr);
  TEST_CHECK(AsCompletion(events[4])->scope == EventScope::kSession);
  TEST_CHECK(AsCompletion(events[4])->reason == CompletionReason::kAborted);
  return true;
}

bool AbortWhileStartingSuppressesQueuedReadiness() {
  base::Thread sink_thread("abort-while-starting-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));

  TEST_CHECK(coordinator.Abort().status == SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->start_count == 1);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(sink->WaitForEventCount(5));
  const auto events = sink->events();
  TEST_CHECK(events.size() == 5);
  TEST_CHECK(AsLifecycle(events[0]) != nullptr);
  TEST_CHECK(AsLifecycle(events[0])->kind ==
             LifecycleEventKind::kAbortRequested);
  for (const auto& event : events) {
    const LifecycleEvent* lifecycle = AsLifecycle(event);
    TEST_CHECK(!lifecycle || lifecycle->kind != LifecycleEventKind::kStarted);
  }
  TEST_CHECK(AsError(events[1]) != nullptr);
  TEST_CHECK(AsCompletion(events[2]) != nullptr);
  TEST_CHECK(AsError(events[3]) != nullptr);
  TEST_CHECK(AsCompletion(events[4]) != nullptr);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->event_count() == 5);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  return true;
}

bool SessionTerminalEventsFanOutInCanonicalOrder() {
  base::Thread first_thread("terminal-order-first-sink");
  base::Thread second_thread("terminal-order-second-sink");
  TEST_CHECK(first_thread.Start());
  TEST_CHECK(second_thread.Start());
  auto first_sink =
      std::make_shared<RecordingSink>(first_thread.task_runner());
  auto second_sink =
      std::make_shared<RecordingSink>(second_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(11), first_sink,
                                   first_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(22), second_sink,
                                   second_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(first_sink->WaitForEventCount(1));
  TEST_CHECK(second_sink->WaitForEventCount(1));

  TEST_CHECK(coordinator.Abort().status == SessionCommandStatus::kAccepted);
  TEST_CHECK(first_sink->WaitForEventCount(6));
  TEST_CHECK(second_sink->WaitForEventCount(6));
  RunOwnerUntilIdle();
  const auto first = first_sink->events();
  const auto second = second_sink->events();
  TEST_CHECK(first.size() == 6);
  TEST_CHECK(second.size() == 6);
  TEST_CHECK(first[0] == second[0]);
  TEST_CHECK(first[1] == second[1]);
  TEST_CHECK(first[4] == second[4]);
  TEST_CHECK(first[5] == second[5]);
  TEST_CHECK(AsLifecycle(first[0]) != nullptr);
  TEST_CHECK(AsLifecycle(first[0])->kind == LifecycleEventKind::kStarted);
  TEST_CHECK(AsLifecycle(first[1]) != nullptr);
  TEST_CHECK(AsLifecycle(first[1])->kind ==
             LifecycleEventKind::kAbortRequested);
  TEST_CHECK(AsError(first[2]) != nullptr);
  TEST_CHECK(AsCompletion(first[3]) != nullptr);
  TEST_CHECK(AsError(first[4]) != nullptr);
  TEST_CHECK(AsCompletion(first[5]) != nullptr);
  TEST_CHECK(AsError(second[2]) != nullptr);
  TEST_CHECK(AsCompletion(second[3]) != nullptr);
  const uint64_t first_sequences[] = {1, 2, 3, 5, 7, 8};
  const uint64_t second_sequences[] = {1, 2, 4, 6, 7, 8};
  for (size_t index = 0; index < first.size(); ++index) {
    TEST_CHECK(first[index]->envelope.session_sequence ==
               first_sequences[index]);
    TEST_CHECK(second[index]->envelope.session_sequence ==
               second_sequences[index]);
  }
  TEST_CHECK(AsCompletion(first[3])->terminal_error_event_id ==
             first[2]->envelope.event_id);
  TEST_CHECK(AsCompletion(second[3])->terminal_error_event_id ==
             second[2]->envelope.event_id);
  TEST_CHECK(AsCompletion(first[5])->terminal_error_event_id ==
             first[4]->envelope.event_id);
  TEST_CHECK(coordinator.surface_terminal_error(11)->delivery_status ==
             TerminalDeliveryStatus::kDelivered);
  TEST_CHECK(coordinator.surface_completion(11)->delivery_status ==
             TerminalDeliveryStatus::kDelivered);
  TEST_CHECK(coordinator.surface_terminal_error(22)->delivery_status ==
             TerminalDeliveryStatus::kDelivered);
  TEST_CHECK(coordinator.surface_completion(22)->delivery_status ==
             TerminalDeliveryStatus::kDelivered);
  TEST_CHECK(coordinator.session_terminal_error()->delivery_status ==
             TerminalDeliveryStatus::kDelivered);
  TEST_CHECK(coordinator.session_completion()->delivery_status ==
             TerminalDeliveryStatus::kDelivered);
  return true;
}

bool TerminalOutputDeadlineIsPerSinkAndLateReturnIsIgnored() {
  base::Thread blocked_thread("terminal-timeout-blocked-sink");
  base::Thread fast_thread("terminal-timeout-fast-sink");
  TEST_CHECK(blocked_thread.Start());
  TEST_CHECK(fast_thread.Start());
  auto blocked_sink =
      std::make_shared<RecordingSink>(blocked_thread.task_runner());
  blocked_sink->BlockOnCallback(3);
  ScopedSinkRelease release_on_return(blocked_sink.get());
  auto fast_sink = std::make_shared<RecordingSink>(fast_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.terminal_output_timeout = base::Milliseconds(10);
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(11), blocked_sink,
                                   blocked_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(22), fast_sink,
                                   fast_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(blocked_sink->WaitForEventCount(1));
  TEST_CHECK(fast_sink->WaitForEventCount(1));

  TEST_CHECK(coordinator.Abort().status == SessionCommandStatus::kAccepted);
  TEST_CHECK(blocked_sink->WaitUntilBlocked());
  TEST_CHECK(fast_sink->WaitForEventCount(6));
  RunOwnerFor(base::Milliseconds(30));
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.surface_terminal_error(11)->delivery_status ==
             TerminalDeliveryStatus::kDeliveryImpossible);
  TEST_CHECK(coordinator.surface_completion(11)->delivery_status ==
             TerminalDeliveryStatus::kDeliveryImpossible);
  TEST_CHECK(coordinator.surface_terminal_error(22)->delivery_status ==
             TerminalDeliveryStatus::kDelivered);
  TEST_CHECK(coordinator.surface_completion(22)->delivery_status ==
             TerminalDeliveryStatus::kDelivered);
  TEST_CHECK(coordinator.session_terminal_error()->delivery_status ==
             TerminalDeliveryStatus::kDelivered);
  TEST_CHECK(coordinator.session_completion()->delivery_status ==
             TerminalDeliveryStatus::kDelivered);

  blocked_sink->Release();
  TEST_CHECK(blocked_sink->WaitUntilBlockReturned());
  RunOwnerUntilIdle();
  TEST_CHECK(blocked_sink->event_count() == 3);
  TEST_CHECK(coordinator.surface_terminal_error(11)->delivery_status ==
             TerminalDeliveryStatus::kDeliveryImpossible);
  TEST_CHECK(coordinator.surface_completion(11)->delivery_status ==
             TerminalDeliveryStatus::kDeliveryImpossible);
  return true;
}

bool ContextBarrierHoldsLaterAudioUntilApplied() {
  base::Thread sink_thread("context-barrier-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  BackendCapabilities capabilities = DefaultCapabilities();
  capabilities.supports_context_updates = true;
  TEST_CHECK(backend_ptr->EmitReady(capabilities));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->submit_count == 1);

  RecognitionContextUpdate update;
  update.update_id = 7;
  TEST_CHECK(coordinator.UpdateContext(update).status ==
             BackendCommandStatus::kAccepted);
  PcmAudioFrame later = MakeAudioFrame(2, 2);
  TEST_CHECK(coordinator.SubmitAudio(&later).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(!later.samples);
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->context_update_count == 1);
  TEST_CHECK(backend_ptr->submit_count == 1);
  TEST_CHECK(backend_ptr->last_context_update.has_value());
  TEST_CHECK(backend_ptr->last_context_update->update_id == 7);

  TEST_CHECK(backend_ptr->EmitContextResult(
      {7, ContextUpdateStatus::kApplied, {}}));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->submit_count == 2);
  TEST_CHECK(backend_ptr->submitted_session_frames ==
             std::vector<SessionFrameIndex>({0, 2}));
  return true;
}

bool SourceEpochReadyCallbackWaitsForExactBackendBoundary() {
  base::Thread sink_thread("source-epoch-ready-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.source_eof_policy = SourceEofPolicy::kAwaitReconnect;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());

  std::vector<SourceEpochId> ready_epochs;
  std::optional<SessionCommandStatus> reconnect_status;
  coordinator.SetSourceEpochReadyCallback(base::BindRepeating(
      [](RecognitionSessionCoordinator* coordinator,
         std::vector<SourceEpochId>* ready_epochs,
         std::optional<SessionCommandStatus>* reconnect_status,
         SourceEpochId ending_epoch) {
        ready_epochs->push_back(ending_epoch);
        *reconnect_status =
            coordinator->ReconnectSource(ending_epoch + 1, {}).status;
      },
      base::Unretained(&coordinator), base::Unretained(&ready_epochs),
      base::Unretained(&reconnect_status)));

  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  BackendCapabilities capabilities = DefaultCapabilities(0);
  capabilities.supports_source_boundaries = true;
  TEST_CHECK(backend_ptr->EmitReady(capabilities));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  TEST_CHECK(coordinator.HandleSourceEnd(1, true, "clean TCP EOF").status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  TEST_CHECK(ready_epochs.empty());
  TEST_CHECK(backend_ptr->source_boundaries.empty());
  TEST_CHECK(!reconnect_status.has_value());

  TEST_CHECK(backend_ptr->EmitWritable(2));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->source_boundaries.size() == 1);
  TEST_CHECK(backend_ptr->source_boundaries[0].ending_epoch == 1);
  TEST_CHECK(ready_epochs == (std::vector<SourceEpochId>{1}));
  TEST_CHECK(reconnect_status == SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator.pcm_ingress_for_testing()->open_source_epoch() == 2);
  coordinator.SetSourceEpochReadyCallback({});
  return true;
}

bool ReconnectSealsOpenProvisionalSegment() {
  base::Thread sink_thread("reconnect-sink");
  base::Thread caption_thread("reconnect-caption-sink");
  TEST_CHECK(sink_thread.Start());
  TEST_CHECK(caption_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto caption_sink =
      std::make_shared<RecordingSink>(caption_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.source_eof_policy = SourceEofPolicy::kAwaitReconnect;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  CaptionTextSurfaceOptions caption_options;
  caption_options.surface_id = 2;
  caption_options.stabilizer = {0, 1024, 256};
  caption_options.output_queue = {32, 64 * 1024};
  TEST_CHECK(coordinator
                 .AttachCaptionSurface(caption_options, caption_sink,
                                       caption_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  BackendCapabilities capabilities = DefaultCapabilities();
  capabilities.supports_source_boundaries = true;
  TEST_CHECK(backend_ptr->EmitReady(capabilities));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(caption_sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("before", false, 0, 2)}));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.HandleSourceEnd(1, true, "clean EOF").status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  TEST_CHECK(!backend_ptr->source_boundaries.empty());
  TEST_CHECK(coordinator.ReconnectSource(2, {}).status ==
             SessionCommandStatus::kAccepted);

  PcmAudioFrame frame;
  frame.source_epoch = 2;
  frame.first_frame_index = 0;
  frame.frame_count = 2;
  frame.samples = std::make_shared<std::vector<int16_t>>(
      std::initializer_list<int16_t>{2, 3});
  TEST_CHECK(coordinator.SubmitAudio(&frame).status ==
             AudioSubmitStatus::kAccepted);
  RunOwnerUntilIdle();
  BackendRecognitionResult after = MakeResult("after", false, 2, 4);
  after.source_ranges[0].source_epoch = 2;
  after.source_ranges[0].first_epoch_frame = 0;
  after.source_ranges[0].end_epoch_frame = 2;
  TEST_CHECK(backend_ptr->EmitResults({std::move(after)}));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(9));
  TEST_CHECK(caption_sink->WaitForEventCount(9));
  const auto events = sink->events();
  TEST_CHECK(AsSource(events[1]) != nullptr);
  const RecognitionUpdate* before = AsRecognition(events[2]);
  TEST_CHECK(before != nullptr && before->segment_id == 1);
  bool found_source_end = false;
  std::shared_ptr<const CanonicalEvent> boundary_event;
  size_t boundary_index = events.size();
  const RecognitionUpdate* after_update = nullptr;
  size_t after_index = events.size();
  for (size_t index = 0; index < events.size(); ++index) {
    const auto& event = events[index];
    if (const SourceEvent* source = AsSource(event)) {
      found_source_end |= source->kind == SourceEventKind::kEnded;
    }
    if (AsSegmentBoundary(event)) {
      boundary_event = event;
      boundary_index = index;
    }
    if (const RecognitionUpdate* update = AsRecognition(event);
        update && update->hypotheses[0].text == "after") {
      after_update = update;
      after_index = index;
    }
  }
  TEST_CHECK(found_source_end);
  TEST_CHECK(boundary_event != nullptr);
  TEST_CHECK(boundary_event->envelope.source_ranges.size() == 1);
  TEST_CHECK(boundary_event->envelope.source_ranges[0].source_epoch == 1);
  TEST_CHECK(boundary_event->envelope.source_ranges[0].first_epoch_frame == 0);
  TEST_CHECK(boundary_event->envelope.source_ranges[0].end_epoch_frame == 2);
  TEST_CHECK(boundary_event->envelope.source_ranges[0].first_session_frame == 0);
  TEST_CHECK(boundary_event->envelope.source_ranges[0].end_session_frame == 2);
  TEST_CHECK(after_update != nullptr && after_update->segment_id == 2);
  TEST_CHECK(boundary_index < after_index);

  std::shared_ptr<const CanonicalEvent> caption_boundary_event;
  size_t caption_boundary_index = caption_sink->events().size();
  size_t after_caption_index = caption_sink->events().size();
  const auto caption_events = caption_sink->events();
  for (size_t index = 0; index < caption_events.size(); ++index) {
    if (AsSegmentBoundary(caption_events[index])) {
      caption_boundary_event = caption_events[index];
      caption_boundary_index = index;
    }
    if (const CaptionRevision* caption = AsCaption(caption_events[index]);
        caption && caption->text == "after") {
      after_caption_index = index;
    }
  }
  TEST_CHECK(caption_boundary_event != nullptr);
  TEST_CHECK(caption_boundary_event->envelope.source_ranges.size() == 1);
  TEST_CHECK(caption_boundary_event->envelope.source_ranges[0].source_epoch == 1);
  TEST_CHECK(caption_boundary_event->envelope.source_ranges[0]
                 .first_session_frame == 0);
  TEST_CHECK(caption_boundary_event->envelope.source_ranges[0]
                 .end_session_frame == 2);
  TEST_CHECK(caption_boundary_event->causal_parent != nullptr);
  TEST_CHECK(caption_boundary_event->causal_parent->envelope.kind ==
             CanonicalEventKind::kSegmentBoundary);
  TEST_CHECK(caption_boundary_event->causal_parent->envelope.source_ranges
                 .size() == 1);
  TEST_CHECK(caption_boundary_event->causal_parent->envelope.source_ranges[0]
                 .end_session_frame == 2);
  TEST_CHECK(caption_boundary_index < after_caption_index);
  return true;
}

bool ReconnectAndContextBarriersSerializeInOwnerOrder() {
  base::Thread sink_thread("reconnect-context-order-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.source_eof_policy = SourceEofPolicy::kAwaitReconnect;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  BackendCapabilities capabilities = DefaultCapabilities();
  capabilities.supports_context_updates = true;
  capabilities.supports_source_boundaries = true;
  TEST_CHECK(backend_ptr->EmitReady(capabilities));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();

  RecognitionContextUpdate update;
  update.update_id = 17;
  TEST_CHECK(coordinator.UpdateContext(update).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(backend_ptr->context_update_count == 1);
  TEST_CHECK(coordinator.HandleSourceEnd(1, true, "context-first EOF").status ==
             SessionCommandStatus::kAccepted);
  TEST_CHECK(backend_ptr->source_boundaries.empty());
  RecognitionContextUpdate overtaking_update;
  overtaking_update.update_id = 18;
  TEST_CHECK(coordinator.UpdateContext(std::move(overtaking_update)).status ==
             BackendCommandStatus::kClosed);

  TEST_CHECK(backend_ptr->EmitContextResult(
      {17, ContextUpdateStatus::kApplied, {}}));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->source_boundaries.size() == 1);
  TEST_CHECK(backend_ptr->source_boundaries[0].ending_epoch == 1);
  TEST_CHECK(backend_ptr->source_boundaries[0].next_session_frame == 2);
  TEST_CHECK(coordinator.ReconnectSource(2, {}).status ==
             SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator.pcm_ingress_for_testing()->open_source_epoch() == 2);
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(7));
  bool found_ended = false;
  bool found_waiting = false;
  bool found_discontinuity = false;
  bool found_reconnected = false;
  for (const auto& event : sink->events()) {
    const SourceEvent* source = AsSource(event);
    if (!source) {
      continue;
    }
    found_ended |= source->kind == SourceEventKind::kEnded;
    found_waiting |= source->kind == SourceEventKind::kReconnectWaiting;
    found_discontinuity |= source->kind == SourceEventKind::kDiscontinuity;
    found_reconnected |= source->kind == SourceEventKind::kReconnected;
  }
  TEST_CHECK(found_ended);
  TEST_CHECK(found_waiting);
  TEST_CHECK(found_discontinuity);
  TEST_CHECK(found_reconnected);
  return true;
}

bool AwaitReconnectFailsDuringCapabilityNegotiation() {
  base::Thread sink_thread("unsupported-reconnect-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.source_eof_policy = SourceEofPolicy::kAwaitReconnect;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendStartupFailed);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(sink->WaitForEventCount(4));
  for (const auto& event : sink->events()) {
    const LifecycleEvent* lifecycle = AsLifecycle(event);
    TEST_CHECK(!lifecycle || lifecycle->kind != LifecycleEventKind::kStarted);
  }
  return true;
}

bool SourceAbortPolicyEmitsEndedAndUsesSourceActor() {
  base::Thread sink_thread("source-abort-policy-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.source_eof_policy = SourceEofPolicy::kAbort;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));

  TEST_CHECK(coordinator.HandleSourceEnd(1, true, "fixture EOF").status ==
             SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(sink->WaitForEventCount(8));
  const auto events = sink->events();
  TEST_CHECK(AsSource(events[1]) != nullptr);
  TEST_CHECK(AsSource(events[1])->kind == SourceEventKind::kAttached);
  TEST_CHECK(AsSource(events[2]) != nullptr);
  TEST_CHECK(AsSource(events[2])->kind == SourceEventKind::kEnded);
  TEST_CHECK(AsLifecycle(events[3]) != nullptr);
  TEST_CHECK(AsLifecycle(events[3])->kind ==
             LifecycleEventKind::kAbortRequested);
  TEST_CHECK(AsError(events[4]) != nullptr);
  TEST_CHECK(AsError(events[4])->code == ErrorCode::kAborted);
  TEST_CHECK(AsCompletion(events[5]) != nullptr);
  TEST_CHECK(AsCompletion(events[5])->initiating_actor ==
             CompletionActor::kSourcePolicy);
  TEST_CHECK(AsCompletion(events[7]) != nullptr);
  TEST_CHECK(AsCompletion(events[7])->initiating_actor ==
             CompletionActor::kSourcePolicy);
  return true;
}

bool MalformedSourceDefaultPolicyAbortsWithExactDiscardedRange() {
  base::Thread sink_thread("malformed-source-abort-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities(0)));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  TEST_CHECK(backend_ptr->submit_count == 0);

  SessionCommandResult result = coordinator.HandleSourceError(
      1, ErrorCode::kMalformedPcm, "partial interleaved frame at EOF");
  TEST_CHECK(result.status == SessionCommandStatus::kAccepted);
  TEST_CHECK(result.cutoff_session_frame == 4);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(sink->WaitForEventCount(7));
  const auto events = sink->events();
  TEST_CHECK(AsSource(events[1]) != nullptr);
  TEST_CHECK(AsSource(events[1])->kind == SourceEventKind::kAttached);
  TEST_CHECK(AsSource(events[2]) != nullptr);
  TEST_CHECK(AsSource(events[2])->kind == SourceEventKind::kEnded);
  TEST_CHECK(!AsSource(events[2])->clean);
  const StreamingError* surface_error = AsError(events[3]);
  TEST_CHECK(surface_error != nullptr);
  TEST_CHECK(surface_error->scope == ErrorScope::kSource);
  TEST_CHECK(surface_error->code == ErrorCode::kMalformedPcm);
  TEST_CHECK(surface_error->source_ranges.size() == 1);
  TEST_CHECK(surface_error->source_ranges[0].first_session_frame == 0);
  TEST_CHECK(surface_error->source_ranges[0].end_session_frame == 4);
  const CompletionEvent* surface_completion = AsCompletion(events[4]);
  TEST_CHECK(surface_completion != nullptr);
  TEST_CHECK(surface_completion->reason == CompletionReason::kErrorTerminated);
  TEST_CHECK(surface_completion->initiating_actor ==
             CompletionActor::kSourcePolicy);
  TEST_CHECK(surface_completion->discarded_source_ranges.size() == 1);
  TEST_CHECK(surface_completion->discarded_source_ranges[0].end_session_frame ==
             4);
  TEST_CHECK(AsError(events[5]) != nullptr);
  TEST_CHECK(AsError(events[5])->code == ErrorCode::kMalformedPcm);
  TEST_CHECK(AsCompletion(events[6]) != nullptr);
  TEST_CHECK(AsCompletion(events[6])->scope == EventScope::kSession);
  return true;
}

bool ImmediateSourceErrorDiscardsQueuedPcmAndReconnects() {
  base::Thread sink_thread("immediate-source-error-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.source_error_policy = SourceErrorPolicy::kEndEpochImmediately;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  BackendCapabilities capabilities = DefaultCapabilities(0);
  capabilities.supports_source_boundaries = true;
  TEST_CHECK(backend_ptr->EmitReady(capabilities));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  TEST_CHECK(backend_ptr->submit_count == 0);

  SessionCommandResult result = coordinator.HandleSourceError(
      1, ErrorCode::kMalformedPcm, "invalid PCM frame");
  TEST_CHECK(result.status == SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(backend_ptr->source_boundaries.size() == 1);
  TEST_CHECK(backend_ptr->source_boundaries[0].reason ==
             SourceBoundaryReason::kSourceError);
  TEST_CHECK(coordinator.ReconnectSource(2, {}).status ==
             SessionCommandStatus::kPending);
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.ReconnectSource(2, {}).status ==
             SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator.pcm_ingress_for_testing()->open_source_epoch() == 2);
  TEST_CHECK(backend_ptr->abort_count == 0);
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(7));

  const StreamingError* source_error = nullptr;
  bool found_ended = false;
  bool found_waiting = false;
  bool found_discontinuity = false;
  bool found_reconnected = false;
  for (const auto& event : sink->events()) {
    if (const SourceEvent* source = AsSource(event)) {
      found_ended |= source->kind == SourceEventKind::kEnded;
      found_waiting |= source->kind == SourceEventKind::kReconnectWaiting;
      found_discontinuity |= source->kind == SourceEventKind::kDiscontinuity;
      found_reconnected |= source->kind == SourceEventKind::kReconnected;
    }
    if (const StreamingError* error = AsError(event);
        error && error->scope == ErrorScope::kSource) {
      source_error = error;
    }
  }
  TEST_CHECK(found_ended && found_waiting && found_discontinuity &&
             found_reconnected);
  TEST_CHECK(source_error != nullptr);
  TEST_CHECK(source_error->code == ErrorCode::kMalformedPcm);
  TEST_CHECK(source_error->source_ranges.size() == 1);
  TEST_CHECK(source_error->source_ranges[0].first_session_frame == 0);
  TEST_CHECK(source_error->source_ranges[0].end_session_frame == 4);
  TEST_CHECK(!coordinator.surface_completion(1).has_value());
  return true;
}

bool DrainThenReconnectSourceErrorPreservesAcceptedAudio() {
  base::Thread sink_thread("draining-source-error-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.source_error_policy = SourceErrorPolicy::kDrainThenAwaitReconnect;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  BackendCapabilities capabilities = DefaultCapabilities(0);
  capabilities.supports_source_boundaries = true;
  TEST_CHECK(backend_ptr->EmitReady(capabilities));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  TEST_CHECK(backend_ptr->submit_count == 0);

  TEST_CHECK(coordinator
                 .HandleSourceError(1, ErrorCode::kSourceIoFailed,
                                    "fixture read failed")
                 .status == SessionCommandStatus::kAccepted);
  TEST_CHECK(backend_ptr->source_boundaries.empty());
  TEST_CHECK(coordinator.ReconnectSource(2, {}).status ==
             SessionCommandStatus::kPending);
  TEST_CHECK(backend_ptr->EmitWritable(64));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->submit_count == 1);
  TEST_CHECK(backend_ptr->submitted_session_frames ==
             std::vector<SessionFrameIndex>({0}));
  TEST_CHECK(backend_ptr->submitted_frame_counts ==
             std::vector<uint64_t>({4}));
  TEST_CHECK(backend_ptr->source_boundaries.size() == 1);
  TEST_CHECK(backend_ptr->source_boundaries[0].reason ==
             SourceBoundaryReason::kSourceError);
  TEST_CHECK(coordinator.ReconnectSource(2, {}).status ==
             SessionCommandStatus::kAccepted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(7));
  const StreamingError* source_error = nullptr;
  for (const auto& event : sink->events()) {
    if (const StreamingError* error = AsError(event);
        error && error->scope == ErrorScope::kSource) {
      source_error = error;
    }
  }
  TEST_CHECK(source_error != nullptr);
  TEST_CHECK(source_error->code == ErrorCode::kSourceIoFailed);
  TEST_CHECK(source_error->source_ranges.empty());
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  return true;
}

bool ProgrammaticMalformedSubmitAppliesDefaultAbortPolicy() {
  base::Thread sink_thread("programmatic-malformed-source-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities(0)));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));

  PcmAudioFrame malformed = MakeAudioFrame(4, 1);
  malformed.frame_count = 2;
  const auto caller_samples = malformed.samples;
  IngressAcceptResult result = coordinator.SubmitAudio(&malformed);
  TEST_CHECK(result.status == AudioSubmitStatus::kInvalid);
  TEST_CHECK(malformed.samples == caller_samples);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(sink->WaitForEventCount(7));

  const std::optional<TerminalJournalRecord> error =
      coordinator.surface_terminal_error(1);
  const std::optional<TerminalJournalRecord> completion =
      coordinator.surface_completion(1);
  TEST_CHECK(error.has_value() && completion.has_value());
  TEST_CHECK(AsError(error->event) != nullptr);
  TEST_CHECK(AsError(error->event)->scope == ErrorScope::kSource);
  TEST_CHECK(AsError(error->event)->code == ErrorCode::kMalformedPcm);
  const CompletionEvent* payload = AsCompletion(completion->event);
  TEST_CHECK(payload != nullptr);
  TEST_CHECK(payload->accepted_source_ranges.size() == 1);
  TEST_CHECK(payload->accepted_source_ranges[0].first_session_frame == 0);
  TEST_CHECK(payload->accepted_source_ranges[0].end_session_frame == 4);
  TEST_CHECK(payload->discarded_source_ranges.size() == 1);
  TEST_CHECK(payload->discarded_source_ranges[0].first_session_frame == 0);
  TEST_CHECK(payload->discarded_source_ranges[0].end_session_frame == 4);
  TEST_CHECK(!payload->all_accepted_audio_submitted);
  TEST_CHECK(payload->source_error_policy == SourceErrorPolicy::kAbortSession);
  return true;
}

bool CleanEofWaitsForExactBlockedRetryThenDrains() {
  base::Thread sink_thread("pending-eof-exact-retry-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.max_queued_audio_frames = 4;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities(0)));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));

  PcmAudioFrame blocked = MakeAudioFrame(4, 1);
  const auto blocked_samples = blocked.samples;
  TEST_CHECK(coordinator.SubmitAudio(&blocked).status ==
             AudioSubmitStatus::kBackpressured);
  TEST_CHECK(blocked.samples == blocked_samples);
  TEST_CHECK(coordinator.HandleSourceEnd(1, true, "clean fixture EOF").status ==
             SessionCommandStatus::kPending);
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(backend_ptr->end_of_audio_count == 0);
  for (const auto& event : sink->events()) {
    const SourceEvent* source = AsSource(event);
    TEST_CHECK(!source || source->kind != SourceEventKind::kEnded);
  }

  TEST_CHECK(backend_ptr->EmitWritable(4));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->submit_count == 1);
  TEST_CHECK(coordinator.SubmitAudio(&blocked).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(!blocked.samples);
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kDraining);
  TEST_CHECK(backend_ptr->end_of_audio_count == 0);

  TEST_CHECK(backend_ptr->EmitWritable(1));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->submit_count == 2);
  TEST_CHECK(backend_ptr->submitted_session_frames ==
             std::vector<SessionFrameIndex>({0, 4}));
  TEST_CHECK(backend_ptr->end_of_audio_count == 1);
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(sink->WaitForEventCount(8));
  size_t ended_count = 0;
  for (const auto& event : sink->events()) {
    const SourceEvent* source = AsSource(event);
    if (source && source->kind == SourceEventKind::kEnded) {
      ++ended_count;
      TEST_CHECK(source->session_frame_boundary == 5);
    }
  }
  TEST_CHECK(ended_count == 1);
  return true;
}

bool StopAndDrainClosesAtAcceptedCutoffWithBlockedRetry() {
  base::Thread sink_thread("blocked-stop-and-drain-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.max_queued_audio_frames = 4;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities(0)));
  RunOwnerUntilIdle();
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  PcmAudioFrame blocked = MakeAudioFrame(4, 1);
  const auto blocked_samples = blocked.samples;
  TEST_CHECK(coordinator.SubmitAudio(&blocked).status ==
             AudioSubmitStatus::kBackpressured);

  const SessionCommandResult stopped = coordinator.StopAndDrain();
  TEST_CHECK(stopped.status == SessionCommandStatus::kAccepted);
  TEST_CHECK(stopped.cutoff_session_frame == 4);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kDraining);
  TEST_CHECK(blocked.samples == blocked_samples);
  TEST_CHECK(coordinator.SubmitAudio(&blocked).status ==
             AudioSubmitStatus::kClosed);
  TEST_CHECK(blocked.samples == blocked_samples);
  TEST_CHECK(backend_ptr->end_of_audio_count == 0);

  TEST_CHECK(backend_ptr->EmitWritable(4));
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->submit_count == 1);
  TEST_CHECK(backend_ptr->submitted_session_frames ==
             std::vector<SessionFrameIndex>({0}));
  TEST_CHECK(backend_ptr->end_of_audio_count == 1);
  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 0);
  const CompletionEvent* completion =
      AsCompletion(coordinator.surface_completion(1)->event);
  TEST_CHECK(completion != nullptr);
  TEST_CHECK(completion->accepted_source_ranges.size() == 1);
  TEST_CHECK(completion->accepted_source_ranges[0].end_session_frame == 4);
  TEST_CHECK(completion->discarded_source_ranges.empty());
  TEST_CHECK(completion->all_accepted_audio_submitted);
  return true;
}

bool UnresolvedContextBarrierUsesBackendStallDeadlineDuringDrain() {
  base::Thread sink_thread("context-barrier-drain-timeout-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.backend_stall_timeout = base::Milliseconds(10);
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  BackendCapabilities capabilities = DefaultCapabilities();
  capabilities.supports_context_updates = true;
  TEST_CHECK(backend_ptr->EmitReady(capabilities));
  RunOwnerUntilIdle();
  backend_ptr->on_abort = base::BindRepeating([](FakeBackend* backend) {
    BackendStopEvent stop;
    stop.reason = BackendStopReason::kAborted;
    stop.endpoint_reason = BackendEndpointReason::kNone;
    backend->EmitStopped(stop);
  }, backend_ptr);

  RecognitionContextUpdate update;
  update.update_id = 1;
  TEST_CHECK(coordinator.UpdateContext(std::move(update)).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(backend_ptr->last_context_update.has_value());
  RunOwnerFor(base::Milliseconds(30));
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kAcceptingAudio);
  TEST_CHECK(!coordinator.backend_failure().has_value());
  TEST_CHECK(backend_ptr->abort_count == 0);

  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kDraining);
  TEST_CHECK(backend_ptr->end_of_audio_count == 0);

  RunOwnerFor(base::Milliseconds(30));
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(backend_ptr->end_of_audio_count == 0);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendStallTimeout);
  const CompletionEvent* completion =
      AsCompletion(coordinator.surface_completion(1)->event);
  TEST_CHECK(completion != nullptr);
  TEST_CHECK(completion->reason == CompletionReason::kTimeout);
  TEST_CHECK(completion->timeout_kind == TimeoutKind::kBackendStall);
  TEST_CHECK(completion->initiating_actor == CompletionActor::kTimeoutPolicy);
  const auto surface_completion = coordinator.surface_completion(1);
  const auto session_completion = coordinator.session_completion();
  TEST_CHECK(surface_completion.has_value());
  TEST_CHECK(session_completion.has_value());

  ContextUpdateResult late_result;
  late_result.update_id = 1;
  late_result.status = ContextUpdateStatus::kApplied;
  TEST_CHECK(backend_ptr->EmitContextResult(std::move(late_result)));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(coordinator.surface_completion(1)->event ==
             surface_completion->event);
  TEST_CHECK(coordinator.session_completion()->event ==
             session_completion->event);
  return true;
}

bool SourceErrorAbandonsBlockedExternalRange() {
  base::Thread sink_thread("source-error-external-drop-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.max_queued_audio_frames = 4;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities(0)));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 4));
  PcmAudioFrame blocked = MakeAudioFrame(4, 1);
  const auto blocked_samples = blocked.samples;
  TEST_CHECK(coordinator.SubmitAudio(&blocked).status ==
             AudioSubmitStatus::kBackpressured);

  TEST_CHECK(coordinator
                 .HandleSourceError(1, ErrorCode::kSourceIoFailed,
                                    "source failed with one blocked frame")
                 .status == SessionCommandStatus::kAccepted);
  TEST_CHECK(blocked.samples == blocked_samples);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(sink->WaitForEventCount(7));

  const SourceEvent* ended = nullptr;
  for (const auto& event : sink->events()) {
    const SourceEvent* source = AsSource(event);
    if (source && source->kind == SourceEventKind::kEnded) {
      ended = source;
    }
  }
  TEST_CHECK(ended != nullptr);
  TEST_CHECK(ended->externally_discarded_range.has_value());
  TEST_CHECK(ended->externally_discarded_range->source_epoch == 1);
  TEST_CHECK(ended->externally_discarded_range->first_epoch_frame == 4);
  TEST_CHECK(ended->externally_discarded_range->end_epoch_frame == 5);
  const CompletionEvent* completion =
      AsCompletion(coordinator.surface_completion(1)->event);
  TEST_CHECK(completion != nullptr);
  TEST_CHECK(completion->accepted_source_ranges.size() == 1);
  TEST_CHECK(completion->accepted_source_ranges[0].end_session_frame == 4);
  TEST_CHECK(completion->discarded_source_ranges.size() == 1);
  TEST_CHECK(completion->discarded_source_ranges[0].end_session_frame == 4);
  return true;
}

bool DiscardHistorySurvivesReconnectAndAccumulates() {
  base::Thread sink_thread("cumulative-source-history-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.source_error_policy = SourceErrorPolicy::kEndEpochImmediately;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  BackendCapabilities capabilities = DefaultCapabilities(0);
  capabilities.supports_source_boundaries = true;
  TEST_CHECK(backend_ptr->EmitReady(capabilities));
  RunOwnerUntilIdle();
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  TEST_CHECK(coordinator
                 .HandleSourceError(1, ErrorCode::kMalformedPcm,
                                    "epoch one was malformed")
                 .status == SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator.ReconnectSource(2, {}).status ==
             SessionCommandStatus::kPending);
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.ReconnectSource(2, {}).status ==
             SessionCommandStatus::kAccepted);

  PcmAudioFrame second;
  second.source_epoch = 2;
  second.first_frame_index = 0;
  second.frame_count = 3;
  second.samples = std::make_shared<std::vector<int16_t>>(
      std::initializer_list<int16_t>{2, 3, 4});
  TEST_CHECK(coordinator.SubmitAudio(&second).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(coordinator.Abort().status == SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);

  const CompletionEvent* completion =
      AsCompletion(coordinator.surface_completion(1)->event);
  TEST_CHECK(completion != nullptr);
  TEST_CHECK(completion->source_error_policy ==
             SourceErrorPolicy::kEndEpochImmediately);
  TEST_CHECK(completion->accepted_source_ranges.size() == 2);
  TEST_CHECK(completion->accepted_source_ranges[0].source_epoch == 1);
  TEST_CHECK(completion->accepted_source_ranges[0].first_session_frame == 0);
  TEST_CHECK(completion->accepted_source_ranges[0].end_session_frame == 2);
  TEST_CHECK(completion->accepted_source_ranges[1].source_epoch == 2);
  TEST_CHECK(completion->accepted_source_ranges[1].first_session_frame == 2);
  TEST_CHECK(completion->accepted_source_ranges[1].end_session_frame == 5);
  TEST_CHECK(completion->discarded_source_ranges.size() == 2);
  TEST_CHECK(completion->discarded_source_ranges[0].end_session_frame == 2);
  TEST_CHECK(completion->discarded_source_ranges[1].first_session_frame == 2);
  TEST_CHECK(completion->discarded_source_ranges[1].end_session_frame == 5);
  TEST_CHECK(!completion->all_accepted_audio_submitted);
  return true;
}

bool BackendCreditStallIsCanonicalTimeout() {
  base::Thread sink_thread("backend-credit-stall-timeout-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.backend_stall_timeout = base::Milliseconds(10);
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities(0)));
  RunOwnerUntilIdle();
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerFor(base::Milliseconds(30));
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);

  const std::optional<TerminalJournalRecord> error =
      coordinator.surface_terminal_error(1);
  const std::optional<TerminalJournalRecord> completion =
      coordinator.surface_completion(1);
  TEST_CHECK(error.has_value() && completion.has_value());
  TEST_CHECK(AsError(error->event) != nullptr);
  TEST_CHECK(AsError(error->event)->scope == ErrorScope::kBackend);
  TEST_CHECK(AsError(error->event)->code ==
             ErrorCode::kBackendStallTimeout);
  const CompletionEvent* payload = AsCompletion(completion->event);
  TEST_CHECK(payload != nullptr);
  TEST_CHECK(payload->reason == CompletionReason::kTimeout);
  TEST_CHECK(payload->timeout_kind == TimeoutKind::kBackendStall);
  TEST_CHECK(payload->initiating_actor == CompletionActor::kTimeoutPolicy);
  TEST_CHECK(payload->success_class == CompletionSuccessClass::kFailed);
  TEST_CHECK(payload->accepted_source_ranges.size() == 1);
  TEST_CHECK(payload->discarded_source_ranges.size() == 1);
  TEST_CHECK(!payload->all_accepted_audio_submitted);
  return true;
}

bool ReconnectTimeoutStopAndDrainUsesTimeoutActor() {
  base::Thread sink_thread("reconnect-timeout-drain-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.source_eof_policy = SourceEofPolicy::kAwaitReconnect;
  options.reconnect_timeout_action = ReconnectTimeoutAction::kStopAndDrain;
  options.reconnect_timeout = base::Milliseconds(10);
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  BackendCapabilities capabilities = DefaultCapabilities();
  capabilities.supports_source_boundaries = true;
  TEST_CHECK(backend_ptr->EmitReady(capabilities));
  RunOwnerUntilIdle();
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.HandleSourceEnd(1, true, "await replacement").status ==
             SessionCommandStatus::kAccepted);
  RunOwnerFor(base::Milliseconds(30));
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kDraining);
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(backend_ptr->end_of_audio_count == 1);
  TEST_CHECK(sink->WaitForEventCount(8));
  bool found_timeout_error = false;
  for (const auto& event : sink->events()) {
    const StreamingError* error = AsError(event);
    if (error && error->code == ErrorCode::kReconnectTimeout) {
      found_timeout_error = true;
      TEST_CHECK(!error->terminates_surface);
      TEST_CHECK(!error->terminates_session);
    }
  }
  TEST_CHECK(found_timeout_error);

  BackendStopEvent stop;
  stop.reason = BackendStopReason::kEndOfAudio;
  stop.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(backend_ptr->EmitStopped(stop));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  const CompletionEvent* completion =
      AsCompletion(coordinator.surface_completion(1)->event);
  TEST_CHECK(completion != nullptr);
  TEST_CHECK(completion->reason == CompletionReason::kDrained);
  TEST_CHECK(completion->initiating_actor == CompletionActor::kTimeoutPolicy);
  return true;
}

bool ReconnectTimeoutAbortIsCanonicalTimeout() {
  base::Thread sink_thread("reconnect-timeout-abort-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.source_eof_policy = SourceEofPolicy::kAwaitReconnect;
  options.reconnect_timeout_action = ReconnectTimeoutAction::kAbort;
  options.reconnect_timeout = base::Milliseconds(10);
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  BackendCapabilities capabilities = DefaultCapabilities();
  capabilities.supports_source_boundaries = true;
  TEST_CHECK(backend_ptr->EmitReady(capabilities));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.OpenSourceEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(coordinator.HandleSourceEnd(1, true, "await replacement").status ==
             SessionCommandStatus::kAccepted);
  RunOwnerFor(base::Milliseconds(30));
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);
  const std::optional<TerminalJournalRecord> error =
      coordinator.surface_terminal_error(1);
  const std::optional<TerminalJournalRecord> completion =
      coordinator.surface_completion(1);
  TEST_CHECK(error.has_value() && completion.has_value());
  TEST_CHECK(AsError(error->event) != nullptr);
  TEST_CHECK(AsError(error->event)->scope == ErrorScope::kSource);
  TEST_CHECK(AsError(error->event)->code == ErrorCode::kReconnectTimeout);
  const CompletionEvent* payload = AsCompletion(completion->event);
  TEST_CHECK(payload != nullptr);
  TEST_CHECK(payload->reason == CompletionReason::kTimeout);
  TEST_CHECK(payload->timeout_kind == TimeoutKind::kReconnect);
  TEST_CHECK(payload->initiating_actor == CompletionActor::kTimeoutPolicy);
  TEST_CHECK(payload->success_class == CompletionSuccessClass::kFailed);
  return true;
}

bool SourceAdapterStartupFailurePreventsBackendStart() {
  base::Thread sink_thread("source-adapter-startup-failure-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .FailSourceAdapterStartup("raw PCM fixture could not open")
                 .status == SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->start_count == 0);
  TEST_CHECK(backend_ptr->abort_count == 0);
  TEST_CHECK(sink->WaitForEventCount(4));
  for (const auto& event : sink->events()) {
    const LifecycleEvent* lifecycle = AsLifecycle(event);
    TEST_CHECK(!lifecycle || lifecycle->kind != LifecycleEventKind::kStarted);
  }
  const std::optional<TerminalJournalRecord> error =
      coordinator.surface_terminal_error(1);
  const std::optional<TerminalJournalRecord> completion =
      coordinator.surface_completion(1);
  TEST_CHECK(error.has_value() && completion.has_value());
  TEST_CHECK(AsError(error->event) != nullptr);
  TEST_CHECK(AsError(error->event)->scope == ErrorScope::kSource);
  TEST_CHECK(AsError(error->event)->code ==
             ErrorCode::kSourceAdapterStartupFailed);
  TEST_CHECK(AsCompletion(completion->event) != nullptr);
  TEST_CHECK(AsCompletion(completion->event)->initiating_actor ==
             CompletionActor::kSourcePolicy);
  return true;
}

bool SourceReadyCallbackFailurePreventsStartedEvent() {
  base::Thread sink_thread("source-ready-callback-failure-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 .SetSourceReadyCallback(base::BindOnce([] {
                   return BackendCommandResult{
                       BackendCommandStatus::kProtocolError,
                       "raw PCM fixture could not open its source epoch"};
                 }))
                 .status == BackendCommandStatus::kAccepted);
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->start_count == 1);
  TEST_CHECK(backend_ptr->abort_count == 1);
  TEST_CHECK(sink->WaitForEventCount(4));
  for (const auto& event : sink->events()) {
    const LifecycleEvent* lifecycle = AsLifecycle(event);
    TEST_CHECK(!lifecycle || lifecycle->kind != LifecycleEventKind::kStarted);
  }
  const std::optional<TerminalJournalRecord> error =
      coordinator.surface_terminal_error(1);
  const std::optional<TerminalJournalRecord> completion =
      coordinator.surface_completion(1);
  TEST_CHECK(error.has_value() && completion.has_value());
  TEST_CHECK(AsError(error->event) != nullptr);
  TEST_CHECK(AsError(error->event)->scope == ErrorScope::kSource);
  TEST_CHECK(AsError(error->event)->code ==
             ErrorCode::kSourceAdapterStartupFailed);
  TEST_CHECK(AsCompletion(completion->event) != nullptr);
  TEST_CHECK(AsCompletion(completion->event)->initiating_actor ==
             CompletionActor::kSourcePolicy);
  return true;
}

bool SourceReadyCallbackMayDestroyCoordinator() {
  base::Thread sink_thread("source-ready-destruction-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto lifetime_state = std::make_shared<FakeBackendLifetimeState>();
  auto backend = std::make_unique<FakeBackend>(lifetime_state);
  FakeBackend* backend_ptr = backend.get();
  auto coordinator = std::make_unique<RecognitionSessionCoordinator>(
      DefaultCoordinatorOptions(), std::move(backend));
  TEST_CHECK(coordinator
                 ->AttachRawSurface(SurfaceOptions(1), sink,
                                    sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator
                 ->SetSourceReadyCallback(base::BindOnce(
                     [](std::unique_ptr<RecognitionSessionCoordinator>* owner) {
                       owner->reset();
                       return BackendCommandResult{
                           BackendCommandStatus::kAccepted, {}};
                     },
                     &coordinator))
                 .status == BackendCommandStatus::kAccepted);
  TEST_CHECK(coordinator->Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(!coordinator);
  TEST_CHECK(lifetime_state->destruction_count == 1);
  return true;
}

bool RuntimeSourceAdapterFailureBetweenEpochsIsTerminal() {
  base::Thread sink_thread("source-adapter-runtime-failure-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.source_eof_policy = SourceEofPolicy::kAwaitReconnect;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  BackendCapabilities capabilities = DefaultCapabilities();
  capabilities.supports_source_boundaries = true;
  TEST_CHECK(backend_ptr->EmitReady(capabilities));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.OpenSourceEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(coordinator.HandleSourceEnd(1, true, "peer disconnected").status ==
             SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator
                 .FailSourceAdapterRuntime(
                     ErrorCode::kSourceIoFailed,
                     "TCP listener failed while waiting for a replacement peer")
                 .status == SessionCommandStatus::kAccepted);
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);
  const std::optional<TerminalJournalRecord> error =
      coordinator.surface_terminal_error(1);
  const std::optional<TerminalJournalRecord> completion =
      coordinator.surface_completion(1);
  TEST_CHECK(error.has_value() && completion.has_value());
  TEST_CHECK(AsError(error->event) != nullptr);
  TEST_CHECK(AsError(error->event)->scope == ErrorScope::kSource);
  TEST_CHECK(AsError(error->event)->code == ErrorCode::kSourceIoFailed);
  TEST_CHECK(AsCompletion(completion->event) != nullptr);
  TEST_CHECK(AsCompletion(completion->event)->reason ==
             CompletionReason::kErrorTerminated);
  TEST_CHECK(AsCompletion(completion->event)->initiating_actor ==
             CompletionActor::kSourcePolicy);
  return true;
}

bool SourceErrorPolicyValidationAndCapabilitiesAreExplicit() {
  {
    SessionCoordinatorOptions options = DefaultCoordinatorOptions();
    options.source_error_policy = static_cast<SourceErrorPolicy>(255);
    RecognitionSessionCoordinator coordinator(
        std::move(options), std::make_unique<FakeBackend>());
    TEST_CHECK(!coordinator.configuration_validation().ok());
  }

  base::Thread sink_thread("source-error-capability-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.source_error_policy = SourceErrorPolicy::kEndEpochImmediately;
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(coordinator.backend_failure().has_value());
  TEST_CHECK(coordinator.backend_failure()->code ==
             ErrorCode::kBackendStartupFailed);
  TEST_CHECK(backend_ptr->abort_count == 1);
  return true;
}

bool FinalWithoutStopTimesOut() {
  base::Thread sink_thread("finalization-timeout-sink");
  TEST_CHECK(sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  FakeBackend* backend_ptr = backend.get();
  SessionCoordinatorOptions options = DefaultCoordinatorOptions();
  options.finalization_timeout = base::Milliseconds(10);
  RecognitionSessionCoordinator coordinator(std::move(options),
                                               std::move(backend));
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(backend_ptr->EmitReady(DefaultCapabilities()));
  RunOwnerUntilIdle();
  TEST_CHECK(sink->WaitForEventCount(1));
  TEST_CHECK(OpenAndSubmitAudio(&coordinator, 2));
  RunOwnerUntilIdle();
  TEST_CHECK(coordinator.StopAndDrain().status ==
             SessionCommandStatus::kAccepted);
  RunOwnerUntilIdle();
  TEST_CHECK(backend_ptr->EmitResults({MakeResult("final", true, 0, 2)}));
  RunOwnerFor(base::Milliseconds(30));
  TEST_CHECK(coordinator.state() == SessionCoordinatorState::kCompleted);
  TEST_CHECK(backend_ptr->abort_count == 1);
  const std::optional<TerminalJournalRecord> error =
      coordinator.surface_terminal_error(1);
  const std::optional<TerminalJournalRecord> completion =
      coordinator.surface_completion(1);
  TEST_CHECK(error.has_value() && completion.has_value());
  TEST_CHECK(AsError(error->event)->code == ErrorCode::kFinalizationTimeout);
  TEST_CHECK(AsCompletion(completion->event)->timeout_kind ==
             TimeoutKind::kFinalization);
  return true;
}

bool RejectsIncompatibleOrLateSurfaceConfiguration() {
  base::Thread sink_thread("configuration-sink");
  base::Thread second_sink_thread("configuration-second-sink");
  TEST_CHECK(sink_thread.Start());
  TEST_CHECK(second_sink_thread.Start());
  auto sink = std::make_shared<RecordingSink>(sink_thread.task_runner());
  auto second_sink =
      std::make_shared<RecordingSink>(second_sink_thread.task_runner());
  auto backend = std::make_unique<FakeBackend>();
  RecognitionSessionCoordinator coordinator(DefaultCoordinatorOptions(),
                                               std::move(backend));
  RawTextSurfaceOptions noncontinuous = SurfaceOptions(1);
  noncontinuous.continuous = false;
  TEST_CHECK(coordinator
                 .AttachRawSurface(noncontinuous, sink,
                                   sink_thread.task_runner())
                 .status == TypeValidationStatus::kUnsupported);
  RawTextSurfaceOptions independent = SurfaceOptions(1);
  independent.requires_independent_stop_and_drain = true;
  TEST_CHECK(coordinator
                 .AttachRawSurface(independent, sink,
                                   sink_thread.task_runner())
                 .status == TypeValidationStatus::kUnsupported);
  TEST_CHECK(coordinator
                 .AttachRawSurface(SurfaceOptions(1), sink,
                                   sink_thread.task_runner())
                 .ok());
  TEST_CHECK(!coordinator
                  .AttachRawSurface(SurfaceOptions(1), second_sink,
                                    second_sink_thread.task_runner())
                  .ok());
  TEST_CHECK(!coordinator
                  .AttachRawSurface(SurfaceOptions(2), second_sink,
                                    sink_thread.task_runner())
                  .ok());
  TEST_CHECK(!coordinator
                  .AttachRawSurface(SurfaceOptions(2), sink,
                                    second_sink_thread.task_runner())
                  .ok());
  TEST_CHECK(coordinator.Start().status == BackendStartStatus::kPending);
  TEST_CHECK(!coordinator
                  .AttachRawSurface(SurfaceOptions(3), second_sink,
                                    second_sink_thread.task_runner())
                  .ok());
  return true;
}

using TestFunction = bool (*)();

struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"BackendCallbacksArePostedAndStaleTokensAreIgnored",
       &BackendCallbacksArePostedAndStaleTokensAreIgnored},
      {"FanoutPreservesCanonicalAndPerSurfaceOrder",
       &FanoutPreservesCanonicalAndPerSurfaceOrder},
      {"ValidMultiResultCallbackUsesBackendOrder",
       &ValidMultiResultCallbackUsesBackendOrder},
      {"MalformedResultCallbackRejectsEveryMemberAtomically",
       &MalformedResultCallbackRejectsEveryMemberAtomically},
      {"SealedResultTimingCannotOverlapAcrossCallbacks",
       &SealedResultTimingCannotOverlapAcrossCallbacks},
      {"SlowSurfaceOverflowsLocallyWithoutBlockingAnotherSurface",
       &SlowSurfaceOverflowsLocallyWithoutBlockingAnotherSurface},
      {"SharedLifecycleFanoutContinuesPastOverflowedFirstSurface",
       &SharedLifecycleFanoutContinuesPastOverflowedFirstSurface},
      {"OneFailedSinkDoesNotTerminateSharedRecognition",
       &OneFailedSinkDoesNotTerminateSharedRecognition},
      {"OutputDeadlineIsTypedAndSurfaceLocal",
       &OutputDeadlineIsTypedAndSurfaceLocal},
      {"CaptionLimitCompletesOnlyCaptionSurface",
       &CaptionLimitCompletesOnlyCaptionSurface},
      {"CaptionRevisionUsesCoordinatorCanonicalIdentity",
       &CaptionRevisionUsesCoordinatorCanonicalIdentity},
      {"RawCaptionAndTranslatedSurfacesStreamIndependently",
       &RawCaptionAndTranslatedSurfacesStreamIndependently},
      {"TranslationEnableControlIsSurfaceLocalAndLifecycleBounded",
       &TranslationEnableControlIsSurfaceLocalAndLifecycleBounded},
      {"UpdateTranslationTargetCreatesOrderedGenerationBarrier",
       &UpdateTranslationTargetCreatesOrderedGenerationBarrier},
      {"TranslationFailureCompletesOnlyTranslatedSurface",
       &TranslationFailureCompletesOnlyTranslatedSurface},
      {"SessionCompletionWaitsForAcceptedFinalTranslation",
       &SessionCompletionWaitsForAcceptedFinalTranslation},
      {"FinalTranslationDrainFailureUsesExactErrorOnce",
       &FinalTranslationDrainFailureUsesExactErrorOnce},
      {"FullOutputQueueStillDeliversFinalTranslationFailurePair",
       &FullOutputQueueStillDeliversFinalTranslationFailurePair},
      {"MultipleFinalTranslationFailuresUseFirstAuthority",
       &MultipleFinalTranslationFailuresUseFirstAuthority},
      {"SourceLanguageBarrierRejectsQueuedOldInterimCallback",
       &SourceLanguageBarrierRejectsQueuedOldInterimCallback},
      {"LanguageCandidatesDoNotInterruptTranslationBeforeAppliedSwitch",
       &LanguageCandidatesDoNotInterruptTranslationBeforeAppliedSwitch},
      {"AbortCancelsFinalTranslationWithoutWaiting",
       &AbortCancelsFinalTranslationWithoutWaiting},
      {"SurfaceDetachCancelsOnlyDetachedTranslation",
       &SurfaceDetachCancelsOnlyDetachedTranslation},
      {"SurfaceStopAndDrainRejectsSharedStreamWithoutSideEffects",
       &SurfaceStopAndDrainRejectsSharedStreamWithoutSideEffects},
      {"OnlyCaptionLimitUsesStopAndDrainWhenTerminalPathRemains",
       &OnlyCaptionLimitUsesStopAndDrainWhenTerminalPathRemains},
      {"OnlySurfaceOverflowUsesStopAndDrainWhenTerminalPathRemains",
       &OnlySurfaceOverflowUsesStopAndDrainWhenTerminalPathRemains},
      {"BackendCallbackMailboxOverflowIsBoundedAndObservable",
       &BackendCallbackMailboxOverflowIsBoundedAndObservable},
      {"TerminalBackendCallbackUsesReservedMailboxSlot",
       &TerminalBackendCallbackUsesReservedMailboxSlot},
      {"NormalCallbackOverflowCannotBeMaskedByTerminalCallback",
       &NormalCallbackOverflowCannotBeMaskedByTerminalCallback},
      {"OversizedTerminalBackendCallbackReportsOverflow",
       &OversizedTerminalBackendCallbackReportsOverflow},
      {"BackendCallbackByteLimitRejectsOversizedResult",
       &BackendCallbackByteLimitRejectsOversizedResult},
      {"SurfaceByteLimitFailsOnlyThatSurface",
       &SurfaceByteLimitFailsOnlyThatSurface},
      {"ReadyBuildsIngressAndWritableCreditReturnsToSource",
       &ReadyBuildsIngressAndWritableCreditReturnsToSource},
      {"StartupFailsBeforeAcceptingWhenStartedCannotBeQueued",
       &StartupFailsBeforeAcceptingWhenStartedCannotBeQueued},
      {"EmptyRecognitionOutcomesProjectNoMatch",
       &EmptyRecognitionOutcomesProjectNoMatch},
      {"ExplicitNoMatchSupersedesOpenProvisionalSegment",
       &ExplicitNoMatchSupersedesOpenProvisionalSegment},
      {"FatalIngressCallbackStopsLaterMailboxResults",
       &FatalIngressCallbackStopsLaterMailboxResults},
      {"ResultAttributionMustReferenceSubmittedAudio",
       &ResultAttributionMustReferenceSubmittedAudio},
      {"InvalidLanguageTagFailsBeforeCanonicalPublication",
       &InvalidLanguageTagFailsBeforeCanonicalPublication},
      {"ReservedBackendCapacityCountsAgainstMailboxBytes",
       &ReservedBackendCapacityCountsAgainstMailboxBytes},
      {"CoordinatorDestructionExpiresBackendCallbackEndpoint",
       &CoordinatorDestructionExpiresBackendCallbackEndpoint},
      {"CoordinatorDestructionAbortsLiveBackendAndDrainsDetachedOutput",
       &CoordinatorDestructionAbortsLiveBackendAndDrainsDetachedOutput},
      {"PendingStopDrainsAfterBackendReadiness",
       &PendingStopDrainsAfterBackendReadiness},
      {"StopAndDrainWaitsForFinalAndExplicitStop",
       &StopAndDrainWaitsForFinalAndExplicitStop},
      {"CleanStopClosesOpenProvisionalWithEndOfAudioBoundary",
       &CleanStopClosesOpenProvisionalWithEndOfAudioBoundary},
      {"AbortDiscardsQueuedAudioAndEmitsTerminalPair",
       &AbortDiscardsQueuedAudioAndEmitsTerminalPair},
      {"AbortBeforeStartPublishesOrderedTerminalEvents",
       &AbortBeforeStartPublishesOrderedTerminalEvents},
      {"AbortWhileStartingSuppressesQueuedReadiness",
       &AbortWhileStartingSuppressesQueuedReadiness},
      {"SessionTerminalEventsFanOutInCanonicalOrder",
       &SessionTerminalEventsFanOutInCanonicalOrder},
      {"TerminalOutputDeadlineIsPerSinkAndLateReturnIsIgnored",
       &TerminalOutputDeadlineIsPerSinkAndLateReturnIsIgnored},
      {"ContextBarrierHoldsLaterAudioUntilApplied",
       &ContextBarrierHoldsLaterAudioUntilApplied},
      {"SourceEpochReadyCallbackWaitsForExactBackendBoundary",
       &SourceEpochReadyCallbackWaitsForExactBackendBoundary},
      {"ReconnectSealsOpenProvisionalSegment",
       &ReconnectSealsOpenProvisionalSegment},
      {"ReconnectAndContextBarriersSerializeInOwnerOrder",
       &ReconnectAndContextBarriersSerializeInOwnerOrder},
      {"AwaitReconnectFailsDuringCapabilityNegotiation",
       &AwaitReconnectFailsDuringCapabilityNegotiation},
      {"SourceAbortPolicyEmitsEndedAndUsesSourceActor",
       &SourceAbortPolicyEmitsEndedAndUsesSourceActor},
      {"MalformedSourceDefaultPolicyAbortsWithExactDiscardedRange",
       &MalformedSourceDefaultPolicyAbortsWithExactDiscardedRange},
      {"ImmediateSourceErrorDiscardsQueuedPcmAndReconnects",
       &ImmediateSourceErrorDiscardsQueuedPcmAndReconnects},
      {"DrainThenReconnectSourceErrorPreservesAcceptedAudio",
       &DrainThenReconnectSourceErrorPreservesAcceptedAudio},
      {"ProgrammaticMalformedSubmitAppliesDefaultAbortPolicy",
       &ProgrammaticMalformedSubmitAppliesDefaultAbortPolicy},
      {"CleanEofWaitsForExactBlockedRetryThenDrains",
       &CleanEofWaitsForExactBlockedRetryThenDrains},
      {"StopAndDrainClosesAtAcceptedCutoffWithBlockedRetry",
       &StopAndDrainClosesAtAcceptedCutoffWithBlockedRetry},
      {"UnresolvedContextBarrierUsesBackendStallDeadlineDuringDrain",
       &UnresolvedContextBarrierUsesBackendStallDeadlineDuringDrain},
      {"SourceErrorAbandonsBlockedExternalRange",
       &SourceErrorAbandonsBlockedExternalRange},
      {"DiscardHistorySurvivesReconnectAndAccumulates",
       &DiscardHistorySurvivesReconnectAndAccumulates},
      {"BackendCreditStallIsCanonicalTimeout",
       &BackendCreditStallIsCanonicalTimeout},
      {"ReconnectTimeoutStopAndDrainUsesTimeoutActor",
       &ReconnectTimeoutStopAndDrainUsesTimeoutActor},
      {"ReconnectTimeoutAbortIsCanonicalTimeout",
       &ReconnectTimeoutAbortIsCanonicalTimeout},
      {"SourceAdapterStartupFailurePreventsBackendStart",
       &SourceAdapterStartupFailurePreventsBackendStart},
      {"SourceReadyCallbackFailurePreventsStartedEvent",
       &SourceReadyCallbackFailurePreventsStartedEvent},
      {"SourceReadyCallbackMayDestroyCoordinator",
       &SourceReadyCallbackMayDestroyCoordinator},
      {"RuntimeSourceAdapterFailureBetweenEpochsIsTerminal",
       &RuntimeSourceAdapterFailureBetweenEpochsIsTerminal},
      {"SourceErrorPolicyValidationAndCapabilitiesAreExplicit",
       &SourceErrorPolicyValidationAndCapabilitiesAreExplicit},
      {"FinalWithoutStopTimesOut", &FinalWithoutStopTimesOut},
      {"RejectsIncompatibleOrLateSurfaceConfiguration",
       &RejectsIncompatibleOrLateSurfaceConfiguration},
  };

  int failures = 0;
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      ++failures;
    }
    RunOwnerUntilIdle();
  }
  if (failures == 0) {
    std::cout << "Passed " << std::size(tests)
              << " recognition session coordinator tests." << std::endl;
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace
}  // namespace speech_harness

int main() {
  base::SingleThreadTaskExecutor task_executor;
  return speech_harness::RunTests();
}
