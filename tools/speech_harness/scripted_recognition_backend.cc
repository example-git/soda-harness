#include "tools/speech_harness/scripted_recognition_backend.h"

#include <algorithm>
#include <deque>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#include "base/functional/bind.h"
#include "base/location.h"
#include "base/numerics/checked_math.h"
#include "base/sequence_checker.h"
#include "base/task/sequenced_task_runner.h"

namespace speech_harness {
namespace {

bool EqualDescriptor(const PcmStreamDescriptor& left,
                     const PcmStreamDescriptor& right) {
  return left.sample_format == right.sample_format &&
         left.sample_rate_hz == right.sample_rate_hz &&
         left.channel_count == right.channel_count &&
         left.channel_layout == right.channel_layout;
}

bool EqualContext(const RecognitionContext& left,
                  const RecognitionContext& right) {
  if (left.phrases.size() != right.phrases.size()) {
    return false;
  }
  for (size_t index = 0; index < left.phrases.size(); ++index) {
    if (left.phrases[index].text != right.phrases[index].text ||
        left.phrases[index].boost != right.phrases[index].boost) {
      return false;
    }
  }
  return true;
}

bool EqualOptions(const RecognitionBackendOptions& left,
                  const RecognitionBackendOptions& right) {
  return EqualDescriptor(left.pcm, right.pcm) &&
         left.primary_language == right.primary_language &&
         left.continuous == right.continuous &&
         left.interim_results == right.interim_results &&
         left.max_alternatives == right.max_alternatives &&
         left.quality == right.quality &&
         left.enable_formatting == right.enable_formatting &&
         left.mask_offensive_words == right.mask_offensive_words &&
         left.on_device == right.on_device &&
         left.allow_cloud_fallback == right.allow_cloud_fallback &&
         EqualContext(left.initial_context, right.initial_context);
}

bool EqualContextUpdate(const RecognitionContextUpdate& left,
                        const RecognitionContextUpdate& right) {
  return left.update_id == right.update_id &&
         left.fail_closed == right.fail_closed &&
         EqualContext(left.context, right.context);
}

bool EqualBoundary(const SourceBoundary& left, const SourceBoundary& right) {
  return left.ending_epoch == right.ending_epoch &&
         left.next_session_frame == right.next_session_frame &&
         left.reason == right.reason;
}

template <typename Callback>
bool PostWeakClient(scoped_refptr<base::SequencedTaskRunner> task_runner,
                    std::weak_ptr<RecognitionBackendClient> client,
                    Callback callback) {
  return task_runner->PostTask(
      FROM_HERE,
      base::BindOnce(
          [](std::weak_ptr<RecognitionBackendClient> weak_client,
             Callback posted_callback) {
            if (std::shared_ptr<RecognitionBackendClient> locked =
                    weak_client.lock()) {
              std::move(posted_callback).Run(locked.get());
            }
          },
          std::move(client), std::move(callback)));
}

}  // namespace

struct ScriptedBackendController::State {
  enum class Lifecycle {
    kCreated,
    kStarting,
    kReady,
    kDraining,
    kAborted,
    kTerminal,
    kDestroyed,
  };

  struct RetainedAudio {
    uint64_t frame_count = 0;
    std::shared_ptr<const std::vector<int16_t>> samples;
  };

  State(ScriptedBackendScript script,
        scoped_refptr<base::SequencedTaskRunner> callback_task_runner)
      : script(std::move(script)),
        callback_task_runner(std::move(callback_task_runner)),
        writable_frames(this->script.capabilities.initial_writable_frames) {}

  void Fail(std::string message) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker);
    if (!failed) {
      failed = true;
      diagnostic = std::move(message);
    }
  }

  template <typename Expected>
  Expected* NextExpectation(const char* method) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker);
    if (expectation_index >= script.expectations.size()) {
      Fail(std::string("Unexpected ") + method + " after script completion.");
      return nullptr;
    }
    Expected* expected =
        std::get_if<Expected>(&script.expectations[expectation_index]);
    if (!expected) {
      Fail(std::string("Unexpected ") + method + " at scripted step " +
           std::to_string(expectation_index) + ".");
    }
    return expected;
  }

  void ConsumeExpectation() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker);
    ++expectation_index;
  }

  bool CanPostRuntime(const char* callback_name) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker);
    if ((lifecycle != Lifecycle::kReady &&
         lifecycle != Lifecycle::kDraining) ||
        client.expired()) {
      Fail(std::string("Cannot post ") + callback_name +
           " outside ready or draining state.");
      return false;
    }
    return true;
  }

  bool CanPostFailure(const char* callback_name) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker);
    if ((lifecycle != Lifecycle::kStarting &&
         lifecycle != Lifecycle::kReady &&
         lifecycle != Lifecycle::kDraining) ||
        client.expired()) {
      Fail(std::string("Cannot post ") + callback_name +
           " for an inactive scripted backend.");
      return false;
    }
    return true;
  }

  void EnterTerminal() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker);
    retained_audio.clear();
    writable_frames = script.capabilities.audio_capacity_frames;
    lifecycle = Lifecycle::kTerminal;
  }

  ScriptedBackendScript script;
  const scoped_refptr<base::SequencedTaskRunner> callback_task_runner;
  size_t expectation_index = 0;
  std::weak_ptr<RecognitionBackendClient> client;
  BackendStreamToken token;
  RecognitionBackendOptions started_options;
  uint64_t writable_frames = 0;
  std::deque<RetainedAudio> retained_audio;
  Lifecycle lifecycle = Lifecycle::kCreated;
  bool ready_posted = false;
  bool failed = false;
  std::string diagnostic;
  SEQUENCE_CHECKER(sequence_checker);
};

class ScriptedRecognitionBackend final : public RecognitionBackend {
 public:
  explicit ScriptedRecognitionBackend(
      std::shared_ptr<ScriptedBackendController::State> state)
      : state_(std::move(state)) {}

  ~ScriptedRecognitionBackend() override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
    state_->retained_audio.clear();
    state_->client.reset();
    state_->lifecycle =
        ScriptedBackendController::State::Lifecycle::kDestroyed;
  }

  BackendStartResult Start(
      const RecognitionBackendOptions& options,
      BackendStreamToken token,
      std::weak_ptr<RecognitionBackendClient> client) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
    if (state_->lifecycle !=
        ScriptedBackendController::State::Lifecycle::kCreated) {
      state_->Fail("Scripted backend Start was called more than once.");
      return {BackendStartStatus::kRejected, state_->diagnostic};
    }
    TypeValidationResult validation = ValidateV1PcmCapabilities(options.pcm);
    if (!validation.ok() || !ValidateLanguageTag(options.primary_language).ok() ||
        !ValidateRecognitionContext(options.initial_context).ok() ||
        options.max_alternatives == 0 ||
        state_->script.capabilities.max_submission_frames == 0 ||
        state_->script.capabilities.audio_capacity_frames == 0 ||
        state_->script.capabilities.initial_writable_frames >
            state_->script.capabilities.audio_capacity_frames ||
        state_->script.capabilities.max_alternatives == 0 ||
        state_->script.capabilities.max_alternatives <
            options.max_alternatives) {
      state_->Fail("Scripted backend options or capabilities are invalid.");
      state_->lifecycle =
          ScriptedBackendController::State::Lifecycle::kTerminal;
      return {BackendStartStatus::kRejected, state_->diagnostic};
    }
    state_->started_options = options;
    state_->token = token;
    if (state_->script.expected_start_options.has_value() &&
        !EqualOptions(options, *state_->script.expected_start_options)) {
      state_->Fail("Recognition backend start options did not match script.");
      state_->lifecycle =
          ScriptedBackendController::State::Lifecycle::kTerminal;
      return {BackendStartStatus::kRejected, state_->diagnostic};
    }
    if (state_->script.start_result.status == BackendStartStatus::kPending) {
      state_->client = std::move(client);
      state_->lifecycle =
          ScriptedBackendController::State::Lifecycle::kStarting;
    } else {
      state_->lifecycle =
          ScriptedBackendController::State::Lifecycle::kTerminal;
    }
    return state_->script.start_result;
  }

  AudioSubmitResult SubmitAudio(const BackendAudioFrame& frame) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
    if (state_->lifecycle !=
        ScriptedBackendController::State::Lifecycle::kReady) {
      state_->Fail("SubmitAudio occurred outside ready state.");
      return {AudioSubmitStatus::kClosed, frame.frame_count,
              state_->writable_frames, state_->diagnostic};
    }
    ScriptedExpectedAudio* expected =
        state_->NextExpectation<ScriptedExpectedAudio>("SubmitAudio");
    if (!expected) {
      return {AudioSubmitStatus::kProtocolError, frame.frame_count,
              state_->writable_frames, state_->diagnostic};
    }
    const uint32_t channel_count = state_->started_options.pcm.channel_count;
    if (!frame.samples || frame.frame_count == 0 || channel_count == 0 ||
        frame.first_sample % channel_count != 0 ||
        frame.frame_count > state_->script.capabilities.max_submission_frames) {
      state_->Fail("SubmitAudio frame shape exceeded scripted capabilities.");
      return {AudioSubmitStatus::kProtocolError, frame.frame_count,
              state_->writable_frames, state_->diagnostic};
    }
    base::CheckedNumeric<size_t> sample_count(frame.frame_count);
    sample_count *= state_->started_options.pcm.channel_count;
    if (!sample_count.IsValid() || frame.first_sample > frame.samples->size() ||
        sample_count.ValueOrDie() > frame.samples->size() - frame.first_sample) {
      state_->Fail("SubmitAudio supplied an invalid shared PCM view.");
      return {AudioSubmitStatus::kProtocolError, frame.frame_count,
              state_->writable_frames, state_->diagnostic};
    }
    const std::span<const int16_t> actual(
        frame.samples->data() + frame.first_sample, sample_count.ValueOrDie());
    if (frame.source_epoch != expected->source_epoch ||
        frame.first_epoch_frame != expected->first_epoch_frame ||
        frame.first_session_frame != expected->first_session_frame ||
        frame.capture_time_ns != expected->capture_time_ns ||
        expected->interleaved_samples.size() != actual.size() ||
        !std::equal(actual.begin(), actual.end(),
                    expected->interleaved_samples.begin(),
                    expected->interleaved_samples.end())) {
      state_->Fail("SubmitAudio did not match scripted PCM metadata or samples.");
      return {AudioSubmitStatus::kProtocolError, frame.frame_count,
              state_->writable_frames, state_->diagnostic};
    }
    if (expected->interleaved_samples.size() != actual.size()) {
      state_->Fail("Scripted PCM expectation has a different sample count.");
      return {AudioSubmitStatus::kProtocolError, frame.frame_count,
              state_->writable_frames, state_->diagnostic};
    }
    if (frame.frame_count > state_->writable_frames) {
      return {AudioSubmitStatus::kBackpressured, frame.frame_count,
              state_->writable_frames, {}};
    }
    state_->writable_frames -= frame.frame_count;
    state_->retained_audio.push_back({frame.frame_count, frame.samples});
    state_->ConsumeExpectation();
    return {AudioSubmitStatus::kAccepted, 0, state_->writable_frames, {}};
  }

  BackendCommandResult UpdateContext(
      RecognitionContextUpdate update) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
    if (state_->lifecycle !=
            ScriptedBackendController::State::Lifecycle::kReady ||
        !state_->script.capabilities.supports_context_updates) {
      return {BackendCommandStatus::kUnsupported,
              "Context updates are unavailable in the current state."};
    }
    ScriptedExpectedContext* expected =
        state_->NextExpectation<ScriptedExpectedContext>("UpdateContext");
    if (!expected || !EqualContextUpdate(update, expected->update)) {
      state_->Fail("Context update did not match scripted expectation.");
      return {BackendCommandStatus::kProtocolError, state_->diagnostic};
    }
    BackendCommandResult result = expected->command_result;
    state_->ConsumeExpectation();
    return result;
  }

  BackendCommandResult SourceBoundaryBarrier(
      SourceBoundary boundary) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
    if (state_->lifecycle !=
            ScriptedBackendController::State::Lifecycle::kReady ||
        !state_->script.capabilities.supports_source_boundaries) {
      return {BackendCommandStatus::kUnsupported,
              "Source boundaries are unavailable in the current state."};
    }
    ScriptedExpectedSourceBoundary* expected =
        state_->NextExpectation<ScriptedExpectedSourceBoundary>(
            "SourceBoundaryBarrier");
    if (!expected || !EqualBoundary(boundary, expected->boundary)) {
      state_->Fail("Source boundary did not match scripted expectation.");
      return {BackendCommandStatus::kProtocolError, state_->diagnostic};
    }
    BackendCommandResult result = expected->command_result;
    state_->ConsumeExpectation();
    return result;
  }

  EndOfAudioResult EndOfAudio() override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
    if (state_->lifecycle !=
        ScriptedBackendController::State::Lifecycle::kReady) {
      return {EndOfAudioStatus::kClosed,
              "EndOfAudio is valid exactly once from ready state."};
    }
    ScriptedExpectedEndOfAudio* expected =
        state_->NextExpectation<ScriptedExpectedEndOfAudio>("EndOfAudio");
    if (!expected) {
      return {EndOfAudioStatus::kProtocolError, state_->diagnostic};
    }
    EndOfAudioResult result = expected->result;
    state_->ConsumeExpectation();
    if (result.status == EndOfAudioStatus::kAccepted) {
      state_->lifecycle =
          ScriptedBackendController::State::Lifecycle::kDraining;
    }
    return result;
  }

  void Abort() override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
    ScriptedExpectedAbort* expected =
        state_->NextExpectation<ScriptedExpectedAbort>("Abort");
    if (expected) {
      state_->ConsumeExpectation();
    }
    state_->retained_audio.clear();
    state_->lifecycle =
        ScriptedBackendController::State::Lifecycle::kAborted;
  }

 private:
  const std::shared_ptr<ScriptedBackendController::State> state_;
};

ScriptedBackendController::ScriptedBackendController(std::shared_ptr<State> state)
    : state_(std::move(state)) {}

ScriptedBackendController::~ScriptedBackendController() = default;

bool ScriptedBackendController::PostReady() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  return PostReadyForTokenForTesting(state_->token);
}

bool ScriptedBackendController::PostReadyForTokenForTesting(
    BackendStreamToken token) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  if (state_->lifecycle != State::Lifecycle::kStarting ||
      state_->client.expired()) {
    state_->Fail("Cannot post readiness outside starting state.");
    return false;
  }
  const bool current_token = token == state_->token;
  if (current_token && state_->ready_posted) {
    state_->Fail("Scripted backend readiness was posted more than once.");
    return false;
  }
  if (current_token) {
    state_->ready_posted = true;
    state_->lifecycle = State::Lifecycle::kReady;
  }
  BackendCapabilities capabilities = state_->script.capabilities;
  return PostWeakClient(
      state_->callback_task_runner, state_->client,
      base::BindOnce(
          [](BackendStreamToken callback_token,
             BackendCapabilities callback_capabilities,
             RecognitionBackendClient* client) {
            client->OnBackendReady(callback_token,
                                   std::move(callback_capabilities));
          },
          token, std::move(capabilities)));
}

bool ScriptedBackendController::ReleaseAudio(uint64_t frames) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  if (frames == 0 ||
      (state_->lifecycle != State::Lifecycle::kReady &&
       state_->lifecycle != State::Lifecycle::kDraining)) {
    state_->Fail("Invalid scripted retained-audio release.");
    return false;
  }
  uint64_t released = 0;
  size_t records = 0;
  while (records < state_->retained_audio.size() && released < frames) {
    const uint64_t count = state_->retained_audio[records].frame_count;
    if (count > frames - released) {
      state_->Fail("Scripted audio release must end on a submission boundary.");
      return false;
    }
    released += count;
    ++records;
  }
  if (released != frames ||
      frames > state_->script.capabilities.audio_capacity_frames -
                   state_->writable_frames) {
    state_->Fail("Scripted audio release exceeds retained capacity.");
    return false;
  }
  for (size_t index = 0; index < records; ++index) {
    state_->retained_audio.pop_front();
  }
  state_->writable_frames += frames;
  const uint64_t writable = state_->writable_frames;
  return PostWeakClient(
      state_->callback_task_runner, state_->client,
      base::BindOnce(
          [](BackendStreamToken token, uint64_t value,
             RecognitionBackendClient* client) {
            client->OnBackendWritable(token, value);
          },
          state_->token, writable));
}

bool ScriptedBackendController::PostResults(
    std::vector<BackendRecognitionResult> results) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  if (!state_->CanPostRuntime("results")) {
    return false;
  }
  return PostWeakClient(
      state_->callback_task_runner, state_->client,
      base::BindOnce(
          [](BackendStreamToken token,
             std::vector<BackendRecognitionResult> callback_results,
             RecognitionBackendClient* client) {
            client->OnBackendResults(token, std::move(callback_results));
          },
          state_->token, std::move(results)));
}

bool ScriptedBackendController::PostNoMatch(BackendNoMatchEvent no_match) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  if (!state_->CanPostRuntime("no-match")) {
    return false;
  }
  return PostWeakClient(
      state_->callback_task_runner, state_->client,
      base::BindOnce(
          [](BackendStreamToken token, BackendNoMatchEvent event,
             RecognitionBackendClient* client) {
            client->OnBackendNoMatch(token, std::move(event));
          },
          state_->token, std::move(no_match)));
}

bool ScriptedBackendController::PostLanguage(
    BackendLanguageUpdate language) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  if (!state_->script.capabilities.reports_language) {
    state_->Fail("Scripted backend does not advertise language callbacks.");
    return false;
  }
  if (!state_->CanPostRuntime("language")) {
    return false;
  }
  return PostWeakClient(
      state_->callback_task_runner, state_->client,
      base::BindOnce(
          [](BackendStreamToken token, BackendLanguageUpdate update,
             RecognitionBackendClient* client) {
            client->OnBackendLanguage(token, std::move(update));
          },
          state_->token, std::move(language)));
}

bool ScriptedBackendController::PostContextResult(ContextUpdateResult result) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  if (!state_->script.capabilities.supports_context_updates) {
    state_->Fail("Scripted backend does not advertise context callbacks.");
    return false;
  }
  if (!state_->CanPostRuntime("context result")) {
    return false;
  }
  return PostWeakClient(
      state_->callback_task_runner, state_->client,
      base::BindOnce(
          [](BackendStreamToken token, ContextUpdateResult update_result,
             RecognitionBackendClient* client) {
            client->OnBackendContextUpdated(token, std::move(update_result));
          },
          state_->token, std::move(result)));
}

bool ScriptedBackendController::PostError(BackendError error) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  if (!state_->CanPostFailure("error")) {
    return false;
  }
  state_->EnterTerminal();
  return PostWeakClient(
      state_->callback_task_runner, state_->client,
      base::BindOnce(
          [](BackendStreamToken token, BackendError backend_error,
             RecognitionBackendClient* client) {
            client->OnBackendError(token, std::move(backend_error));
          },
          state_->token, std::move(error)));
}

bool ScriptedBackendController::PostStopped(BackendStopEvent stop) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  if (!state_->CanPostRuntime("STOP")) {
    return false;
  }
  state_->EnterTerminal();
  return PostWeakClient(
      state_->callback_task_runner, state_->client,
      base::BindOnce(
          [](BackendStreamToken token, BackendStopEvent stop_event,
             RecognitionBackendClient* client) {
            client->OnBackendStopped(token, std::move(stop_event));
          },
          state_->token, std::move(stop)));
}

bool ScriptedBackendController::PostDisconnected() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  if (!state_->CanPostFailure("disconnect")) {
    return false;
  }
  state_->EnterTerminal();
  return PostWeakClient(
      state_->callback_task_runner, state_->client,
      base::BindOnce(
          [](BackendStreamToken token, RecognitionBackendClient* client) {
            client->OnBackendDisconnected(token);
          },
          state_->token));
}

bool ScriptedBackendController::expectations_satisfied() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  return !state_->failed &&
         state_->expectation_index == state_->script.expectations.size();
}

bool ScriptedBackendController::failed() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  return state_->failed;
}

std::string ScriptedBackendController::diagnostic() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  return state_->diagnostic;
}

uint64_t ScriptedBackendController::writable_frames() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  return state_->writable_frames;
}

size_t ScriptedBackendController::retained_submission_count() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(state_->sequence_checker);
  return state_->retained_audio.size();
}

ScriptedBackendPair CreateScriptedRecognitionBackend(
    ScriptedBackendScript script,
    scoped_refptr<base::SequencedTaskRunner> callback_task_runner) {
  auto state = std::make_shared<ScriptedBackendController::State>(
      std::move(script), std::move(callback_task_runner));
  ScriptedBackendPair pair;
  pair.backend = std::make_unique<ScriptedRecognitionBackend>(state);
  pair.controller = std::shared_ptr<ScriptedBackendController>(
      new ScriptedBackendController(std::move(state)));
  return pair;
}

}  // namespace speech_harness
