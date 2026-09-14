#include "tools/speech_harness/scripted_recognition_backend.h"

#include <cstdint>
#include <iostream>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "base/run_loop.h"
#include "base/task/sequenced_task_runner.h"
#include "base/task/single_thread_task_executor.h"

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

enum class CallbackKind {
  kReady,
  kWritable,
  kResults,
  kNoMatch,
  kLanguage,
  kContext,
  kError,
  kStopped,
  kDisconnected,
};

class RecordingClient final : public RecognitionBackendClient {
 public:
  void OnBackendReady(BackendStreamToken token,
                      BackendCapabilities capabilities) override {
    tokens.push_back(token);
    last_capabilities = capabilities;
    callbacks.push_back(CallbackKind::kReady);
  }
  void OnBackendWritable(BackendStreamToken token,
                         uint64_t writable_frames) override {
    tokens.push_back(token);
    last_writable_frames = writable_frames;
    callbacks.push_back(CallbackKind::kWritable);
  }
  void OnBackendResults(
      BackendStreamToken token,
      std::vector<BackendRecognitionResult> results) override {
    tokens.push_back(token);
    last_results = std::move(results);
    callbacks.push_back(CallbackKind::kResults);
  }
  void OnBackendNoMatch(BackendStreamToken token,
                        BackendNoMatchEvent no_match) override {
    tokens.push_back(token);
    last_no_match = std::move(no_match);
    callbacks.push_back(CallbackKind::kNoMatch);
  }
  void OnBackendLanguage(BackendStreamToken token,
                         BackendLanguageUpdate language) override {
    tokens.push_back(token);
    last_language = std::move(language);
    callbacks.push_back(CallbackKind::kLanguage);
  }
  void OnBackendContextUpdated(BackendStreamToken token,
                               ContextUpdateResult result) override {
    tokens.push_back(token);
    last_context = std::move(result);
    callbacks.push_back(CallbackKind::kContext);
  }
  void OnBackendError(BackendStreamToken token, BackendError error) override {
    tokens.push_back(token);
    last_error = std::move(error);
    callbacks.push_back(CallbackKind::kError);
  }
  void OnBackendStopped(BackendStreamToken token,
                        BackendStopEvent stop) override {
    tokens.push_back(token);
    last_stop = stop;
    callbacks.push_back(CallbackKind::kStopped);
  }
  void OnBackendDisconnected(BackendStreamToken token) override {
    tokens.push_back(token);
    callbacks.push_back(CallbackKind::kDisconnected);
  }

  std::vector<CallbackKind> callbacks;
  std::vector<BackendStreamToken> tokens;
  BackendCapabilities last_capabilities;
  uint64_t last_writable_frames = 0;
  std::vector<BackendRecognitionResult> last_results;
  BackendNoMatchEvent last_no_match;
  BackendLanguageUpdate last_language;
  ContextUpdateResult last_context;
  BackendError last_error;
  BackendStopEvent last_stop;
};

RecognitionBackendOptions Options() {
  RecognitionBackendOptions options;
  options.pcm = {PcmSampleFormat::kS16Le, 16000, 1,
                 PcmChannelLayout::kMono};
  options.primary_language = "en-US";
  return options;
}

BackendCapabilities Capabilities() {
  BackendCapabilities capabilities;
  capabilities.max_submission_frames = 4;
  capabilities.audio_capacity_frames = 8;
  capabilities.initial_writable_frames = 4;
  capabilities.supports_context_updates = true;
  capabilities.supports_source_boundaries = true;
  capabilities.reports_language = true;
  capabilities.max_alternatives = 2;
  return capabilities;
}

ScriptedBackendScript Script(
    std::vector<ScriptedBackendExpectation> expectations = {}) {
  ScriptedBackendScript script;
  script.expected_start_options = Options();
  script.capabilities = Capabilities();
  script.expectations = std::move(expectations);
  return script;
}

BackendAudioFrame AudioFrame(uint64_t first, std::vector<int16_t> values) {
  BackendAudioFrame frame;
  frame.source_epoch = 1;
  frame.first_epoch_frame = first;
  frame.frame_count = values.size();
  frame.samples =
      std::make_shared<const std::vector<int16_t>>(std::move(values));
  frame.first_session_frame = first;
  return frame;
}

ScriptedExpectedAudio ExpectedAudio(uint64_t first,
                                    std::vector<int16_t> values) {
  ScriptedExpectedAudio expected;
  expected.source_epoch = 1;
  expected.first_epoch_frame = first;
  expected.first_session_frame = first;
  expected.interleaved_samples = std::move(values);
  return expected;
}

bool StartFailureAndReadinessAreDeterministic() {
  auto runner = base::SequencedTaskRunner::GetCurrentDefault();
  auto client = std::make_shared<RecordingClient>();
  ScriptedBackendScript rejected = Script();
  rejected.start_result = {BackendStartStatus::kRejected, "scripted rejection"};
  ScriptedBackendPair rejected_pair =
      CreateScriptedRecognitionBackend(std::move(rejected), runner);
  TEST_CHECK(rejected_pair.backend->Start(Options(), {1, 1}, client).status ==
             BackendStartStatus::kRejected);
  TEST_CHECK(!rejected_pair.controller->PostReady());
  TEST_CHECK(client->callbacks.empty());

  ScriptedBackendPair pair = CreateScriptedRecognitionBackend(Script(), runner);
  TEST_CHECK(pair.backend->Start(Options(), {2, 3}, client).status ==
             BackendStartStatus::kPending);
  TEST_CHECK(pair.controller->PostReadyForTokenForTesting({99, 1}));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kReady}));
  client->callbacks.clear();
  client->tokens.clear();
  TEST_CHECK(pair.controller->PostReady());
  TEST_CHECK(client->callbacks.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kReady}));
  TEST_CHECK(client->tokens.back().stream_id == 2);
  TEST_CHECK(client->tokens.back().generation == 3);

  RecognitionBackendOptions wrong = Options();
  wrong.primary_language = "fr-FR";
  ScriptedBackendPair mismatch =
      CreateScriptedRecognitionBackend(Script(), runner);
  TEST_CHECK(mismatch.backend->Start(wrong, {4, 1}, client).status ==
             BackendStartStatus::kRejected);
  TEST_CHECK(mismatch.controller->failed());

  ScriptedBackendScript invalid_capabilities = Script();
  invalid_capabilities.capabilities.initial_writable_frames = 9;
  ScriptedBackendPair invalid = CreateScriptedRecognitionBackend(
      std::move(invalid_capabilities), runner);
  TEST_CHECK(invalid.backend->Start(Options(), {5, 1}, client).status ==
             BackendStartStatus::kRejected);
  TEST_CHECK(invalid.controller->failed());
  return true;
}

bool ExactPcmAndFiniteCreditAreDeterministic() {
  auto runner = base::SequencedTaskRunner::GetCurrentDefault();
  auto client = std::make_shared<RecordingClient>();
  std::vector<ScriptedBackendExpectation> expectations;
  expectations.emplace_back(ExpectedAudio(0, {1, 2, 3, 4}));
  expectations.emplace_back(ExpectedAudio(4, {5, 6, 7, 8}));
  ScriptedBackendPair pair = CreateScriptedRecognitionBackend(
      Script(std::move(expectations)), runner);
  TEST_CHECK(pair.backend->Start(Options(), {1, 1}, client).status ==
             BackendStartStatus::kPending);
  TEST_CHECK(pair.controller->PostReady());
  base::RunLoop().RunUntilIdle();

  BackendAudioFrame first = AudioFrame(0, {1, 2, 3, 4});
  TEST_CHECK(pair.backend->SubmitAudio(first).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(pair.controller->writable_frames() == 0);
  TEST_CHECK(pair.controller->retained_submission_count() == 1);
  BackendAudioFrame second = AudioFrame(4, {5, 6, 7, 8});
  TEST_CHECK(pair.backend->SubmitAudio(second).status ==
             AudioSubmitStatus::kBackpressured);
  TEST_CHECK(pair.controller->ReleaseAudio(4));
  TEST_CHECK(client->callbacks.size() == 1);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks.back() == CallbackKind::kWritable);
  TEST_CHECK(client->last_writable_frames == 4);
  TEST_CHECK(pair.backend->SubmitAudio(second).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(pair.controller->expectations_satisfied());

  ScriptedBackendPair mismatch = CreateScriptedRecognitionBackend(
      Script({ExpectedAudio(0, {1, 2})}), runner);
  TEST_CHECK(mismatch.backend->Start(Options(), {2, 1}, client).status ==
             BackendStartStatus::kPending);
  TEST_CHECK(mismatch.controller->PostReady());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(mismatch.backend->SubmitAudio(AudioFrame(0, {9, 9})).status ==
             AudioSubmitStatus::kProtocolError);
  TEST_CHECK(mismatch.controller->failed());
  return true;
}

bool ResultsLanguageAndContextRemainAsynchronousAndOrdered() {
  auto runner = base::SequencedTaskRunner::GetCurrentDefault();
  auto client = std::make_shared<RecordingClient>();
  RecognitionContextUpdate update;
  update.update_id = 7;
  update.context.phrases.push_back({"chromium", 2.0f});
  ScriptedExpectedContext expected_context;
  expected_context.update = update;
  ScriptedBackendPair pair = CreateScriptedRecognitionBackend(
      Script({expected_context}), runner);
  TEST_CHECK(pair.backend->Start(Options(), {1, 1}, client).status ==
             BackendStartStatus::kPending);
  TEST_CHECK(pair.controller->PostReady());
  base::RunLoop().RunUntilIdle();
  client->callbacks.clear();

  BackendRecognitionResult final_result;
  final_result.hypotheses.push_back({"final", 0.9f});
  final_result.is_final = true;
  BackendRecognitionResult interim_result;
  interim_result.hypotheses.push_back({"next", 0.8f});
  TEST_CHECK(pair.controller->PostResults(
      {std::move(final_result), std::move(interim_result)}));
  BackendLanguageUpdate language;
  language.language = "en-US";
  TEST_CHECK(pair.controller->PostLanguage(std::move(language)));
  TEST_CHECK(pair.backend->UpdateContext(update).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(pair.controller->PostContextResult(
      {7, ContextUpdateStatus::kApplied, {}}));
  TEST_CHECK(client->callbacks.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kResults,
                                        CallbackKind::kLanguage,
                                        CallbackKind::kContext}));
  TEST_CHECK(client->last_results.size() == 2);
  TEST_CHECK(client->last_results[0].is_final);
  TEST_CHECK(!client->last_results[1].is_final);
  TEST_CHECK(client->last_language.language == "en-US");
  TEST_CHECK(client->last_context.update_id == 7);
  TEST_CHECK(pair.controller->expectations_satisfied());
  return true;
}

bool TerminalCallbacksRemainDistinct() {
  auto runner = base::SequencedTaskRunner::GetCurrentDefault();
  auto run_case = [&](CallbackKind expected, auto post_callback) {
    auto client = std::make_shared<RecordingClient>();
    ScriptedBackendPair pair =
        CreateScriptedRecognitionBackend(Script(), runner);
    if (pair.backend->Start(Options(), {1, 1}, client).status !=
            BackendStartStatus::kPending ||
        !pair.controller->PostReady()) {
      return false;
    }
    base::RunLoop().RunUntilIdle();
    client->callbacks.clear();
    if (!post_callback(pair.controller.get()) || !client->callbacks.empty()) {
      return false;
    }
    base::RunLoop().RunUntilIdle();
    return client->callbacks == std::vector<CallbackKind>({expected});
  };
  TEST_CHECK(run_case(CallbackKind::kError,
                      [](ScriptedBackendController* controller) {
                        return controller->PostError(
                            {ErrorCode::kNetwork, "network"});
                      }));
  TEST_CHECK(run_case(CallbackKind::kStopped,
                      [](ScriptedBackendController* controller) {
                        return controller->PostStopped(
                            {BackendStopReason::kEndOfAudio,
                             BackendEndpointReason::kExplicitEndOfAudio});
                      }));
  TEST_CHECK(run_case(CallbackKind::kDisconnected,
                      [](ScriptedBackendController* controller) {
                        return controller->PostDisconnected();
                      }));
  return true;
}

bool TerminalCallbacksReleaseRetainedAudioAndCloseCommands() {
  auto runner = base::SequencedTaskRunner::GetCurrentDefault();
  auto client = std::make_shared<RecordingClient>();
  ScriptedBackendPair pair = CreateScriptedRecognitionBackend(
      Script({ExpectedAudio(0, {1, 2, 3, 4})}), runner);
  TEST_CHECK(pair.backend->Start(Options(), {1, 1}, client).status ==
             BackendStartStatus::kPending);
  TEST_CHECK(pair.controller->PostReady());
  base::RunLoop().RunUntilIdle();
  BackendAudioFrame frame = AudioFrame(0, {1, 2, 3, 4});
  std::weak_ptr<const std::vector<int16_t>> storage = frame.samples;
  TEST_CHECK(pair.backend->SubmitAudio(frame).status ==
             AudioSubmitStatus::kAccepted);
  frame.samples.reset();
  TEST_CHECK(!storage.expired());
  TEST_CHECK(pair.controller->PostError(
      {ErrorCode::kBackendDisconnected, "terminal"}));
  TEST_CHECK(storage.expired());
  TEST_CHECK(pair.controller->retained_submission_count() == 0);
  TEST_CHECK(pair.backend->SubmitAudio(AudioFrame(4, {5})).status ==
             AudioSubmitStatus::kClosed);
  TEST_CHECK(pair.backend->EndOfAudio().status == EndOfAudioStatus::kClosed);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks.back() == CallbackKind::kError);
  return true;
}

bool EndOfAudioSupportsDelayedFinalAndNoFinalProfiles() {
  auto runner = base::SequencedTaskRunner::GetCurrentDefault();
  auto client = std::make_shared<RecordingClient>();
  ScriptedBackendPair delayed = CreateScriptedRecognitionBackend(
      Script({ScriptedExpectedEndOfAudio{}}), runner);
  TEST_CHECK(delayed.backend->Start(Options(), {1, 1}, client).status ==
             BackendStartStatus::kPending);
  TEST_CHECK(delayed.controller->PostReady());
  base::RunLoop().RunUntilIdle();
  client->callbacks.clear();
  TEST_CHECK(delayed.backend->EndOfAudio().status ==
             EndOfAudioStatus::kAccepted);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks.empty());
  BackendRecognitionResult final_result;
  final_result.hypotheses.push_back({"late final", 1.0f});
  final_result.is_final = true;
  TEST_CHECK(delayed.controller->PostResults({std::move(final_result)}));
  TEST_CHECK(delayed.controller->PostStopped(
      {BackendStopReason::kEndOfAudio,
       BackendEndpointReason::kExplicitEndOfAudio}));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kResults,
                                        CallbackKind::kStopped}));
  TEST_CHECK(delayed.controller->expectations_satisfied());

  auto silent_client = std::make_shared<RecordingClient>();
  ScriptedBackendPair no_final = CreateScriptedRecognitionBackend(
      Script({ScriptedExpectedEndOfAudio{}}), runner);
  TEST_CHECK(no_final.backend->Start(Options(), {2, 1}, silent_client).status ==
             BackendStartStatus::kPending);
  TEST_CHECK(no_final.controller->PostReady());
  base::RunLoop().RunUntilIdle();
  silent_client->callbacks.clear();
  TEST_CHECK(no_final.backend->EndOfAudio().status ==
             EndOfAudioStatus::kAccepted);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(silent_client->callbacks.empty());
  TEST_CHECK(no_final.controller->expectations_satisfied());
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"StartFailureAndReadinessAreDeterministic",
       &StartFailureAndReadinessAreDeterministic},
      {"ExactPcmAndFiniteCreditAreDeterministic",
       &ExactPcmAndFiniteCreditAreDeterministic},
      {"ResultsLanguageAndContextRemainAsynchronousAndOrdered",
       &ResultsLanguageAndContextRemainAsynchronousAndOrdered},
      {"TerminalCallbacksRemainDistinct", &TerminalCallbacksRemainDistinct},
      {"TerminalCallbacksReleaseRetainedAudioAndCloseCommands",
       &TerminalCallbacksReleaseRetainedAudioAndCloseCommands},
      {"EndOfAudioSupportsDelayedFinalAndNoFinalProfiles",
       &EndOfAudioSupportsDelayedFinalAndNoFinalProfiles},
  };
  int failures = 0;
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      ++failures;
    }
    base::RunLoop().RunUntilIdle();
  }
  if (failures == 0) {
    std::cout << "Passed " << std::size(tests)
              << " scripted recognition backend tests." << std::endl;
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace
}  // namespace speech_harness

int main() {
  base::SingleThreadTaskExecutor task_executor;
  return speech_harness::RunTests();
}
