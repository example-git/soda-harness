#ifndef TOOLS_SPEECH_HARNESS_SCRIPTED_RECOGNITION_BACKEND_H_
#define TOOLS_SPEECH_HARNESS_SCRIPTED_RECOGNITION_BACKEND_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "base/memory/scoped_refptr.h"
#include "tools/speech_harness/recognition_backend.h"

namespace base {
class SequencedTaskRunner;
}

namespace speech_harness {

struct ScriptedExpectedAudio {
  SourceEpochId source_epoch = 0;
  uint64_t first_epoch_frame = 0;
  SessionFrameIndex first_session_frame = 0;
  std::optional<int64_t> capture_time_ns;
  std::vector<int16_t> interleaved_samples;
};

struct ScriptedExpectedContext {
  RecognitionContextUpdate update;
  BackendCommandResult command_result{BackendCommandStatus::kAccepted, {}};
};

struct ScriptedExpectedSourceBoundary {
  SourceBoundary boundary;
  BackendCommandResult command_result{BackendCommandStatus::kAccepted, {}};
};

struct ScriptedExpectedEndOfAudio {
  EndOfAudioResult result{EndOfAudioStatus::kAccepted, {}};
};

struct ScriptedExpectedAbort {};

using ScriptedBackendExpectation =
    std::variant<ScriptedExpectedAudio,
                 ScriptedExpectedContext,
                 ScriptedExpectedSourceBoundary,
                 ScriptedExpectedEndOfAudio,
                 ScriptedExpectedAbort>;

struct ScriptedBackendScript {
  BackendStartResult start_result{BackendStartStatus::kPending, {}};
  std::optional<RecognitionBackendOptions> expected_start_options;
  BackendCapabilities capabilities;
  std::vector<ScriptedBackendExpectation> expectations;
};

struct ScriptedBackendPair;

class ScriptedBackendController {
 public:
  struct State;

  ScriptedBackendController(const ScriptedBackendController&) = delete;
  ScriptedBackendController& operator=(const ScriptedBackendController&) =
      delete;
  ~ScriptedBackendController();

  bool PostReady();
  bool PostReadyForTokenForTesting(BackendStreamToken token);
  bool ReleaseAudio(uint64_t frames);
  bool PostResults(std::vector<BackendRecognitionResult> results);
  bool PostNoMatch(BackendNoMatchEvent no_match);
  bool PostLanguage(BackendLanguageUpdate language);
  bool PostContextResult(ContextUpdateResult result);
  bool PostError(BackendError error);
  bool PostStopped(BackendStopEvent stop);
  bool PostDisconnected();

  bool expectations_satisfied() const;
  bool failed() const;
  std::string diagnostic() const;
  uint64_t writable_frames() const;
  size_t retained_submission_count() const;

 private:
  explicit ScriptedBackendController(std::shared_ptr<State> state);

  const std::shared_ptr<State> state_;

  friend struct ScriptedBackendPair;
  friend ScriptedBackendPair CreateScriptedRecognitionBackend(
      ScriptedBackendScript,
      scoped_refptr<base::SequencedTaskRunner>);
};

struct ScriptedBackendPair {
  std::unique_ptr<RecognitionBackend> backend;
  std::shared_ptr<ScriptedBackendController> controller;
};

ScriptedBackendPair CreateScriptedRecognitionBackend(
    ScriptedBackendScript script,
    scoped_refptr<base::SequencedTaskRunner> callback_task_runner);

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_SCRIPTED_RECOGNITION_BACKEND_H_
