#ifndef TOOLS_SPEECH_HARNESS_RECOGNITION_BACKEND_H_
#define TOOLS_SPEECH_HARNESS_RECOGNITION_BACKEND_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "tools/speech_harness/streaming_types.h"

namespace speech_harness {

struct BackendCapabilities {
  uint64_t max_submission_frames = 0;
  uint64_t audio_capacity_frames = 0;
  uint64_t initial_writable_frames = 0;
  bool supports_context_updates = false;
  bool supports_source_boundaries = false;
  bool reports_result_timing = false;
  bool reports_language = false;
  bool reports_speech_activity = false;
  uint32_t max_alternatives = 1;
};

enum class BackendStartStatus {
  kPending,
  kUnsupported,
  kRejected,
};

struct BackendStartResult {
  BackendStartStatus status = BackendStartStatus::kRejected;
  std::string diagnostic;
};

// Immutable audio storage may be shared by ingress and backend staging without
// duplicating the PCM allocation. A backend returning kAccepted may retain the
// storage; a backend returning any other status must not retain it.
struct BackendAudioFrame {
  SourceEpochId source_epoch = 0;
  uint64_t first_epoch_frame = 0;
  uint64_t frame_count = 0;
  std::shared_ptr<const std::vector<int16_t>> samples;
  size_t first_sample = 0;
  std::optional<int64_t> capture_time_ns;
  SessionFrameIndex first_session_frame = 0;
  int64_t ingress_accepted_at_ns = 0;
};

enum class SourceBoundaryReason {
  kCleanEof,
  kReconnect,
  kDiscontinuity,
  kSourceError,
};

struct SourceBoundary {
  SourceEpochId ending_epoch = 0;
  SessionFrameIndex next_session_frame = 0;
  SourceBoundaryReason reason = SourceBoundaryReason::kCleanEof;
};

// Every callback is asynchronous: implementations post it after the backend
// method that caused it has returned. The client drops callbacks carrying a
// stale stream token. Backends keep only the weak endpoint supplied to Start,
// so destruction cannot leave a dangling callback target.
class RecognitionBackendClient {
 public:
  virtual ~RecognitionBackendClient() = default;

  virtual void OnBackendReady(BackendStreamToken token,
                              BackendCapabilities capabilities) = 0;
  // Reports absolute adapter capacity. Before increasing this value, the
  // backend must release shared PCM storage for the corresponding completed
  // frames. It also re-emits the current value after dropping shared storage
  // when credit itself did not change. Notifications are asynchronous and must
  // not run inside a backend method call.
  virtual void OnBackendWritable(BackendStreamToken token,
                                 uint64_t writable_frames) = 0;
  virtual void OnBackendResults(
      BackendStreamToken token,
      std::vector<BackendRecognitionResult> results) = 0;
  virtual void OnBackendNoMatch(BackendStreamToken token,
                                BackendNoMatchEvent no_match) = 0;
  virtual void OnBackendLanguage(BackendStreamToken token,
                                 BackendLanguageUpdate language) = 0;
  virtual void OnBackendContextUpdated(BackendStreamToken token,
                                       ContextUpdateResult result) = 0;
  virtual void OnBackendError(BackendStreamToken token,
                              BackendError error) = 0;
  virtual void OnBackendStopped(BackendStreamToken token,
                                BackendStopEvent stop) = 0;
  virtual void OnBackendDisconnected(BackendStreamToken token) = 0;
};

class RecognitionBackend {
 public:
  RecognitionBackend() = default;
  RecognitionBackend(const RecognitionBackend&) = delete;
  RecognitionBackend& operator=(const RecognitionBackend&) = delete;
  virtual ~RecognitionBackend() = default;

  virtual BackendStartResult Start(
      const RecognitionBackendOptions& options,
      BackendStreamToken token,
      std::weak_ptr<RecognitionBackendClient> client) = 0;
  // kAccepted transfers the described frame range. Application-owned adapter
  // staging must retain this shared storage, not copy PCM into an untracked
  // queue, and must charge it against advertised audio capacity. The adapter
  // may drop the storage immediately only after an external backend API has
  // synchronously accepted or copied the audio. Every other result retains no
  // storage.
  virtual AudioSubmitResult SubmitAudio(const BackendAudioFrame& frame) = 0;
  virtual BackendCommandResult UpdateContext(
      RecognitionContextUpdate update) = 0;
  virtual BackendCommandResult SourceBoundaryBarrier(
      SourceBoundary boundary) = 0;
  virtual EndOfAudioResult EndOfAudio() = 0;
  virtual void Abort() = 0;
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_RECOGNITION_BACKEND_H_
