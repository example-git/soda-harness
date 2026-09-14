#ifndef TOOLS_SPEECH_HARNESS_RECOGNITION_SESSION_COORDINATOR_H_
#define TOOLS_SPEECH_HARNESS_RECOGNITION_SESSION_COORDINATOR_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "base/functional/callback.h"
#include "base/memory/weak_ptr.h"
#include "base/task/sequenced_task_runner.h"
#include "base/time/time.h"
#include "tools/speech_harness/live_caption_stabilizer.h"
#include "tools/speech_harness/pcm_source_session.h"
#include "tools/speech_harness/recognition_backend.h"
#include "tools/speech_harness/streaming_event.h"
#include "tools/speech_harness/translated_caption_surface.h"

namespace speech_harness {

enum class SinkDeliveryResult {
  kDelivered,
  kDisconnected,
  kDeadline,
  kFailed,
};

struct TextSurfaceFailure {
  ErrorScope scope = ErrorScope::kOutput;
  ErrorCode code = ErrorCode::kOutputWriteFailed;
  CompletionActor initiating_actor = CompletionActor::kOutputSink;
  std::string diagnostic;
  std::vector<SourceRange> source_ranges;
};

using TextSurfaceFailureCallback =
    base::RepeatingCallback<void(TextSurfaceFailure)>;

class TextSurfaceSink {
 public:
  virtual ~TextSurfaceSink() = default;

  // Called before startup. Transforming sinks use this posted callback to
  // report a typed, surface-local failure without gaining authority over the
  // shared recognition session. Plain output sinks may ignore it.
  virtual void SetSurfaceFailureCallback(TextSurfaceFailureCallback callback) {}

  virtual SinkDeliveryResult OnCanonicalEvent(
      std::shared_ptr<const CanonicalEvent> event) = 0;
};

struct SessionCoordinatorOptions {
  SessionId session_id = 0;
  RecognitionBackendOptions backend_options;
  uint64_t max_queued_audio_frames = 0;
  base::TimeDelta backend_stall_timeout;
  base::TimeDelta finalization_timeout;
  base::TimeDelta reconnect_timeout;
  base::TimeDelta terminal_output_timeout;
  SourceEofPolicy source_eof_policy = SourceEofPolicy::kStopAndDrain;
  SourceErrorPolicy source_error_policy = SourceErrorPolicy::kAbortSession;
  ReconnectTimeoutAction reconnect_timeout_action =
      ReconnectTimeoutAction::kStopAndDrain;
  QueueLimits backend_callback_queue;
  size_t max_accepted_source_ranges = 0;
  size_t max_submitted_source_ranges = 0;
  size_t max_discarded_source_ranges = 0;
};

struct SurfaceQueueStats {
  size_t high_water_events = 0;
  size_t high_water_bytes = 0;
  bool overflowed = false;
};

// Owner-sequenced coordinator for one compatible recognition backend stream.
// Backend callbacks enter a bounded mailbox and are drained asynchronously;
// every selected raw surface has an independent bounded sink runner.
class RecognitionSessionCoordinator : public PcmSourceSession {
 public:
  RecognitionSessionCoordinator(
      SessionCoordinatorOptions options,
      std::unique_ptr<RecognitionBackend> backend);
  RecognitionSessionCoordinator(const RecognitionSessionCoordinator&) = delete;
  RecognitionSessionCoordinator& operator=(
      const RecognitionSessionCoordinator&) = delete;
  ~RecognitionSessionCoordinator() override;

  TypeValidationResult configuration_validation() const;
  TypeValidationResult AttachRawSurface(
      RawTextSurfaceOptions options,
      std::shared_ptr<TextSurfaceSink> sink,
      scoped_refptr<base::SequencedTaskRunner> sink_task_runner);
  TypeValidationResult AttachCaptionSurface(
      CaptionTextSurfaceOptions options,
      std::shared_ptr<TextSurfaceSink> sink,
      scoped_refptr<base::SequencedTaskRunner> sink_task_runner);
  TypeValidationResult AttachTranslatedCaptionSurface(
      TranslatedCaptionSurfaceOptions options,
      std::unique_ptr<Translator> translator,
      std::shared_ptr<TextSurfaceSink> sink,
      scoped_refptr<base::SequencedTaskRunner> sink_task_runner);
  BackendStartResult Start();
  SessionCommandResult StopAndDrain();
  SessionCommandResult Abort();
  SessionCommandResult SurfaceStopAndDrain(SurfaceId surface_id);
  SessionCommandResult SurfaceDetach(SurfaceId surface_id);
  BackendCommandResult UpdateContext(RecognitionContextUpdate update);
  BackendCommandResult UpdateTranslationTarget(SurfaceId surface_id,
                                               std::string target_language);
  BackendCommandResult SetTranslationEnabled(SurfaceId surface_id,
                                             bool enabled);

  // PcmSourceSession implementation. All source PCM and lifecycle transitions
  // pass through these methods so malformed input and EOF cannot bypass the
  // startup-selected coordinator policies.
  base::WeakPtr<PcmSourceSession> GetWeakPtr() override;
  const PcmStreamDescriptor& pcm_descriptor() const override;
  uint64_t max_queued_audio_frames() const override;
  bool ready_for_source() const override;
  SourceEofPolicy source_eof_policy() const override;
  SourceErrorPolicy source_error_policy() const override;
  BackendCommandResult SetSourceReadyCallback(
      PcmSourceReadyCallback callback) override;
  SessionCommandResult FailSourceAdapterStartup(
      std::string diagnostic) override;
  SessionCommandResult FailSourceAdapterRuntime(
      ErrorCode code,
      std::string diagnostic) override;
  BackendCommandResult OpenSourceEpoch(SourceEpochId source_epoch,
                                       SourceEpochTiming timing) override;
  IngressAcceptResult SubmitAudio(PcmAudioFrame* frame) override;
  uint64_t writable_audio_frames() const override;
  BackendCommandResult RequestAudioWritableNotification(
      uint64_t required_frames) override;
  SessionCommandResult HandleSourceEnd(SourceEpochId ending_epoch,
                                       bool clean,
                                       std::string reason) override;
  SessionCommandResult HandleSourceError(SourceEpochId source_epoch,
                                         ErrorCode code,
                                         std::string diagnostic) override;
  SessionCommandResult BeginReconnectWait(SourceEpochId ending_epoch,
                                          bool clean,
                                          std::string reason);
  SessionCommandResult ReconnectSource(SourceEpochId source_epoch,
                                       SourceEpochTiming timing);
  void SetIngressWritableCallback(
      base::RepeatingCallback<void(uint64_t)> callback) override;
  void SetSourceEpochReadyCallback(
      PcmSourceEpochReadyCallback callback) override;

  SessionCoordinatorState state() const;
  bool backend_ready() const;
  // Read-only low-level state exposure for focused core tests. Production
  // sources use PcmSourceSession and cannot mutate ingress directly.
  const PcmIngress* pcm_ingress_for_testing() const;

  std::optional<BackendError> backend_failure() const;
  std::optional<ErrorCode> surface_failure(SurfaceId surface_id) const;
  std::optional<SurfaceQueueStats> surface_queue_stats(
      SurfaceId surface_id) const;
  std::optional<TerminalJournalRecord> surface_terminal_error(
      SurfaceId surface_id) const;
  std::optional<TerminalJournalRecord> surface_completion(
      SurfaceId surface_id) const;
  std::optional<TerminalJournalRecord> session_terminal_error() const;
  std::optional<TerminalJournalRecord> session_completion() const;
  size_t backend_callback_high_water_events() const;
  size_t backend_callback_high_water_bytes() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
  // Keep last so endpoint invalidation precedes destruction of impl_.
  base::WeakPtrFactory<RecognitionSessionCoordinator> weak_factory_{this};
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_RECOGNITION_SESSION_COORDINATOR_H_
