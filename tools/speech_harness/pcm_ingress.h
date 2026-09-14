#ifndef TOOLS_SPEECH_HARNESS_PCM_INGRESS_H_
#define TOOLS_SPEECH_HARNESS_PCM_INGRESS_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "base/memory/weak_ptr.h"
#include "base/sequence_checker.h"
#include "base/task/sequenced_task_runner.h"
#include "base/time/time.h"
#include "base/timer/timer.h"
#include "tools/speech_harness/recognition_backend.h"
#include "tools/speech_harness/streaming_types.h"

namespace speech_harness {

struct IngressAcceptResult {
  AudioSubmitStatus status = AudioSubmitStatus::kInvalid;
  uint64_t required_frames = 0;
  uint64_t writable_frames = 0;
  std::optional<SessionFrameIndex> first_session_frame;
  std::string diagnostic;
};

struct EndEpochAfterDropResult {
  BackendCommandStatus status = BackendCommandStatus::kProtocolError;
  std::optional<ExternalSourceRange> dropped_range;
  std::string diagnostic;
};

struct EndEpochImmediatelyResult {
  BackendCommandStatus status = BackendCommandStatus::kProtocolError;
  std::vector<SourceRange> discarded_ranges;
  std::string diagnostic;
};

enum class TerminalSourceBackpressureStatus {
  kResolved,
  kPendingExactRetry,
  kClosed,
  kProtocolError,
};

struct ResolveTerminalSourceBackpressureResult {
  TerminalSourceBackpressureStatus status =
      TerminalSourceBackpressureStatus::kProtocolError;
  std::optional<ExternalSourceRange> externally_discarded_range;
  std::string diagnostic;
};

enum class ContextBarrierDisposition {
  kResume,
  kAbort,
};

class PcmIngressObserver {
 public:
  virtual ~PcmIngressObserver() = default;

  virtual void OnIngressWritable(uint64_t writable_frames) = 0;
  // Called synchronously at the audio-acceptance linearization point before
  // ownership transfers. Returning false rejects the frame without consuming
  // it and fails the bounded provenance contract.
  virtual bool OnIngressAudioAccepted(SourceRange range);
  virtual bool OnIngressAudioSubmitted(SourceRange range);
  virtual void OnIngressBackendError(BackendError error) = 0;
  virtual void OnIngressSourceBoundaryAccepted(SourceBoundary boundary) = 0;
  virtual void OnIngressEndOfAudioAccepted(int64_t accepted_at_ns) = 0;
};

class PcmIngress {
 public:
  PcmIngress(PcmStreamDescriptor descriptor,
             uint64_t max_queued_frames,
             base::TimeDelta backend_stall_timeout,
             BackendCapabilities backend_capabilities,
             RecognitionBackend* backend,
             PcmIngressObserver* observer);
  PcmIngress(const PcmIngress&) = delete;
  PcmIngress& operator=(const PcmIngress&) = delete;
  ~PcmIngress();

  TypeValidationResult configuration_validation() const;

  BackendCommandResult OpenEpoch(SourceEpochId source_epoch,
                                 SourceEpochTiming timing);
  BackendCommandResult CloseEpoch(SourceEpochId source_epoch);
  // Atomically validates and closes the active epoch, then queues its
  // preserved-backend boundary. An earlier context barrier remains ordered
  // ahead of this boundary; no half-closed epoch is observable on rejection.
  BackendCommandResult CloseEpochAndQueueSourceBoundary(
      SourceEpochId source_epoch,
      SourceBoundaryReason reason);
  EndEpochAfterDropResult EndEpochAfterExternalDrop(
      const PcmAudioFrame& blocked_frame);
  // Discards accepted-but-unsent PCM from the active epoch and atomically
  // queues a source-error boundary behind any already-submitted audio and an
  // earlier context barrier. Submitted PCM remains valid backend work.
  EndEpochImmediatelyResult EndEpochImmediatelyForSourceError(
      SourceEpochId source_epoch);
  // Resolves source-side pressure before EOF or source-error policy executes.
  // A bare writable request is cancelled. Clean EOF preserves an exact blocked
  // retry; source errors may abandon it as an external, never-accepted range.
  ResolveTerminalSourceBackpressureResult ResolveTerminalSourceBackpressure(
      bool discard_blocked_submission);
  BackendCommandResult QueueSourceBoundary(SourceBoundaryReason reason);
  // Takes ownership of frame->samples only when the returned status is
  // kAccepted. Every other status leaves the frame untouched for exact retry.
  IngressAcceptResult Accept(PcmAudioFrame* frame);
  // Arms one level-triggered posted notification without requiring a source to
  // allocate PCM outside the aggregate budget merely to establish pressure.
  BackendCommandResult RequestWritableNotification(uint64_t required_frames);
  // Places the update after all PCM accepted so far. PCM accepted after this
  // call remains bounded in ingress but cannot reach the backend until the
  // matching asynchronous result is resolved.
  BackendCommandResult QueueContextUpdate(RecognitionContextUpdate update);
  BackendCommandResult ResolveContextUpdate(
      const ContextUpdateResult& result,
      ContextBarrierDisposition disposition);

  void OnBackendWritable(uint64_t writable_frames);
  BackendCommandResult RequestEndOfAudio();
  std::vector<SourceRange> AbortAndTakeDiscardedRanges();

  const PcmStreamDescriptor& descriptor() const { return descriptor_; }
  uint64_t max_queued_frames() const { return max_queued_frames_; }
  uint64_t queued_frames() const { return queued_frames_; }
  uint64_t backend_retained_frames() const {
    return backend_retained_frames_;
  }
  uint64_t buffered_frames() const { return allocated_audio_frames_; }
  uint64_t writable_frames() const;
  SessionFrameIndex next_session_frame() const {
    return next_session_frame_;
  }
  bool accepting_audio() const {
    return !end_of_audio_requested_ && !backend_failed_ && !aborted_;
  }
  bool epoch_open() const { return epoch_open_; }
  std::optional<SourceEpochId> open_source_epoch() const {
    return epoch_open_ ? std::optional<SourceEpochId>(current_source_epoch_)
                       : std::nullopt;
  }
  bool end_of_audio_accepted() const { return end_of_audio_accepted_; }
  bool has_blocked_submission() const { return blocked_submission_.has_value(); }
  const std::optional<BackendError>& backend_failure() const {
    return backend_failure_;
  }

 private:
  struct QueueEntry {
    SourceEpochId source_epoch = 0;
    uint64_t first_epoch_frame = 0;
    uint64_t frame_count = 0;
    std::shared_ptr<const std::vector<int16_t>> samples;
    size_t first_sample = 0;
    uint64_t capture_base_epoch_frame = 0;
    std::optional<int64_t> capture_base_time_ns;
    SessionFrameIndex first_session_frame = 0;
    int64_t ingress_accepted_at_ns = 0;
  };

  struct BlockedSubmission {
    SourceEpochId source_epoch = 0;
    uint64_t first_epoch_frame = 0;
    uint64_t frame_count = 0;
    uint64_t required_storage_frames = 0;
    std::weak_ptr<const std::vector<int16_t>> samples;
    std::optional<int64_t> capture_time_ns;
  };

  struct AudioAllocation {
    std::weak_ptr<const std::vector<int16_t>> samples;
    uint64_t charged_frames = 0;
  };

  struct ContextBarrier {
    RecognitionContextUpdate update;
    SessionFrameIndex next_session_frame = 0;
  };

  enum class BackendStallKind {
    kQueuedHead,
    kSourceWritableRequest,
    kContextBarrier,
  };

  struct BackendStallRange {
    BackendStallKind kind = BackendStallKind::kQueuedHead;
    SourceEpochId source_epoch = 0;
    uint64_t first_epoch_frame = 0;
    uint64_t frame_count = 0;
    SessionFrameIndex first_session_frame = 0;
    uint64_t control_id = 0;

    bool Matches(const BackendStallRange& other) const {
      return kind == other.kind && source_epoch == other.source_epoch &&
             first_epoch_frame == other.first_epoch_frame &&
             frame_count == other.frame_count &&
             first_session_frame == other.first_session_frame &&
             control_id == other.control_id;
    }
  };

  TypeValidationResult ValidateContinuityAndTimestamp(
      const PcmAudioFrame& frame) const;
  std::optional<int64_t> CaptureTimeForEntry(
      const QueueEntry& entry) const;
  std::optional<BackendAudioFrame> BuildBackendFrame(
      const QueueEntry& entry,
      uint64_t frame_count) const;
  void PumpBackend();
  void CollectReleasedAudioAllocations();
  void MaybeSubmitContextUpdate();
  void MaybeSubmitSourceBoundary();
  void MaybeSendEndOfAudio();
  uint64_t RequiredBackendHeadFrames() const;
  std::optional<BackendStallRange> CurrentBackendStallRange() const;
  void UpdateBackendStallTimer();
  void OnBackendStallTimeout();
  void MaybeScheduleWritableNotification();
  void DeliverWritableNotification(uint64_t notification_generation);
  void ScheduleBackendError(ErrorCode code, std::string diagnostic);
  void DeliverBackendError(uint64_t notification_generation,
                           BackendError error);
  void ScheduleSourceBoundaryAccepted(SourceBoundary boundary);
  void DeliverSourceBoundaryAccepted(uint64_t notification_generation,
                                     SourceBoundary boundary);
  void ScheduleEndOfAudioAccepted(int64_t accepted_at_ns);
  void DeliverEndOfAudioAccepted(uint64_t notification_generation,
                                 int64_t accepted_at_ns);

  const PcmStreamDescriptor descriptor_;
  const uint64_t max_queued_frames_;
  const uint64_t max_backend_submission_frames_;
  const uint64_t backend_audio_capacity_frames_;
  const bool backend_supports_context_updates_;
  const bool backend_supports_source_boundaries_;
  const base::TimeDelta backend_stall_timeout_;
  RecognitionBackend* const backend_;
  PcmIngressObserver* const observer_;
  const scoped_refptr<base::SequencedTaskRunner> task_runner_;
  TypeValidationResult configuration_validation_;

  uint64_t backend_writable_frames_ = 0;
  uint64_t backend_retained_frames_ = 0;
  uint64_t queued_frames_ = 0;
  uint64_t allocated_audio_frames_ = 0;
  SessionFrameIndex next_session_frame_ = 0;
  std::deque<QueueEntry> queue_;
  std::deque<AudioAllocation> audio_allocations_;
  std::optional<ContextBarrier> pending_context_barrier_;
  std::optional<ContextBarrier> context_barrier_in_flight_;
  std::optional<SourceBoundary> pending_source_boundary_;
  std::optional<SourceBoundary> accepted_source_boundary_;

  bool epoch_open_ = false;
  bool have_source_epoch_ = false;
  SourceEpochId current_source_epoch_ = 0;
  SourceEpochId last_source_epoch_ = 0;
  std::optional<SourceEpochId> last_boundary_epoch_;
  SourceEpochTiming current_epoch_timing_;
  uint64_t next_epoch_frame_ = 0;
  std::optional<int64_t> epoch_capture_start_ns_;
  std::optional<int64_t> last_capture_time_ns_;

  bool end_of_audio_requested_ = false;
  bool aborted_ = false;
  bool end_of_audio_accepted_ = false;
  bool backend_failed_ = false;
  std::optional<BackendError> backend_failure_;
  bool backend_abort_sent_ = false;
  bool backend_call_in_progress_ = false;
  bool synchronous_backend_callback_ = false;
  std::optional<BlockedSubmission> blocked_submission_;
  std::optional<uint64_t> requested_writable_frames_;
  bool writable_notification_pending_ = false;
  bool writable_notification_delivered_ = false;
  bool end_of_audio_notification_pending_ = false;
  uint64_t notification_generation_ = 0;
  std::optional<BackendStallRange> backend_stall_range_;
  base::OneShotTimer backend_stall_timer_;

  SEQUENCE_CHECKER(sequence_checker_);
  base::WeakPtrFactory<PcmIngress> weak_factory_{this};
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_PCM_INGRESS_H_
