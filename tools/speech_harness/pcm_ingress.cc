#include "tools/speech_harness/pcm_ingress.h"

#include <algorithm>
#include <bit>
#include <utility>

#include "base/check.h"
#include "base/functional/bind.h"
#include "base/location.h"
#include "base/numerics/checked_math.h"
#include "base/time/time.h"

namespace speech_harness {
namespace {

TypeValidationResult InvalidConfiguration(std::string diagnostic) {
  return {TypeValidationStatus::kInvalidArgument, std::move(diagnostic)};
}

std::optional<int64_t> AddFrameDuration(int64_t start_ns,
                                        uint64_t frame_count,
                                        uint32_t sample_rate_hz) {
  if (sample_rate_hz == 0) {
    return std::nullopt;
  }
  const uint64_t whole_seconds = frame_count / sample_rate_hz;
  const uint64_t remainder = frame_count % sample_rate_hz;

  base::CheckedNumeric<int64_t> result(start_ns);
  result += base::CheckedNumeric<int64_t>(whole_seconds) * 1000000000;
  result += static_cast<int64_t>((remainder * 1000000000ULL) /
                                 sample_rate_hz);
  if (!result.IsValid()) {
    return std::nullopt;
  }
  return result.ValueOrDie();
}

uint64_t SignedDistance(int64_t left, int64_t right) {
  constexpr uint64_t kSignBit = uint64_t{1} << 63;
  const uint64_t ordered_left = std::bit_cast<uint64_t>(left) ^ kSignBit;
  const uint64_t ordered_right = std::bit_cast<uint64_t>(right) ^ kSignBit;
  return ordered_left >= ordered_right ? ordered_left - ordered_right
                                       : ordered_right - ordered_left;
}

bool IsValidSourceBoundaryReason(SourceBoundaryReason reason) {
  switch (reason) {
    case SourceBoundaryReason::kCleanEof:
    case SourceBoundaryReason::kReconnect:
    case SourceBoundaryReason::kDiscontinuity:
    case SourceBoundaryReason::kSourceError:
      return true;
  }
  return false;
}

}  // namespace

bool PcmIngressObserver::OnIngressAudioAccepted(SourceRange range) {
  return true;
}

bool PcmIngressObserver::OnIngressAudioSubmitted(SourceRange range) {
  return true;
}

PcmIngress::PcmIngress(PcmStreamDescriptor descriptor,
                       uint64_t max_queued_frames,
                       base::TimeDelta backend_stall_timeout,
                       BackendCapabilities backend_capabilities,
                       RecognitionBackend* backend,
                       PcmIngressObserver* observer)
    : descriptor_(std::move(descriptor)),
      max_queued_frames_(max_queued_frames),
      max_backend_submission_frames_(
          backend_capabilities.max_submission_frames),
      backend_audio_capacity_frames_(backend_capabilities.audio_capacity_frames),
      backend_supports_context_updates_(
          backend_capabilities.supports_context_updates),
      backend_supports_source_boundaries_(
          backend_capabilities.supports_source_boundaries),
      backend_stall_timeout_(backend_stall_timeout),
      backend_(backend),
      observer_(observer),
      task_runner_(base::SequencedTaskRunner::GetCurrentDefault()),
      configuration_validation_(ValidateV1PcmCapabilities(descriptor_)),
      backend_writable_frames_(backend_capabilities.initial_writable_frames) {
  CHECK(task_runner_);
  if (!configuration_validation_.ok()) {
    return;
  }
  base::CheckedNumeric<size_t> max_queued_bytes(max_queued_frames_);
  max_queued_bytes *= descriptor_.channel_count;
  max_queued_bytes *= sizeof(int16_t);
  if (max_queued_frames_ == 0 || !max_queued_bytes.IsValid()) {
    configuration_validation_ = InvalidConfiguration(
        "PCM ingress queue capacity is zero or overflows its byte bound.");
  } else if (max_backend_submission_frames_ == 0) {
    configuration_validation_ = InvalidConfiguration(
        "Backend maximum audio submission must be positive.");
  } else if (backend_audio_capacity_frames_ == 0 ||
             backend_writable_frames_ > backend_audio_capacity_frames_) {
    configuration_validation_ = InvalidConfiguration(
        "Backend audio credits are zero or exceed their finite capacity.");
  } else if (!backend_stall_timeout_.is_positive() ||
             backend_stall_timeout_.is_inf()) {
    configuration_validation_ = InvalidConfiguration(
        "Backend stall timeout must be finite and positive.");
  } else if (!backend_ || !observer_) {
    configuration_validation_ = InvalidConfiguration(
        "PCM ingress requires a backend and an observer.");
  }
}

PcmIngress::~PcmIngress() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
}

TypeValidationResult PcmIngress::configuration_validation() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  return configuration_validation_;
}

BackendCommandResult PcmIngress::OpenEpoch(SourceEpochId source_epoch,
                                           SourceEpochTiming timing) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!configuration_validation_.ok()) {
    return {BackendCommandStatus::kProtocolError,
            configuration_validation_.diagnostic};
  }
  if (end_of_audio_requested_ || backend_failed_ || aborted_) {
    return {BackendCommandStatus::kClosed,
            "PCM ingress no longer accepts source epochs."};
  }
  if (epoch_open_) {
    return {BackendCommandStatus::kProtocolError,
            "A source epoch is already open."};
  }
  if (!queue_.empty() || pending_context_barrier_.has_value() ||
      context_barrier_in_flight_.has_value() ||
      pending_source_boundary_.has_value() ||
      accepted_source_boundary_.has_value()) {
    return {BackendCommandStatus::kProtocolError,
            "A new epoch cannot overtake old audio or its posted source "
            "barrier."};
  }
  if (have_source_epoch_ && last_boundary_epoch_ != last_source_epoch_) {
    return {BackendCommandStatus::kProtocolError,
            "A preserved backend requires an accepted source boundary before "
            "a new epoch."};
  }
  if (have_source_epoch_ && source_epoch <= last_source_epoch_) {
    return {BackendCommandStatus::kProtocolError,
            "Source epoch identifiers must increase monotonically."};
  }
  TypeValidationResult timing_result = ValidateSourceEpochTiming(timing);
  if (!timing_result.ok()) {
    return {BackendCommandStatus::kProtocolError, timing_result.diagnostic};
  }

  epoch_open_ = true;
  have_source_epoch_ = true;
  current_source_epoch_ = source_epoch;
  last_source_epoch_ = source_epoch;
  current_epoch_timing_ = std::move(timing);
  next_epoch_frame_ = 0;
  epoch_capture_start_ns_.reset();
  last_capture_time_ns_.reset();
  return {BackendCommandStatus::kAccepted, {}};
}

BackendCommandResult PcmIngress::CloseEpoch(SourceEpochId source_epoch) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!epoch_open_) {
    return {BackendCommandStatus::kClosed, "No source epoch is open."};
  }
  if (source_epoch != current_source_epoch_) {
    return {BackendCommandStatus::kProtocolError,
            "Cannot close a different source epoch."};
  }
  if (blocked_submission_.has_value() ||
      requested_writable_frames_.has_value()) {
    return {BackendCommandStatus::kProtocolError,
            "Resolve the pending source backpressure operation before closing "
            "its epoch."};
  }
  epoch_open_ = false;
  return {BackendCommandStatus::kAccepted, {}};
}

BackendCommandResult PcmIngress::CloseEpochAndQueueSourceBoundary(
    SourceEpochId source_epoch,
    SourceBoundaryReason reason) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!configuration_validation_.ok()) {
    return {BackendCommandStatus::kProtocolError,
            configuration_validation_.diagnostic};
  }
  if (!epoch_open_) {
    return {BackendCommandStatus::kClosed, "No source epoch is open."};
  }
  if (source_epoch != current_source_epoch_) {
    return {BackendCommandStatus::kProtocolError,
            "Cannot close a different source epoch."};
  }
  if (blocked_submission_.has_value() ||
      requested_writable_frames_.has_value()) {
    return {BackendCommandStatus::kProtocolError,
            "Resolve the pending source backpressure operation before closing "
            "its epoch."};
  }
  if (end_of_audio_requested_ || backend_failed_ || aborted_) {
    return {BackendCommandStatus::kClosed,
            "PCM ingress cannot queue this source boundary."};
  }
  if (!IsValidSourceBoundaryReason(reason)) {
    return {BackendCommandStatus::kProtocolError,
            "Source-boundary reason enum is invalid."};
  }
  if (!backend_supports_source_boundaries_) {
    return {BackendCommandStatus::kUnsupported,
            "Backend does not support source-boundary barriers."};
  }
  if (pending_source_boundary_.has_value() ||
      accepted_source_boundary_.has_value() ||
      last_boundary_epoch_ == last_source_epoch_) {
    return {BackendCommandStatus::kProtocolError,
            "This source epoch already has a pending or accepted boundary."};
  }

  epoch_open_ = false;
  pending_source_boundary_ =
      SourceBoundary{last_source_epoch_, next_session_frame_, reason};
  PumpBackend();
  return {BackendCommandStatus::kAccepted, {}};
}

EndEpochAfterDropResult PcmIngress::EndEpochAfterExternalDrop(
    const PcmAudioFrame& blocked_frame) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!configuration_validation_.ok()) {
    return {BackendCommandStatus::kProtocolError, std::nullopt,
            configuration_validation_.diagnostic};
  }
  if (!epoch_open_ || !blocked_submission_.has_value()) {
    return {BackendCommandStatus::kClosed, std::nullopt,
            "No open epoch has a backpressured submission to abandon."};
  }
  if (blocked_frame.source_epoch != blocked_submission_->source_epoch ||
      blocked_frame.first_frame_index !=
          blocked_submission_->first_epoch_frame ||
      blocked_frame.frame_count != blocked_submission_->frame_count ||
      blocked_submission_->samples.lock() != blocked_frame.samples ||
      blocked_frame.capture_time_ns !=
          blocked_submission_->capture_time_ns) {
    return {BackendCommandStatus::kProtocolError, std::nullopt,
            "External drop must identify the exact blocked PCM payload."};
  }

  base::CheckedNumeric<uint64_t> end_epoch_frame(
      blocked_frame.first_frame_index);
  end_epoch_frame += blocked_frame.frame_count;
  if (!end_epoch_frame.IsValid()) {
    return {BackendCommandStatus::kProtocolError, std::nullopt,
            "Blocked external PCM range overflowed."};
  }
  ExternalSourceRange dropped;
  dropped.source_epoch = blocked_frame.source_epoch;
  dropped.first_epoch_frame = blocked_frame.first_frame_index;
  dropped.end_epoch_frame = end_epoch_frame.ValueOrDie();
  if (blocked_frame.capture_time_ns.has_value()) {
    dropped.capture_start_ns = blocked_frame.capture_time_ns;
    dropped.capture_end_ns = AddFrameDuration(
        *blocked_frame.capture_time_ns, blocked_frame.frame_count,
        descriptor_.sample_rate_hz);
    if (!dropped.capture_end_ns.has_value()) {
      return {BackendCommandStatus::kProtocolError, std::nullopt,
              "Blocked external PCM capture range overflowed."};
    }
  }

  blocked_submission_.reset();
  requested_writable_frames_.reset();
  writable_notification_pending_ = false;
  writable_notification_delivered_ = false;
  epoch_open_ = false;
  UpdateBackendStallTimer();
  return {BackendCommandStatus::kAccepted, std::move(dropped), {}};
}

ResolveTerminalSourceBackpressureResult
PcmIngress::ResolveTerminalSourceBackpressure(
    bool discard_blocked_submission) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!configuration_validation_.ok()) {
    return {TerminalSourceBackpressureStatus::kProtocolError, std::nullopt,
            configuration_validation_.diagnostic};
  }
  if (!epoch_open_ || end_of_audio_requested_ || backend_failed_ || aborted_) {
    return {TerminalSourceBackpressureStatus::kClosed, std::nullopt,
            "PCM ingress has no open source epoch to terminate."};
  }

  // A writable-interest request owns no PCM and can be cancelled at any
  // serialized source terminal boundary without creating a discarded range.
  requested_writable_frames_.reset();
  writable_notification_pending_ = false;
  writable_notification_delivered_ = false;
  if (!blocked_submission_.has_value()) {
    UpdateBackendStallTimer();
    return {TerminalSourceBackpressureStatus::kResolved, std::nullopt, {}};
  }
  if (!discard_blocked_submission) {
    return {TerminalSourceBackpressureStatus::kPendingExactRetry, std::nullopt,
            "Clean source EOF is waiting for the exact backpressured PCM "
            "submission to be retried."};
  }

  const BlockedSubmission& blocked = *blocked_submission_;
  base::CheckedNumeric<uint64_t> end_epoch_frame(blocked.first_epoch_frame);
  end_epoch_frame += blocked.frame_count;
  if (!end_epoch_frame.IsValid()) {
    return {TerminalSourceBackpressureStatus::kProtocolError, std::nullopt,
            "Blocked external PCM range overflowed."};
  }
  ExternalSourceRange dropped;
  dropped.source_epoch = blocked.source_epoch;
  dropped.first_epoch_frame = blocked.first_epoch_frame;
  dropped.end_epoch_frame = end_epoch_frame.ValueOrDie();
  if (blocked.capture_time_ns.has_value()) {
    dropped.capture_start_ns = blocked.capture_time_ns;
    dropped.capture_end_ns =
        AddFrameDuration(*blocked.capture_time_ns, blocked.frame_count,
                         descriptor_.sample_rate_hz);
    if (!dropped.capture_end_ns.has_value()) {
      return {TerminalSourceBackpressureStatus::kProtocolError, std::nullopt,
              "Blocked external PCM capture range overflowed."};
    }
  }

  blocked_submission_.reset();
  UpdateBackendStallTimer();
  return {TerminalSourceBackpressureStatus::kResolved, std::move(dropped), {}};
}

EndEpochImmediatelyResult PcmIngress::EndEpochImmediatelyForSourceError(
    SourceEpochId source_epoch) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!configuration_validation_.ok()) {
    return {BackendCommandStatus::kProtocolError, {},
            configuration_validation_.diagnostic};
  }
  if (!epoch_open_) {
    return {BackendCommandStatus::kClosed, {}, "No source epoch is open."};
  }
  if (source_epoch != current_source_epoch_) {
    return {BackendCommandStatus::kProtocolError, {},
            "Cannot end a different source epoch."};
  }
  if (blocked_submission_.has_value()) {
    return {BackendCommandStatus::kProtocolError, {},
            "Resolve the exact backpressured source payload before ending its "
            "epoch."};
  }
  if (end_of_audio_requested_ || backend_failed_ || aborted_) {
    return {BackendCommandStatus::kClosed, {},
            "PCM ingress cannot end this source epoch."};
  }
  if (!backend_supports_source_boundaries_) {
    return {BackendCommandStatus::kUnsupported, {},
            "Backend does not support source-error boundaries."};
  }
  if (pending_source_boundary_.has_value() ||
      accepted_source_boundary_.has_value() ||
      last_boundary_epoch_ == last_source_epoch_) {
    return {BackendCommandStatus::kProtocolError, {},
            "This source epoch already has a pending or accepted boundary."};
  }

  std::vector<SourceRange> discarded;
  discarded.reserve(queue_.size());
  for (const QueueEntry& entry : queue_) {
    if (entry.source_epoch != source_epoch) {
      return {BackendCommandStatus::kProtocolError, {},
              "Queued PCM spans an unexpected source epoch."};
    }
    SourceRange range;
    range.source_epoch = entry.source_epoch;
    range.first_epoch_frame = entry.first_epoch_frame;
    range.end_epoch_frame = range.first_epoch_frame + entry.frame_count;
    range.first_session_frame = entry.first_session_frame;
    range.end_session_frame = range.first_session_frame + entry.frame_count;
    if (entry.capture_base_time_ns.has_value()) {
      range.capture_start_ns = CaptureTimeForEntry(entry);
      range.capture_end_ns =
          range.end_epoch_frame >= entry.capture_base_epoch_frame
              ? AddFrameDuration(
                    *entry.capture_base_time_ns,
                    range.end_epoch_frame - entry.capture_base_epoch_frame,
                    descriptor_.sample_rate_hz)
              : std::nullopt;
      if (!range.capture_start_ns.has_value() ||
          !range.capture_end_ns.has_value()) {
        return {BackendCommandStatus::kProtocolError, {},
                "Queued PCM capture attribution overflowed."};
      }
      if (current_epoch_timing_.clock_correlation.has_value()) {
        range.capture_uncertainty_ns =
            current_epoch_timing_.clock_correlation->max_uncertainty_ns;
      }
    }
    if (!discarded.empty()) {
      SourceRange& previous = discarded.back();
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
        continue;
      }
    }
    discarded.push_back(std::move(range));
  }

  queue_.clear();
  queued_frames_ = 0;
  epoch_open_ = false;
  requested_writable_frames_.reset();
  writable_notification_pending_ = false;
  writable_notification_delivered_ = false;
  pending_source_boundary_ = SourceBoundary{
      last_source_epoch_, next_session_frame_, SourceBoundaryReason::kSourceError};
  CollectReleasedAudioAllocations();
  PumpBackend();
  if (backend_failed_) {
    return {BackendCommandStatus::kProtocolError, std::move(discarded),
            backend_failure_.has_value()
                ? backend_failure_->diagnostic
                : "Backend failed while ending the source epoch."};
  }
  return {BackendCommandStatus::kAccepted, std::move(discarded), {}};
}

BackendCommandResult PcmIngress::QueueSourceBoundary(
    SourceBoundaryReason reason) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (epoch_open_) {
    return {BackendCommandStatus::kProtocolError,
            "Close the source epoch before queuing its boundary."};
  }
  if (!configuration_validation_.ok()) {
    return {BackendCommandStatus::kProtocolError,
            configuration_validation_.diagnostic};
  }
  if (!have_source_epoch_ || end_of_audio_requested_ || backend_failed_ ||
      aborted_) {
    return {BackendCommandStatus::kClosed,
            "PCM ingress cannot queue this source boundary."};
  }
  if (!IsValidSourceBoundaryReason(reason)) {
    return {BackendCommandStatus::kProtocolError,
            "Source-boundary reason enum is invalid."};
  }
  if (!backend_supports_source_boundaries_) {
    return {BackendCommandStatus::kUnsupported,
            "Backend does not support source-boundary barriers."};
  }
  if (pending_source_boundary_.has_value() ||
      accepted_source_boundary_.has_value() ||
      last_boundary_epoch_ == last_source_epoch_) {
    return {BackendCommandStatus::kProtocolError,
            "This source epoch already has a pending or accepted boundary."};
  }
  pending_source_boundary_ =
      SourceBoundary{last_source_epoch_, next_session_frame_, reason};
  PumpBackend();
  return {BackendCommandStatus::kAccepted, {}};
}

IngressAcceptResult PcmIngress::Accept(PcmAudioFrame* frame) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!frame) {
    return {AudioSubmitStatus::kInvalid, 0, writable_frames(), std::nullopt,
            "PCM submission pointer is null."};
  }
  const PcmAudioFrame& candidate = *frame;
  if (!configuration_validation_.ok()) {
    return {AudioSubmitStatus::kInvalid, candidate.frame_count,
            writable_frames(), std::nullopt,
            configuration_validation_.diagnostic};
  }
  if (end_of_audio_requested_ || backend_failed_ || aborted_) {
    return {AudioSubmitStatus::kClosed, candidate.frame_count,
            writable_frames(), std::nullopt, "PCM ingress is closed."};
  }
  TypeValidationResult validation = ValidateContinuityAndTimestamp(candidate);
  if (!validation.ok()) {
    return {AudioSubmitStatus::kInvalid, candidate.frame_count,
            writable_frames(), std::nullopt, validation.diagnostic};
  }
  if (requested_writable_frames_.has_value() &&
      candidate.frame_count != *requested_writable_frames_) {
    return {AudioSubmitStatus::kProtocolError, candidate.frame_count,
            writable_frames(), std::nullopt,
            "A PCM submission cannot overtake a different pending writable "
            "request."};
  }
  if (blocked_submission_.has_value() &&
      (candidate.source_epoch != blocked_submission_->source_epoch ||
       candidate.first_frame_index !=
           blocked_submission_->first_epoch_frame ||
       candidate.frame_count != blocked_submission_->frame_count ||
       blocked_submission_->samples.lock() != candidate.samples ||
       candidate.capture_time_ns != blocked_submission_->capture_time_ns)) {
    return {AudioSubmitStatus::kProtocolError, candidate.frame_count,
            writable_frames(), std::nullopt,
            "A backpressured submission must retry the identical frame range, "
            "payload, and timestamp."};
  }
  base::CheckedNumeric<uint64_t> checked_sample_capacity(
      candidate.samples->capacity());
  if (!checked_sample_capacity.IsValid()) {
    return {AudioSubmitStatus::kInvalid, candidate.frame_count,
            writable_frames(), std::nullopt,
            "PCM allocation capacity cannot be represented safely."};
  }
  const uint64_t sample_capacity = checked_sample_capacity.ValueOrDie();
  const uint64_t required_storage_frames =
      sample_capacity / descriptor_.channel_count +
      (sample_capacity % descriptor_.channel_count != 0 ? 1 : 0);
  if (candidate.frame_count > max_queued_frames_ ||
      required_storage_frames > max_queued_frames_) {
    return {AudioSubmitStatus::kInvalid, candidate.frame_count,
            writable_frames(), std::nullopt,
            "PCM submission or retained allocation exceeds total ingress "
            "capacity."};
  }
  if (required_storage_frames > writable_frames()) {
    blocked_submission_ = BlockedSubmission{
        candidate.source_epoch, candidate.first_frame_index,
        candidate.frame_count, required_storage_frames, candidate.samples,
        candidate.capture_time_ns};
    requested_writable_frames_.reset();
    writable_notification_delivered_ = false;
    UpdateBackendStallTimer();
    return {AudioSubmitStatus::kBackpressured, candidate.frame_count,
            writable_frames(), std::nullopt,
            "PCM ingress and backend staging do not have enough capacity."};
  }

  base::CheckedNumeric<uint64_t> epoch_end(candidate.first_frame_index);
  epoch_end += candidate.frame_count;
  base::CheckedNumeric<SessionFrameIndex> session_end(next_session_frame_);
  session_end += candidate.frame_count;
  if (!epoch_end.IsValid() || !session_end.IsValid()) {
    return {AudioSubmitStatus::kInvalid, candidate.frame_count,
            writable_frames(), std::nullopt,
            "PCM frame timeline overflowed."};
  }

  const SessionFrameIndex assigned_session_frame = next_session_frame_;
  const SourceEpochId accepted_epoch = candidate.source_epoch;
  const uint64_t accepted_first_epoch_frame = candidate.first_frame_index;
  const std::optional<int64_t> accepted_capture_time =
      candidate.capture_time_ns;
  const uint64_t accepted_frame_count = candidate.frame_count;
  SourceRange accepted_range;
  accepted_range.source_epoch = accepted_epoch;
  accepted_range.first_epoch_frame = accepted_first_epoch_frame;
  accepted_range.end_epoch_frame = epoch_end.ValueOrDie();
  accepted_range.first_session_frame = assigned_session_frame;
  accepted_range.end_session_frame = session_end.ValueOrDie();
  const std::optional<int64_t> epoch_capture_origin =
      accepted_capture_time.has_value()
          ? std::optional<int64_t>(
                epoch_capture_start_ns_.value_or(*accepted_capture_time))
          : std::nullopt;
  if (accepted_capture_time.has_value()) {
    accepted_range.capture_start_ns = accepted_capture_time;
    accepted_range.capture_end_ns = AddFrameDuration(
        *epoch_capture_origin, accepted_range.end_epoch_frame,
        descriptor_.sample_rate_hz);
    DCHECK(accepted_range.capture_end_ns.has_value());
    if (current_epoch_timing_.clock_correlation.has_value()) {
      accepted_range.capture_uncertainty_ns =
          current_epoch_timing_.clock_correlation->max_uncertainty_ns;
    }
  }
  if (!observer_->OnIngressAudioAccepted(std::move(accepted_range))) {
    ScheduleBackendError(
        ErrorCode::kBackendResultProtocolError,
        "PCM acceptance provenance exceeded its bounded ledger.");
    return {AudioSubmitStatus::kProtocolError, candidate.frame_count,
            writable_frames(), std::nullopt,
            "PCM acceptance provenance exceeded its bounded ledger."};
  }
  const int64_t accepted_at_ns =
      base::TimeTicks::Now().since_origin().InNanoseconds();
  std::shared_ptr<const std::vector<int16_t>> accepted_samples =
      std::move(frame->samples);
  audio_allocations_.push_back(
      {accepted_samples, required_storage_frames});
  queue_.push_back({accepted_epoch, accepted_first_epoch_frame,
                    accepted_frame_count, std::move(accepted_samples),
                    /*first_sample=*/0, /*capture_base_epoch_frame=*/0,
                    epoch_capture_origin, assigned_session_frame,
                    accepted_at_ns});
  queued_frames_ += accepted_frame_count;
  allocated_audio_frames_ += required_storage_frames;
  next_epoch_frame_ = epoch_end.ValueOrDie();
  next_session_frame_ = session_end.ValueOrDie();
  if (accepted_capture_time.has_value()) {
    if (!epoch_capture_start_ns_.has_value()) {
      epoch_capture_start_ns_ = accepted_capture_time;
    }
    last_capture_time_ns_ = accepted_capture_time;
  }
  blocked_submission_.reset();
  requested_writable_frames_.reset();
  writable_notification_delivered_ = false;

  PumpBackend();
  return {AudioSubmitStatus::kAccepted, accepted_frame_count,
          writable_frames(), assigned_session_frame, {}};
}

BackendCommandResult PcmIngress::RequestWritableNotification(
    uint64_t required_frames) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!configuration_validation_.ok()) {
    return {BackendCommandStatus::kProtocolError,
            configuration_validation_.diagnostic};
  }
  if (required_frames == 0 || required_frames > max_queued_frames_) {
    return {BackendCommandStatus::kProtocolError,
            "Writable notification size must fit the finite ingress capacity."};
  }
  if (end_of_audio_requested_ || backend_failed_ || aborted_) {
    return {BackendCommandStatus::kClosed,
            "PCM ingress cannot arm a writable notification after closure."};
  }
  if (!epoch_open_) {
    return {BackendCommandStatus::kProtocolError,
            "Writable notification requires an open source epoch."};
  }
  if (blocked_submission_.has_value()) {
    if (blocked_submission_->frame_count != required_frames) {
      return {BackendCommandStatus::kProtocolError,
              "Writable request does not match the blocked PCM submission."};
    }
    MaybeScheduleWritableNotification();
    return {BackendCommandStatus::kAccepted, {}};
  }
  if (requested_writable_frames_.has_value() &&
      *requested_writable_frames_ != required_frames) {
    return {BackendCommandStatus::kProtocolError,
            "A different writable notification is already armed."};
  }

  requested_writable_frames_ = required_frames;
  writable_notification_delivered_ = false;
  UpdateBackendStallTimer();
  MaybeScheduleWritableNotification();
  return {BackendCommandStatus::kAccepted, {}};
}

BackendCommandResult PcmIngress::QueueContextUpdate(
    RecognitionContextUpdate update) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!configuration_validation_.ok()) {
    return {BackendCommandStatus::kProtocolError,
            configuration_validation_.diagnostic};
  }
  if (end_of_audio_requested_ || backend_failed_ || aborted_) {
    return {BackendCommandStatus::kClosed,
            "PCM ingress cannot queue a context update after closure."};
  }
  if (!backend_supports_context_updates_) {
    return {BackendCommandStatus::kUnsupported,
            "Backend does not support recognition-context updates."};
  }
  if (update.update_id == 0) {
    return {BackendCommandStatus::kProtocolError,
            "Recognition-context update identifier is zero."};
  }
  TypeValidationResult validation = ValidateRecognitionContext(update.context);
  if (!validation.ok()) {
    return {BackendCommandStatus::kProtocolError,
            std::move(validation.diagnostic)};
  }
  if (pending_context_barrier_.has_value() ||
      context_barrier_in_flight_.has_value()) {
    return {BackendCommandStatus::kProtocolError,
            "A recognition-context update is already pending."};
  }
  if (pending_source_boundary_.has_value() ||
      accepted_source_boundary_.has_value()) {
    return {BackendCommandStatus::kProtocolError,
            "A recognition-context update cannot overtake a source "
            "boundary."};
  }

  pending_context_barrier_ =
      ContextBarrier{std::move(update), next_session_frame_};
  PumpBackend();
  if (backend_failed_) {
    return {BackendCommandStatus::kProtocolError,
            backend_failure_.has_value()
                ? backend_failure_->diagnostic
                : "Backend failed while queuing a context update."};
  }
  return {BackendCommandStatus::kAccepted, {}};
}

BackendCommandResult PcmIngress::ResolveContextUpdate(
    const ContextUpdateResult& result,
    ContextBarrierDisposition disposition) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (backend_failed_ || aborted_) {
    return {BackendCommandStatus::kClosed,
            "PCM ingress cannot resolve a context update after closure."};
  }
  if (!context_barrier_in_flight_.has_value() || result.update_id == 0 ||
      result.update_id != context_barrier_in_flight_->update.update_id) {
    return {BackendCommandStatus::kProtocolError,
            "Context result does not match the in-flight barrier."};
  }
  switch (result.status) {
    case ContextUpdateStatus::kApplied:
    case ContextUpdateStatus::kSubmitted:
    case ContextUpdateStatus::kRejected:
    case ContextUpdateStatus::kUnavailable:
      break;
    default:
      return {BackendCommandStatus::kProtocolError,
              "Context result status enum is invalid."};
  }
  if ((result.status == ContextUpdateStatus::kApplied ||
       result.status == ContextUpdateStatus::kSubmitted) &&
      disposition == ContextBarrierDisposition::kAbort) {
    return {BackendCommandStatus::kProtocolError,
            "An applied context update cannot use abort disposition."};
  }

  context_barrier_in_flight_.reset();
  if (disposition == ContextBarrierDisposition::kResume) {
    PumpBackend();
  } else {
    UpdateBackendStallTimer();
  }
  return {BackendCommandStatus::kAccepted, {}};
}

void PcmIngress::OnBackendWritable(uint64_t writable_frames) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (backend_call_in_progress_) {
    synchronous_backend_callback_ = true;
    return;
  }
  if (!configuration_validation_.ok() || backend_failed_ ||
      end_of_audio_accepted_ || aborted_) {
    return;
  }
  if (writable_frames > backend_audio_capacity_frames_) {
    ScheduleBackendError(ErrorCode::kBackendResultProtocolError,
                         "Backend writable credit exceeds negotiated capacity.");
    return;
  }
  if (writable_frames < backend_writable_frames_) {
    ScheduleBackendError(
        ErrorCode::kBackendResultProtocolError,
        "Backend writable credit regressed outside an audio submission.");
    return;
  }
  const uint64_t released = writable_frames - backend_writable_frames_;
  backend_retained_frames_ -=
      std::min(backend_retained_frames_, released);
  backend_writable_frames_ = writable_frames;
  CollectReleasedAudioAllocations();
  if (queue_.empty() &&
      backend_writable_frames_ == backend_audio_capacity_frames_ &&
      allocated_audio_frames_ != 0) {
    ScheduleBackendError(
        ErrorCode::kBackendResultProtocolError,
        "Backend restored all audio credit while retaining shared PCM "
        "storage.");
    return;
  }
  PumpBackend();
}

BackendCommandResult PcmIngress::RequestEndOfAudio() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!configuration_validation_.ok()) {
    return {BackendCommandStatus::kProtocolError,
            configuration_validation_.diagnostic};
  }
  if (end_of_audio_requested_) {
    return {BackendCommandStatus::kAccepted, {}};
  }
  if (backend_failed_ || aborted_) {
    return {BackendCommandStatus::kClosed,
            "PCM ingress cannot end a failed or aborted backend."};
  }
  // End-of-audio closes source admission at the accepted-frame cutoff. A
  // blocked submission is still caller-owned and lies beyond that cutoff, so
  // discard only its retry identity rather than failing graceful drain.
  blocked_submission_.reset();
  end_of_audio_requested_ = true;
  epoch_open_ = false;
  requested_writable_frames_.reset();
  writable_notification_pending_ = false;
  writable_notification_delivered_ = false;
  PumpBackend();
  return {BackendCommandStatus::kAccepted, {}};
}

std::vector<SourceRange> PcmIngress::AbortAndTakeDiscardedRanges() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (aborted_) {
    return {};
  }
  aborted_ = true;
  ++notification_generation_;
  backend_stall_timer_.Stop();
  backend_stall_range_.reset();

  std::vector<SourceRange> discarded;
  for (const QueueEntry& entry : queue_) {
    SourceRange range;
    range.source_epoch = entry.source_epoch;
    range.first_epoch_frame = entry.first_epoch_frame;
    range.end_epoch_frame = range.first_epoch_frame + entry.frame_count;
    range.first_session_frame = entry.first_session_frame;
    range.end_session_frame = range.first_session_frame + entry.frame_count;
    if (entry.capture_base_time_ns.has_value()) {
      const std::optional<int64_t> capture_start = CaptureTimeForEntry(entry);
      const std::optional<int64_t> capture_end =
          range.end_epoch_frame >= entry.capture_base_epoch_frame
              ? AddFrameDuration(
                    *entry.capture_base_time_ns,
                    range.end_epoch_frame - entry.capture_base_epoch_frame,
                    descriptor_.sample_rate_hz)
              : std::nullopt;
      DCHECK(capture_start.has_value());
      DCHECK(capture_end.has_value());
      if (capture_start.has_value() && capture_end.has_value()) {
        range.capture_start_ns = capture_start;
        range.capture_end_ns = capture_end;
        if (current_epoch_timing_.clock_correlation.has_value()) {
          range.capture_uncertainty_ns =
              current_epoch_timing_.clock_correlation->max_uncertainty_ns;
        }
      }
    }
    if (!discarded.empty()) {
      SourceRange& previous = discarded.back();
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
        continue;
      }
    }
    discarded.push_back(std::move(range));
  }

  queue_.clear();
  queued_frames_ = 0;
  epoch_open_ = false;
  end_of_audio_requested_ = true;
  pending_context_barrier_.reset();
  context_barrier_in_flight_.reset();
  pending_source_boundary_.reset();
  accepted_source_boundary_.reset();
  blocked_submission_.reset();
  requested_writable_frames_.reset();
  writable_notification_pending_ = false;
  writable_notification_delivered_ = false;
  end_of_audio_notification_pending_ = false;
  if (backend_ && !backend_abort_sent_) {
    backend_abort_sent_ = true;
    backend_call_in_progress_ = true;
    synchronous_backend_callback_ = false;
    backend_->Abort();
    backend_call_in_progress_ = false;
  }
  backend_retained_frames_ = 0;
  backend_writable_frames_ = 0;
  audio_allocations_.clear();
  allocated_audio_frames_ = 0;
  return discarded;
}

uint64_t PcmIngress::writable_frames() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  const uint64_t buffered = buffered_frames();
  DCHECK_LE(buffered, max_queued_frames_);
  return max_queued_frames_ - buffered;
}

TypeValidationResult PcmIngress::ValidateContinuityAndTimestamp(
    const PcmAudioFrame& frame) const {
  if (!epoch_open_) {
    return {TypeValidationStatus::kInvalidArgument,
            "PCM submission has no open source epoch."};
  }
  if (frame.source_epoch != current_source_epoch_) {
    return {TypeValidationStatus::kInvalidArgument,
            "PCM submission uses the wrong source epoch."};
  }
  TypeValidationResult frame_result = ValidatePcmAudioFrame(
      descriptor_, current_epoch_timing_, frame);
  if (!frame_result.ok()) {
    return frame_result;
  }
  if (frame.first_frame_index != next_epoch_frame_) {
    return {TypeValidationStatus::kInvalidArgument,
            "PCM submission is duplicated, skipped, or out of order."};
  }
  base::CheckedNumeric<uint64_t> epoch_end(frame.first_frame_index);
  epoch_end += frame.frame_count;
  base::CheckedNumeric<SessionFrameIndex> session_end(next_session_frame_);
  session_end += frame.frame_count;
  if (!epoch_end.IsValid() || !session_end.IsValid()) {
    return {TypeValidationStatus::kInvalidArgument,
            "PCM frame timeline overflowed."};
  }

  if (!frame.capture_time_ns.has_value()) {
    return {};
  }
  if (!AddFrameDuration(*frame.capture_time_ns, frame.frame_count,
                        descriptor_.sample_rate_hz)
           .has_value()) {
    return {TypeValidationStatus::kInvalidArgument,
            "PCM capture-time endpoint overflowed."};
  }
  if (next_epoch_frame_ == 0) {
    if (frame.first_frame_index != 0) {
      return {TypeValidationStatus::kInvalidArgument,
              "The first PCM submission in an epoch must start at frame zero."};
    }
    return {};
  }
  if (!epoch_capture_start_ns_.has_value() ||
      !last_capture_time_ns_.has_value() ||
      !current_epoch_timing_.timestamp_jitter_tolerance_ns.has_value()) {
    return {TypeValidationStatus::kInvalidArgument,
            "Timestamped epoch is missing accepted timing state."};
  }
  if (*frame.capture_time_ns <= *last_capture_time_ns_) {
    return {TypeValidationStatus::kInvalidArgument,
            "PCM capture timestamps must increase within an epoch."};
  }
  const std::optional<int64_t> expected = AddFrameDuration(
      *epoch_capture_start_ns_, frame.first_frame_index,
      descriptor_.sample_rate_hz);
  if (!expected.has_value()) {
    return {TypeValidationStatus::kInvalidArgument,
            "Expected PCM capture timestamp overflowed."};
  }
  if (SignedDistance(*frame.capture_time_ns, *expected) >
      *current_epoch_timing_.timestamp_jitter_tolerance_ns) {
    return {TypeValidationStatus::kInvalidArgument,
            "PCM capture timestamp exceeds the epoch jitter tolerance."};
  }
  return {};
}

std::optional<int64_t> PcmIngress::CaptureTimeForEntry(
    const QueueEntry& entry) const {
  if (!entry.capture_base_time_ns.has_value()) {
    return std::nullopt;
  }
  if (entry.first_epoch_frame < entry.capture_base_epoch_frame) {
    return std::nullopt;
  }
  return AddFrameDuration(
      *entry.capture_base_time_ns,
      entry.first_epoch_frame - entry.capture_base_epoch_frame,
      descriptor_.sample_rate_hz);
}

std::optional<BackendAudioFrame> PcmIngress::BuildBackendFrame(
    const QueueEntry& entry,
    uint64_t frame_count) const {
  if (frame_count == 0 || frame_count > entry.frame_count || !entry.samples) {
    return std::nullopt;
  }
  base::CheckedNumeric<size_t> sample_count(frame_count);
  sample_count *= descriptor_.channel_count;
  if (!sample_count.IsValid()) {
    return std::nullopt;
  }
  const size_t samples = sample_count.ValueOrDie();
  if (entry.first_sample > entry.samples->size() ||
      samples > entry.samples->size() - entry.first_sample) {
    return std::nullopt;
  }

  BackendAudioFrame backend_frame;
  backend_frame.source_epoch = entry.source_epoch;
  backend_frame.first_epoch_frame = entry.first_epoch_frame;
  backend_frame.frame_count = frame_count;
  backend_frame.samples = entry.samples;
  backend_frame.first_sample = entry.first_sample;
  backend_frame.capture_time_ns = CaptureTimeForEntry(entry);
  if (entry.capture_base_time_ns.has_value() &&
      !backend_frame.capture_time_ns.has_value()) {
    return std::nullopt;
  }
  backend_frame.first_session_frame = entry.first_session_frame;
  backend_frame.ingress_accepted_at_ns = entry.ingress_accepted_at_ns;
  return backend_frame;
}

uint64_t PcmIngress::RequiredBackendHeadFrames() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (queue_.empty() || context_barrier_in_flight_.has_value()) {
    return 0;
  }

  uint64_t required = std::min({queue_.front().frame_count,
                                max_backend_submission_frames_,
                                backend_audio_capacity_frames_});
  if (pending_context_barrier_.has_value()) {
    const SessionFrameIndex first = queue_.front().first_session_frame;
    const SessionFrameIndex cutoff =
        pending_context_barrier_->next_session_frame;
    if (first >= cutoff) {
      return 0;
    }
    required = std::min<uint64_t>(required, cutoff - first);
  }
  return required;
}

std::optional<PcmIngress::BackendStallRange>
PcmIngress::CurrentBackendStallRange() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (backend_failed_ || aborted_ || end_of_audio_accepted_) {
    return std::nullopt;
  }

  if (context_barrier_in_flight_.has_value()) {
    const bool blocks_progress =
        end_of_audio_requested_ || !queue_.empty() ||
        pending_source_boundary_.has_value();
    if (blocks_progress) {
      return BackendStallRange{
          BackendStallKind::kContextBarrier,
          0,
          0,
          0,
          context_barrier_in_flight_->next_session_frame,
          context_barrier_in_flight_->update.update_id};
    }
  }

  const uint64_t required_backend_frames = RequiredBackendHeadFrames();
  if (required_backend_frames > backend_writable_frames_) {
    const QueueEntry& entry = queue_.front();
    return BackendStallRange{BackendStallKind::kQueuedHead,
                             entry.source_epoch,
                             entry.first_epoch_frame,
                             required_backend_frames,
                             entry.first_session_frame};
  }
  if (pending_context_barrier_.has_value() &&
      (queue_.empty() ||
       queue_.front().first_session_frame >=
           pending_context_barrier_->next_session_frame)) {
    return std::nullopt;
  }
  const uint64_t source_required_frames =
      blocked_submission_.has_value()
          ? blocked_submission_->required_storage_frames
          : requested_writable_frames_.value_or(0);
  if (source_required_frames > writable_frames()) {
    return BackendStallRange{
        BackendStallKind::kSourceWritableRequest,
        blocked_submission_.has_value() ? blocked_submission_->source_epoch
                                        : current_source_epoch_,
        blocked_submission_.has_value()
            ? blocked_submission_->first_epoch_frame
            : next_epoch_frame_,
        source_required_frames, next_session_frame_};
  }
  return std::nullopt;
}

void PcmIngress::PumpBackend() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (backend_failed_ || end_of_audio_accepted_ || aborted_ ||
      backend_call_in_progress_) {
    return;
  }

  while (!queue_.empty()) {
    QueueEntry& entry = queue_.front();
    const uint64_t submission_frames = RequiredBackendHeadFrames();
    if (submission_frames == 0 ||
        backend_writable_frames_ < submission_frames) {
      break;
    }
    std::optional<BackendAudioFrame> backend_frame =
        BuildBackendFrame(entry, submission_frames);
    if (!backend_frame.has_value()) {
      ScheduleBackendError(ErrorCode::kBackendResultProtocolError,
                           "Failed to create a checked backend audio frame.");
      return;
    }

    backend_call_in_progress_ = true;
    synchronous_backend_callback_ = false;
    AudioSubmitResult result = backend_->SubmitAudio(*backend_frame);
    backend_call_in_progress_ = false;
    const bool synchronous_callback = synchronous_backend_callback_;
    if (synchronous_callback &&
        result.status != AudioSubmitStatus::kAccepted) {
      ScheduleBackendError(
          ErrorCode::kBackendResultProtocolError,
          "Backend issued a writable callback reentrantly from SubmitAudio.");
      return;
    }

    switch (result.status) {
      case AudioSubmitStatus::kAccepted: {
        base::CheckedNumeric<size_t> accepted_samples(submission_frames);
        accepted_samples *= descriptor_.channel_count;
        base::CheckedNumeric<size_t> next_first_sample(entry.first_sample);
        next_first_sample += accepted_samples;
        base::CheckedNumeric<uint64_t> next_epoch_frame(
            entry.first_epoch_frame);
        next_epoch_frame += submission_frames;
        base::CheckedNumeric<SessionFrameIndex> next_entry_session_frame(
            entry.first_session_frame);
        next_entry_session_frame += submission_frames;
        if (!accepted_samples.IsValid() || !next_first_sample.IsValid() ||
            !next_epoch_frame.IsValid() ||
            !next_entry_session_frame.IsValid()) {
          ScheduleBackendError(
              ErrorCode::kBackendResultProtocolError,
              "Accepted backend audio could not advance checked metadata.");
          return;
        }

        queued_frames_ -= submission_frames;
        backend_retained_frames_ += submission_frames;
        backend_writable_frames_ -= submission_frames;
        DCHECK_LE(buffered_frames(), max_queued_frames_);
        DCHECK_LE(backend_retained_frames_, backend_audio_capacity_frames_);

        SourceRange submitted_range;
        submitted_range.source_epoch = backend_frame->source_epoch;
        submitted_range.first_epoch_frame =
            backend_frame->first_epoch_frame;
        submitted_range.end_epoch_frame =
            backend_frame->first_epoch_frame + submission_frames;
        submitted_range.first_session_frame =
            backend_frame->first_session_frame;
        submitted_range.end_session_frame =
            backend_frame->first_session_frame + submission_frames;
        if (backend_frame->capture_time_ns.has_value()) {
          submitted_range.capture_start_ns = backend_frame->capture_time_ns;
          submitted_range.capture_end_ns =
              submitted_range.end_epoch_frame >=
                      entry.capture_base_epoch_frame &&
                      entry.capture_base_time_ns.has_value()
                  ? AddFrameDuration(
                        *entry.capture_base_time_ns,
                        submitted_range.end_epoch_frame -
                            entry.capture_base_epoch_frame,
                        descriptor_.sample_rate_hz)
                  : std::nullopt;
          DCHECK(submitted_range.capture_end_ns.has_value());
          if (current_epoch_timing_.clock_correlation.has_value()) {
            submitted_range.capture_uncertainty_ns =
                current_epoch_timing_.clock_correlation->max_uncertainty_ns;
          }
        }

        if (submission_frames == entry.frame_count) {
          queue_.pop_front();
        } else {
          entry.first_epoch_frame = next_epoch_frame.ValueOrDie();
          entry.frame_count -= submission_frames;
          entry.first_sample = next_first_sample.ValueOrDie();
          entry.first_session_frame =
              next_entry_session_frame.ValueOrDie();
        }
        if (!observer_->OnIngressAudioSubmitted(std::move(submitted_range))) {
          ScheduleBackendError(
              ErrorCode::kBackendResultProtocolError,
              "PCM submission provenance exceeded its bounded ledger.");
          return;
        }
        if (synchronous_callback) {
          ScheduleBackendError(
              ErrorCode::kBackendResultProtocolError,
              "Backend accepted audio but issued a writable callback "
              "reentrantly from SubmitAudio.");
          return;
        }
        break;
      }
      case AudioSubmitStatus::kBackpressured:
        if (result.required_frames != submission_frames ||
            result.writable_frames >= result.required_frames ||
            result.writable_frames > backend_audio_capacity_frames_) {
          ScheduleBackendError(
              ErrorCode::kBackendResultProtocolError,
              "Backend returned contradictory backpressure metadata.");
          return;
        }
        backend_writable_frames_ = result.writable_frames;
        UpdateBackendStallTimer();
        MaybeScheduleWritableNotification();
        return;
      case AudioSubmitStatus::kClosed:
        ScheduleBackendError(ErrorCode::kBackendDisconnected,
                             result.diagnostic.empty()
                                 ? "Backend closed while audio was queued."
                                 : std::move(result.diagnostic));
        return;
      case AudioSubmitStatus::kInvalid:
      case AudioSubmitStatus::kProtocolError:
        ScheduleBackendError(ErrorCode::kBackendResultProtocolError,
                             result.diagnostic.empty()
                                 ? "Backend rejected validated PCM."
                                 : std::move(result.diagnostic));
        return;
      default:
        ScheduleBackendError(ErrorCode::kBackendResultProtocolError,
                             "Backend returned an invalid audio-submit status.");
        return;
    }
  }

  CollectReleasedAudioAllocations();
  MaybeSubmitContextUpdate();
  UpdateBackendStallTimer();
  MaybeScheduleWritableNotification();
  if (pending_context_barrier_.has_value() ||
      context_barrier_in_flight_.has_value()) {
    return;
  }
  MaybeSubmitSourceBoundary();
  MaybeSendEndOfAudio();
}

void PcmIngress::CollectReleasedAudioAllocations() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  for (auto allocation = audio_allocations_.begin();
       allocation != audio_allocations_.end();) {
    if (!allocation->samples.expired()) {
      ++allocation;
      continue;
    }
    DCHECK_LE(allocation->charged_frames, allocated_audio_frames_);
    allocated_audio_frames_ -= allocation->charged_frames;
    allocation = audio_allocations_.erase(allocation);
  }
}

void PcmIngress::MaybeSubmitContextUpdate() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!pending_context_barrier_.has_value() ||
      context_barrier_in_flight_.has_value() || backend_failed_ || aborted_) {
    return;
  }
  const SessionFrameIndex cutoff =
      pending_context_barrier_->next_session_frame;
  if (!queue_.empty() && queue_.front().first_session_frame < cutoff) {
    return;
  }

  ContextBarrier barrier = *pending_context_barrier_;
  backend_call_in_progress_ = true;
  synchronous_backend_callback_ = false;
  BackendCommandResult result = backend_->UpdateContext(barrier.update);
  backend_call_in_progress_ = false;
  if (synchronous_backend_callback_) {
    ScheduleBackendError(
        ErrorCode::kBackendResultProtocolError,
        "Backend issued a writable callback reentrantly from a context "
        "update.");
    return;
  }
  switch (result.status) {
    case BackendCommandStatus::kAccepted:
      pending_context_barrier_.reset();
      context_barrier_in_flight_ = std::move(barrier);
      break;
    case BackendCommandStatus::kClosed:
      ScheduleBackendError(ErrorCode::kBackendDisconnected,
                           result.diagnostic.empty()
                               ? "Backend closed before a context update."
                               : std::move(result.diagnostic));
      break;
    case BackendCommandStatus::kUnsupported:
    case BackendCommandStatus::kProtocolError:
      ScheduleBackendError(
          ErrorCode::kBackendResultProtocolError,
          result.diagnostic.empty()
              ? "Backend rejected a negotiated context update."
              : std::move(result.diagnostic));
      break;
    default:
      ScheduleBackendError(
          ErrorCode::kBackendResultProtocolError,
          "Backend returned an invalid context-update command status.");
      break;
  }
}

void PcmIngress::MaybeSubmitSourceBoundary() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!pending_source_boundary_.has_value() || !queue_.empty() ||
      pending_context_barrier_.has_value() ||
      context_barrier_in_flight_.has_value() || backend_failed_ || aborted_) {
    return;
  }
  SourceBoundary boundary = *pending_source_boundary_;
  backend_call_in_progress_ = true;
  synchronous_backend_callback_ = false;
  BackendCommandResult result = backend_->SourceBoundaryBarrier(boundary);
  backend_call_in_progress_ = false;
  if (synchronous_backend_callback_) {
    ScheduleBackendError(
        ErrorCode::kBackendResultProtocolError,
        "Backend issued a writable callback reentrantly from a source barrier.");
    return;
  }
  switch (result.status) {
    case BackendCommandStatus::kAccepted:
      pending_source_boundary_.reset();
      accepted_source_boundary_ = boundary;
      ScheduleSourceBoundaryAccepted(std::move(boundary));
      break;
    case BackendCommandStatus::kClosed:
      ScheduleBackendError(ErrorCode::kBackendDisconnected,
                           result.diagnostic.empty()
                               ? "Backend closed before a source barrier."
                               : std::move(result.diagnostic));
      break;
    case BackendCommandStatus::kUnsupported:
    case BackendCommandStatus::kProtocolError:
      ScheduleBackendError(ErrorCode::kBackendResultProtocolError,
                           result.diagnostic.empty()
                               ? "Backend rejected a negotiated source barrier."
                               : std::move(result.diagnostic));
      break;
    default:
      ScheduleBackendError(
          ErrorCode::kBackendResultProtocolError,
          "Backend returned an invalid source-barrier status.");
      break;
  }
}

void PcmIngress::MaybeSendEndOfAudio() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!end_of_audio_requested_ || end_of_audio_accepted_ || backend_failed_ ||
      aborted_ || !queue_.empty() || pending_context_barrier_.has_value() ||
      context_barrier_in_flight_.has_value() ||
      pending_source_boundary_.has_value()) {
    return;
  }
  backend_call_in_progress_ = true;
  synchronous_backend_callback_ = false;
  EndOfAudioResult result = backend_->EndOfAudio();
  backend_call_in_progress_ = false;
  if (synchronous_backend_callback_) {
    ScheduleBackendError(
        ErrorCode::kBackendResultProtocolError,
        "Backend issued a writable callback reentrantly from end-of-audio.");
    return;
  }
  switch (result.status) {
    case EndOfAudioStatus::kAccepted:
      end_of_audio_accepted_ = true;
      backend_stall_timer_.Stop();
      backend_stall_range_.reset();
      ScheduleEndOfAudioAccepted(
          base::TimeTicks::Now().since_origin().InNanoseconds());
      break;
    case EndOfAudioStatus::kClosed:
      ScheduleBackendError(ErrorCode::kBackendDisconnected,
                           result.diagnostic.empty()
                               ? "Backend closed before end-of-audio."
                               : std::move(result.diagnostic));
      break;
    case EndOfAudioStatus::kProtocolError:
      ScheduleBackendError(ErrorCode::kBackendResultProtocolError,
                           result.diagnostic.empty()
                               ? "Backend rejected end-of-audio."
                               : std::move(result.diagnostic));
      break;
    default:
      ScheduleBackendError(
          ErrorCode::kBackendResultProtocolError,
          "Backend returned an invalid end-of-audio status.");
      break;
  }
}

void PcmIngress::UpdateBackendStallTimer() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  std::optional<BackendStallRange> current = CurrentBackendStallRange();
  if (!current.has_value()) {
    backend_stall_timer_.Stop();
    backend_stall_range_.reset();
    return;
  }
  if (backend_stall_range_.has_value() &&
      backend_stall_range_->Matches(*current) &&
      backend_stall_timer_.IsRunning()) {
    return;
  }

  backend_stall_timer_.Stop();
  backend_stall_range_ = std::move(current);
  backend_stall_timer_.Start(
      FROM_HERE, backend_stall_timeout_,
      base::BindOnce(&PcmIngress::OnBackendStallTimeout,
                     weak_factory_.GetWeakPtr()));
}

void PcmIngress::OnBackendStallTimeout() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  std::optional<BackendStallRange> current = CurrentBackendStallRange();
  if (!current.has_value()) {
    backend_stall_range_.reset();
    return;
  }
  if (!backend_stall_range_.has_value() ||
      !backend_stall_range_->Matches(*current)) {
    backend_stall_range_.reset();
    UpdateBackendStallTimer();
    return;
  }
  ScheduleBackendError(
      ErrorCode::kBackendStallTimeout,
      current->kind == BackendStallKind::kContextBarrier
          ? "Backend did not resolve an accepted recognition-context update "
            "before timeout."
          : "Backend audio credit made no progress before timeout.");
  if (!backend_abort_sent_) {
    backend_abort_sent_ = true;
    backend_call_in_progress_ = true;
    synchronous_backend_callback_ = false;
    backend_->Abort();
    backend_call_in_progress_ = false;
  }
}

void PcmIngress::MaybeScheduleWritableNotification() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  const uint64_t required_frames =
      blocked_submission_.has_value()
          ? blocked_submission_->required_storage_frames
          : requested_writable_frames_.value_or(0);
  if (required_frames == 0 || required_frames > writable_frames() ||
      writable_notification_pending_ || writable_notification_delivered_ ||
      backend_failed_ || end_of_audio_requested_ || aborted_) {
    return;
  }
  writable_notification_pending_ = true;
  task_runner_->PostTask(
      FROM_HERE,
      base::BindOnce(&PcmIngress::DeliverWritableNotification,
                     weak_factory_.GetWeakPtr(), notification_generation_));
}

void PcmIngress::DeliverWritableNotification(
    uint64_t notification_generation) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (notification_generation != notification_generation_) {
    return;
  }
  writable_notification_pending_ = false;
  const uint64_t required_frames =
      blocked_submission_.has_value()
          ? blocked_submission_->required_storage_frames
          : requested_writable_frames_.value_or(0);
  if (required_frames == 0 || required_frames > writable_frames() ||
      writable_notification_delivered_ || backend_failed_ ||
      end_of_audio_requested_ || aborted_) {
    return;
  }
  writable_notification_delivered_ = true;
  if (!blocked_submission_.has_value()) {
    requested_writable_frames_.reset();
  }
  observer_->OnIngressWritable(writable_frames());
}

void PcmIngress::ScheduleBackendError(ErrorCode code,
                                      std::string diagnostic) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (backend_failed_ || aborted_) {
    return;
  }
  backend_failed_ = true;
  backend_failure_ = BackendError{code, diagnostic};
  requested_writable_frames_.reset();
  writable_notification_pending_ = false;
  pending_context_barrier_.reset();
  context_barrier_in_flight_.reset();
  backend_stall_timer_.Stop();
  backend_stall_range_.reset();
  task_runner_->PostTask(
      FROM_HERE,
      base::BindOnce(&PcmIngress::DeliverBackendError,
                     weak_factory_.GetWeakPtr(), notification_generation_,
                     *backend_failure_));
}

void PcmIngress::DeliverBackendError(uint64_t notification_generation,
                                     BackendError error) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (notification_generation != notification_generation_ || aborted_) {
    return;
  }
  observer_->OnIngressBackendError(std::move(error));
}

void PcmIngress::ScheduleSourceBoundaryAccepted(SourceBoundary boundary) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  task_runner_->PostTask(
      FROM_HERE,
      base::BindOnce(&PcmIngress::DeliverSourceBoundaryAccepted,
                     weak_factory_.GetWeakPtr(), notification_generation_,
                     std::move(boundary)));
}

void PcmIngress::DeliverSourceBoundaryAccepted(
    uint64_t notification_generation,
    SourceBoundary boundary) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (notification_generation != notification_generation_ || aborted_) {
    return;
  }
  if (!accepted_source_boundary_.has_value() ||
      accepted_source_boundary_->ending_epoch != boundary.ending_epoch ||
      accepted_source_boundary_->next_session_frame !=
          boundary.next_session_frame ||
      accepted_source_boundary_->reason != boundary.reason) {
    ScheduleBackendError(
        ErrorCode::kBackendResultProtocolError,
        "Posted source-boundary state no longer matches its notification.");
    return;
  }
  last_boundary_epoch_ = boundary.ending_epoch;
  accepted_source_boundary_.reset();
  observer_->OnIngressSourceBoundaryAccepted(std::move(boundary));
}

void PcmIngress::ScheduleEndOfAudioAccepted(int64_t accepted_at_ns) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (end_of_audio_notification_pending_) {
    return;
  }
  end_of_audio_notification_pending_ = true;
  task_runner_->PostTask(
      FROM_HERE,
      base::BindOnce(&PcmIngress::DeliverEndOfAudioAccepted,
                     weak_factory_.GetWeakPtr(), notification_generation_,
                     accepted_at_ns));
}

void PcmIngress::DeliverEndOfAudioAccepted(
    uint64_t notification_generation,
    int64_t accepted_at_ns) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (notification_generation != notification_generation_ || aborted_) {
    return;
  }
  end_of_audio_notification_pending_ = false;
  observer_->OnIngressEndOfAudioAccepted(accepted_at_ns);
}

}  // namespace speech_harness
