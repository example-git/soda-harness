#include "tools/speech_harness/raw_pcm_file_source.h"

#include <algorithm>
#include <cerrno>
#include <limits>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "base/check.h"
#include "base/files/file.h"
#include "base/files/scoped_file.h"
#include "base/functional/bind.h"
#include "base/location.h"
#include "base/numerics/checked_math.h"
#include "base/posix/eintr_wrapper.h"
#include "base/threading/sequence_bound.h"

namespace speech_harness {
namespace {

static_assert(kMaxRawPcmFileReadBytes <=
              static_cast<size_t>(std::numeric_limits<int>::max()));

TypeValidationResult InvalidConfiguration(std::string diagnostic) {
  return {TypeValidationStatus::kInvalidArgument, std::move(diagnostic)};
}

struct FileOpenReply {
  bool opened = false;
  std::string diagnostic;
};

struct FileReadReply {
  bool succeeded = false;
  std::string diagnostic;
  std::vector<uint8_t> bytes;
};

class RawPcmFileWorker {
 public:
  explicit RawPcmFileWorker(base::FilePath path) : path_(std::move(path)) {}
  RawPcmFileWorker(const RawPcmFileWorker&) = delete;
  RawPcmFileWorker& operator=(const RawPcmFileWorker&) = delete;
  ~RawPcmFileWorker() = default;

  FileOpenReply Open() {
    base::ScopedPlatformFile descriptor(HANDLE_EINTR(
        open(path_.value().c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)));
    if (!descriptor.is_valid()) {
      return {false,
              "Unable to open raw PCM file: " +
                  base::File::ErrorToString(
                      base::File::OSErrorToFileError(errno))};
    }
    struct stat file_info = {};
    if (HANDLE_EINTR(fstat(descriptor.get(), &file_info)) != 0 ||
        !S_ISREG(file_info.st_mode)) {
      return {false, "Raw PCM input must be a regular file."};
    }
    file_ = base::File(std::move(descriptor));
    return {true, {}};
  }

  FileReadReply Read(size_t max_bytes) {
    if (!file_.IsValid()) {
      return {false, "Raw PCM file is not open.", {}};
    }
    std::vector<uint8_t> bytes(max_bytes);
    const ssize_t bytes_read = HANDLE_EINTR(
        read(file_.GetPlatformFile(), bytes.data(), bytes.size()));
    if (bytes_read < 0) {
      return {false,
              "Unable to read raw PCM file: " +
                  base::File::ErrorToString(
                      base::File::OSErrorToFileError(errno)),
              {}};
    }
    bytes.resize(static_cast<size_t>(bytes_read));
    return {true, {}, std::move(bytes)};
  }

 private:
  const base::FilePath path_;
  base::File file_;
};

bool IsTerminalState(RawPcmFileSourceState state) {
  return state == RawPcmFileSourceState::kCompleted ||
         state == RawPcmFileSourceState::kFailed ||
         state == RawPcmFileSourceState::kCancelled;
}

}  // namespace

class RawPcmFileWorkerProxy {
 public:
  RawPcmFileWorkerProxy(
      scoped_refptr<base::SequencedTaskRunner> task_runner,
      base::FilePath path)
      : worker_(std::move(task_runner), std::move(path)) {}
  RawPcmFileWorkerProxy(const RawPcmFileWorkerProxy&) = delete;
  RawPcmFileWorkerProxy& operator=(const RawPcmFileWorkerProxy&) = delete;
  ~RawPcmFileWorkerProxy() = default;

  void Open(base::OnceCallback<void(bool, std::string)> callback) {
    worker_.AsyncCall(&RawPcmFileWorker::Open)
        .Then(base::BindOnce(
            [](base::OnceCallback<void(bool, std::string)> callback,
               FileOpenReply reply) {
              std::move(callback).Run(reply.opened,
                                      std::move(reply.diagnostic));
            },
            std::move(callback)));
  }

  void Read(size_t max_bytes,
            base::OnceCallback<void(bool,
                                    std::string,
                                    std::vector<uint8_t>)> callback) {
    worker_.AsyncCall(&RawPcmFileWorker::Read)
        .WithArgs(max_bytes)
        .Then(base::BindOnce(
            [](base::OnceCallback<void(bool,
                                       std::string,
                                       std::vector<uint8_t>)> callback,
               FileReadReply reply) {
              std::move(callback).Run(reply.succeeded,
                                      std::move(reply.diagnostic),
                                      std::move(reply.bytes));
            },
            std::move(callback)));
  }

  void Reset() { worker_.Reset(); }

 private:
  base::SequenceBound<RawPcmFileWorker> worker_;
};

RawPcmFileSource::RawPcmFileSource(
    RawPcmFileSourceOptions options,
    PcmStreamDescriptor descriptor,
    RawPcmFileSourceObserver* observer,
    scoped_refptr<base::SequencedTaskRunner> file_task_runner)
    : options_(std::move(options)),
      descriptor_(std::move(descriptor)),
      observer_(observer),
      owner_task_runner_(base::SequencedTaskRunner::GetCurrentDefault()),
      configuration_validation_(ValidateV1PcmCapabilities(descriptor_)),
      decoder_(descriptor_) {
  CHECK(owner_task_runner_);
  if (!configuration_validation_.ok()) {
    return;
  }
  if (!observer_) {
    configuration_validation_ = InvalidConfiguration(
        "Raw PCM file source requires an observer.");
  } else if (!file_task_runner) {
    configuration_validation_ = InvalidConfiguration(
        "Raw PCM file source requires a file task runner.");
  } else if (options_.path.empty()) {
    configuration_validation_ =
        InvalidConfiguration("Raw PCM file path is empty.");
  } else if (options_.max_frames_per_read == 0 ||
             options_.max_bytes_per_read == 0) {
    configuration_validation_ = InvalidConfiguration(
        "Raw PCM file read bounds must be finite and positive.");
  } else {
    base::CheckedNumeric<size_t> maximum_decoded_bytes(
        options_.max_frames_per_read);
    maximum_decoded_bytes *= decoder_.bytes_per_frame();
    if (!maximum_decoded_bytes.IsValid()) {
      configuration_validation_ = InvalidConfiguration(
          "Raw PCM file frame bound overflows its decoded byte size.");
    }
  }
  if (configuration_validation_.ok()) {
    file_worker_ = std::make_unique<RawPcmFileWorkerProxy>(
        std::move(file_task_runner), options_.path);
  }
}

RawPcmFileSource::~RawPcmFileSource() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
}

TypeValidationResult RawPcmFileSource::configuration_validation() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  return configuration_validation_;
}

void RawPcmFileSource::Prepare(PrepareCallback callback) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!callback) {
    return;
  }
  if (!configuration_validation_.ok()) {
    state_ = RawPcmFileSourceState::kFailed;
    owner_task_runner_->PostTask(
        FROM_HERE,
        base::BindOnce(
            std::move(callback),
            RawPcmFilePrepareResult{
                RawPcmFilePrepareStatus::kInvalidOptions,
                configuration_validation_.status ==
                        TypeValidationStatus::kUnsupported
                    ? ErrorCode::kCapabilityUnsupported
                    : ErrorCode::kInvalidArgument,
                configuration_validation_.diagnostic}));
    return;
  }
  if (state_ != RawPcmFileSourceState::kCreated) {
    owner_task_runner_->PostTask(
        FROM_HERE,
        base::BindOnce(
            std::move(callback),
            RawPcmFilePrepareResult{
                RawPcmFilePrepareStatus::kInvalidOptions,
                ErrorCode::kInvalidArgument,
                "Raw PCM file source may be prepared only once."}));
    return;
  }

  state_ = RawPcmFileSourceState::kPreparing;
  file_worker_->Open(base::BindOnce(&RawPcmFileSource::OnPrepared,
                                    weak_factory_.GetWeakPtr(),
                                    std::move(callback)));
}

BackendCommandResult RawPcmFileSource::Start(
    PcmSourceSession* source_session,
    SourceEpochId source_epoch) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (state_ != RawPcmFileSourceState::kPrepared) {
    return {BackendCommandStatus::kProtocolError,
            "Raw PCM file source is not prepared."};
  }
  base::WeakPtr<PcmSourceSession> source_endpoint =
      source_session ? source_session->GetWeakPtr()
                     : base::WeakPtr<PcmSourceSession>();
  if (!source_endpoint || !source_endpoint->ready_for_source()) {
    state_ = RawPcmFileSourceState::kFailed;
    file_worker_->Reset();
    return {BackendCommandStatus::kProtocolError,
            "Raw PCM file source requires a live, ready PCM source session."};
  }
  if (source_endpoint->pcm_descriptor() != descriptor_) {
    state_ = RawPcmFileSourceState::kFailed;
    file_worker_->Reset();
    return {BackendCommandStatus::kProtocolError,
            "Prepared raw PCM descriptor does not match the session."};
  }
  if (options_.max_frames_per_read >
      source_endpoint->max_queued_audio_frames()) {
    state_ = RawPcmFileSourceState::kFailed;
    file_worker_->Reset();
    return {BackendCommandStatus::kProtocolError,
            "Raw PCM file frame bound exceeds negotiated session capacity."};
  }

  source_session_ = std::move(source_endpoint);
  pacing_origin_ = base::TimeTicks::Now();
  capture_origin_ns_ = pacing_origin_.since_origin().InNanoseconds();
  SourceEpochTiming timing;
  timing.capture_clock = CaptureClockKind::kProcessMonotonic;
  timing.timestamp_jitter_tolerance_ns = 0;
  base::WeakPtr<RawPcmFileSource> weak_self = weak_factory_.GetWeakPtr();
  BackendCommandResult result =
      source_session_->OpenSourceEpoch(source_epoch, std::move(timing));
  if (!weak_self) {
    return {BackendCommandStatus::kClosed,
            "Raw PCM file source was destroyed while opening its epoch."};
  }
  if (result.status != BackendCommandStatus::kAccepted) {
    source_session_ = base::WeakPtr<PcmSourceSession>();
    state_ = RawPcmFileSourceState::kFailed;
    file_worker_->Reset();
    return result;
  }

  source_epoch_ = source_epoch;
  next_epoch_frame_ = 0;
  state_ = RawPcmFileSourceState::kRunning;
  SchedulePump(base::TimeDelta());
  return {BackendCommandStatus::kAccepted, {}};
}

void RawPcmFileSource::OnIngressWritable(uint64_t writable_frames) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (IsTerminalState(state_)) {
    return;
  }
  owner_task_runner_->PostTask(
      FROM_HERE,
      base::BindOnce(&RawPcmFileSource::ResumeAfterWritable,
                     weak_factory_.GetWeakPtr(), writable_frames));
}

void RawPcmFileSource::Cancel() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (IsTerminalState(state_)) {
    return;
  }
  state_ = RawPcmFileSourceState::kCancelled;
  pump_scheduled_ = false;
  eof_pending_ = false;
  pending_frame_.reset();
  source_session_ = base::WeakPtr<PcmSourceSession>();
  if (file_worker_) {
    file_worker_->Reset();
  }
}

void RawPcmFileSource::OnPrepared(PrepareCallback callback,
                                  bool opened,
                                  std::string diagnostic) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (state_ == RawPcmFileSourceState::kCancelled) {
    std::move(callback).Run(
        {RawPcmFilePrepareStatus::kCancelled, ErrorCode::kAborted,
         "Raw PCM file preparation was cancelled."});
    return;
  }
  if (state_ != RawPcmFileSourceState::kPreparing) {
    std::move(callback).Run(
        {RawPcmFilePrepareStatus::kInvalidOptions,
         ErrorCode::kInvalidArgument,
         "Raw PCM file preparation completed in an invalid state."});
    return;
  }
  if (!opened) {
    state_ = RawPcmFileSourceState::kFailed;
    std::move(callback).Run(
        {RawPcmFilePrepareStatus::kOpenFailed,
         ErrorCode::kSourceAdapterStartupFailed, std::move(diagnostic)});
    return;
  }

  state_ = RawPcmFileSourceState::kPrepared;
  std::move(callback).Run(
      {RawPcmFilePrepareStatus::kPrepared, ErrorCode::kInvalidArgument, {}});
}

void RawPcmFileSource::SchedulePump(base::TimeDelta delay) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (pump_scheduled_ || IsTerminalState(state_) ||
      state_ == RawPcmFileSourceState::kWaitingForWritable ||
      state_ == RawPcmFileSourceState::kReading) {
    return;
  }
  pump_scheduled_ = true;
  state_ = delay.is_positive() ? RawPcmFileSourceState::kPacing
                               : RawPcmFileSourceState::kRunning;
  owner_task_runner_->PostDelayedTask(
      FROM_HERE,
      base::BindOnce(&RawPcmFileSource::Pump, weak_factory_.GetWeakPtr()),
      delay);
}

void RawPcmFileSource::Pump() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  pump_scheduled_ = false;
  if (IsTerminalState(state_)) {
    return;
  }
  state_ = RawPcmFileSourceState::kRunning;
  if (pending_frame_.has_value()) {
    SubmitPendingFrame();
    return;
  }
  if (eof_pending_) {
    CompleteEof();
    return;
  }
  BeginRead();
}

void RawPcmFileSource::BeginRead() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!source_session_) {
    Cancel();
    return;
  }
  const uint64_t writable_frames = source_session_->writable_audio_frames();
  if (writable_frames == 0) {
    BackendCommandResult writable =
        source_session_->RequestAudioWritableNotification(1);
    switch (writable.status) {
      case BackendCommandStatus::kAccepted:
        state_ = RawPcmFileSourceState::kWaitingForWritable;
        return;
      case BackendCommandStatus::kClosed:
        state_ = RawPcmFileSourceState::kCancelled;
        file_worker_->Reset();
        return;
      case BackendCommandStatus::kUnsupported:
      case BackendCommandStatus::kProtocolError:
        Fail(ErrorCode::kInvalidArgument,
             writable.diagnostic.empty()
                 ? "Unable to arm raw PCM file writable notification."
                 : std::move(writable.diagnostic));
        return;
      default:
        Fail(ErrorCode::kInvalidArgument,
             "PCM ingress returned an invalid writable-request status.");
        return;
    }
  }

  const uint64_t max_output_frames =
      std::min(options_.max_frames_per_read, writable_frames);
  base::CheckedNumeric<size_t> decodable_bytes(max_output_frames);
  decodable_bytes *= decoder_.bytes_per_frame();
  decodable_bytes -= decoder_.partial_byte_count();
  if (!decodable_bytes.IsValid() || decodable_bytes.ValueOrDie() == 0) {
    Fail(ErrorCode::kInvalidArgument,
         "Raw PCM file read capacity overflowed or became zero.");
    return;
  }
  const size_t maximum_decodable_bytes = decodable_bytes.ValueOrDie();
  const size_t requested_bytes =
      std::min({options_.max_bytes_per_read, maximum_decodable_bytes,
                kMaxRawPcmFileReadBytes});
  if (read_count_ == std::numeric_limits<uint64_t>::max()) {
    Fail(ErrorCode::kInvalidArgument,
         "Raw PCM file read counter overflowed.");
    return;
  }

  ++read_count_;
  state_ = RawPcmFileSourceState::kReading;
  file_worker_->Read(
      requested_bytes,
      base::BindOnce(&RawPcmFileSource::OnReadComplete,
                     weak_factory_.GetWeakPtr(), max_output_frames));
}

void RawPcmFileSource::OnReadComplete(uint64_t max_output_frames,
                                     bool succeeded,
                                     std::string diagnostic,
                                     std::vector<uint8_t> bytes) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (state_ != RawPcmFileSourceState::kReading) {
    return;
  }
  state_ = RawPcmFileSourceState::kRunning;
  if (!succeeded) {
    Fail(ErrorCode::kSourceIoFailed, std::move(diagnostic));
    return;
  }

  base::CheckedNumeric<uint64_t> total_bytes(bytes_read_);
  total_bytes += bytes.size();
  if (!total_bytes.IsValid()) {
    Fail(ErrorCode::kInvalidArgument,
         "Raw PCM file byte counter overflowed.");
    return;
  }
  bytes_read_ = total_bytes.ValueOrDie();
  if (bytes.empty()) {
    CompleteEof();
    return;
  }

  PcmDecodeResult decoded = decoder_.Decode(bytes, max_output_frames);
  if (decoded.bytes_consumed != bytes.size()) {
    Fail(ErrorCode::kMalformedPcm,
         "Raw PCM file decoder did not consume its bounded read.");
    return;
  }
  switch (decoded.status) {
    case PcmDecodeStatus::kDecoded:
      break;
    case PcmDecodeStatus::kNeedMoreData:
      SchedulePump(base::TimeDelta());
      return;
    case PcmDecodeStatus::kBackpressured:
    case PcmDecodeStatus::kInvalid:
      Fail(ErrorCode::kMalformedPcm,
           decoded.diagnostic.empty()
               ? "Raw PCM file decoder rejected a bounded read."
               : std::move(decoded.diagnostic));
      return;
    default:
      Fail(ErrorCode::kMalformedPcm,
           "Raw PCM file decoder returned an invalid status.");
      return;
  }

  if (decoded.frame_count == 0) {
    Fail(ErrorCode::kMalformedPcm,
         "Raw PCM file decoder produced an empty audio submission.");
    return;
  }
  base::CheckedNumeric<uint64_t> end_epoch_frame(next_epoch_frame_);
  end_epoch_frame += decoded.frame_count;
  if (!end_epoch_frame.IsValid()) {
    Fail(ErrorCode::kMalformedPcm,
         "Raw PCM file epoch frame index overflowed.");
    return;
  }

  const std::optional<int64_t> capture_time =
      CaptureTimeForFrame(next_epoch_frame_);
  if (!capture_time.has_value()) {
    Fail(ErrorCode::kMalformedPcm,
         "Raw PCM file capture timestamp overflowed.");
    return;
  }

  PcmAudioFrame frame;
  frame.source_epoch = source_epoch_;
  frame.first_frame_index = next_epoch_frame_;
  frame.frame_count = decoded.frame_count;
  frame.capture_time_ns = *capture_time;
  frame.samples =
      std::make_shared<const std::vector<int16_t>>(std::move(decoded.samples));
  eof_pending_ = false;
  pending_frame_ = std::move(frame);
  SubmitPendingFrame();
}

void RawPcmFileSource::SubmitPendingFrame() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!pending_frame_.has_value()) {
    Fail(ErrorCode::kInvalidArgument,
         "Raw PCM file source has no frame to submit.");
    return;
  }
  const uint64_t submitted_frames = pending_frame_->frame_count;
  base::CheckedNumeric<uint64_t> end_epoch_frame(next_epoch_frame_);
  end_epoch_frame += submitted_frames;
  if (!end_epoch_frame.IsValid()) {
    Fail(ErrorCode::kMalformedPcm,
         "Raw PCM file epoch frame index overflowed.");
    return;
  }

  if (!source_session_) {
    Cancel();
    return;
  }
  base::WeakPtr<RawPcmFileSource> weak_self = weak_factory_.GetWeakPtr();
  IngressAcceptResult result = source_session_->SubmitAudio(&*pending_frame_);
  if (!weak_self) {
    return;
  }
  switch (result.status) {
    case AudioSubmitStatus::kAccepted:
      if (pending_frame_->samples) {
        Fail(ErrorCode::kInvalidArgument,
             "PCM ingress accepted file audio without taking ownership.");
        return;
      }
      next_epoch_frame_ = end_epoch_frame.ValueOrDie();
      pending_frame_.reset();
      ScheduleAfterAcceptedFrame();
      return;
    case AudioSubmitStatus::kBackpressured:
      if (!pending_frame_->samples || result.required_frames != submitted_frames ||
          result.writable_frames >= result.required_frames) {
        Fail(ErrorCode::kInvalidArgument,
             "PCM ingress returned contradictory file backpressure state.");
        return;
      }
      state_ = RawPcmFileSourceState::kWaitingForWritable;
      return;
    case AudioSubmitStatus::kClosed:
      state_ = RawPcmFileSourceState::kCancelled;
      pending_frame_.reset();
      file_worker_->Reset();
      return;
    case AudioSubmitStatus::kInvalid:
      // SubmitAudio applies the configured malformed-source policy
      // synchronously. Do not report the same source error twice.
      Fail(ErrorCode::kMalformedPcm,
           result.diagnostic.empty()
               ? "PCM source session rejected decoded file audio."
               : std::move(result.diagnostic),
           /*report_to_source_session=*/false);
      return;
    case AudioSubmitStatus::kProtocolError:
      Fail(ErrorCode::kInvalidArgument,
           result.diagnostic.empty()
               ? "PCM source session rejected the exact file retry."
               : std::move(result.diagnostic),
           /*report_to_source_session=*/false);
      return;
    default:
      Fail(ErrorCode::kInvalidArgument,
           "PCM ingress returned an invalid audio-submit status.");
      return;
  }
}

void RawPcmFileSource::ResumeAfterWritable(uint64_t writable_frames) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (state_ != RawPcmFileSourceState::kWaitingForWritable) {
    return;
  }
  const uint64_t required_frames =
      pending_frame_.has_value() ? pending_frame_->frame_count : 1;
  if (writable_frames < required_frames) {
    return;
  }
  state_ = RawPcmFileSourceState::kRunning;
  SchedulePump(base::TimeDelta());
}

void RawPcmFileSource::ScheduleAfterAcceptedFrame() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!options_.realtime_pacing) {
    SchedulePump(base::TimeDelta());
    return;
  }
  std::optional<base::TimeDelta> pacing_offset =
      FrameOffset(next_epoch_frame_);
  if (!pacing_offset.has_value()) {
    Fail(ErrorCode::kInvalidArgument,
         "Raw PCM file pacing deadline overflowed.");
    return;
  }
  const base::TimeTicks deadline = pacing_origin_ + *pacing_offset;
  const base::TimeDelta delay =
      deadline > base::TimeTicks::Now()
          ? deadline - base::TimeTicks::Now()
          : base::TimeDelta();
  SchedulePump(delay);
}

std::optional<int64_t> RawPcmFileSource::FrameOffsetNanoseconds(
    uint64_t frame_index) const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  const uint32_t sample_rate = descriptor_.sample_rate_hz;
  if (sample_rate == 0) {
    return std::nullopt;
  }
  const uint64_t whole_seconds = frame_index / sample_rate;
  const uint64_t remainder = frame_index % sample_rate;
  base::CheckedNumeric<int64_t> nanoseconds(whole_seconds);
  nanoseconds *= 1000000000;
  nanoseconds += static_cast<int64_t>(
      (remainder * 1000000000ULL) / sample_rate);
  if (!nanoseconds.IsValid()) {
    return std::nullopt;
  }
  return nanoseconds.ValueOrDie();
}

std::optional<base::TimeDelta> RawPcmFileSource::FrameOffset(
    uint64_t frame_index) const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  const std::optional<int64_t> offset_ns =
      FrameOffsetNanoseconds(frame_index);
  return offset_ns.has_value()
             ? std::optional<base::TimeDelta>(base::Nanoseconds(*offset_ns))
             : std::nullopt;
}

std::optional<int64_t> RawPcmFileSource::CaptureTimeForFrame(
    uint64_t frame_index) const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  const std::optional<int64_t> offset_ns =
      FrameOffsetNanoseconds(frame_index);
  if (!offset_ns.has_value()) {
    return std::nullopt;
  }
  base::CheckedNumeric<int64_t> capture_time(capture_origin_ns_);
  capture_time += *offset_ns;
  if (!capture_time.IsValid()) {
    return std::nullopt;
  }
  return capture_time.ValueOrDie();
}

void RawPcmFileSource::CompleteEof() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!source_session_) {
    Cancel();
    return;
  }
  TypeValidationResult finish = decoder_.Finish();
  if (!finish.ok()) {
    Fail(ErrorCode::kMalformedPcm, std::move(finish.diagnostic));
    return;
  }
  base::WeakPtr<RawPcmFileSource> weak_self = weak_factory_.GetWeakPtr();
  SessionCommandResult ended = source_session_->HandleSourceEnd(
      source_epoch_, /*clean=*/true, "Raw PCM file reached EOF.");
  if (!weak_self) {
    return;
  }
  if (ended.status != SessionCommandStatus::kAccepted &&
      ended.status != SessionCommandStatus::kPending &&
      ended.status != SessionCommandStatus::kCompleted) {
    Fail(ErrorCode::kInvalidArgument,
         ended.diagnostic.empty()
             ? "Unable to serialize raw PCM file EOF with the session."
             : std::move(ended.diagnostic),
         /*report_to_source_session=*/false);
    return;
  }

  eof_pending_ = false;
  state_ = RawPcmFileSourceState::kCompleted;
  file_worker_->Reset();
  observer_->OnRawPcmFileEof(source_epoch_, next_epoch_frame_);
}

void RawPcmFileSource::Fail(ErrorCode code,
                            std::string diagnostic,
                            bool report_to_source_session) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (IsTerminalState(state_)) {
    return;
  }
  state_ = RawPcmFileSourceState::kFailed;
  pump_scheduled_ = false;
  eof_pending_ = false;
  pending_frame_.reset();
  if (file_worker_) {
    file_worker_->Reset();
  }
  std::string observer_diagnostic = diagnostic;
  if (report_to_source_session && source_session_) {
    base::WeakPtr<RawPcmFileSource> weak_self = weak_factory_.GetWeakPtr();
    SessionCommandResult handled = source_session_->HandleSourceError(
        source_epoch_, code, diagnostic);
    if (!weak_self) {
      return;
    }
    if (handled.status != SessionCommandStatus::kAccepted &&
        handled.status != SessionCommandStatus::kPending &&
        handled.status != SessionCommandStatus::kCompleted &&
        !handled.diagnostic.empty()) {
      observer_diagnostic.append(" Session policy failure: ");
      observer_diagnostic.append(handled.diagnostic);
    }
  }
  observer_->OnRawPcmFileError(
      {code, source_epoch_, next_epoch_frame_, std::move(observer_diagnostic)});
}

}  // namespace speech_harness
