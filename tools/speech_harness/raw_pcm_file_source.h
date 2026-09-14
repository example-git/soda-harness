#ifndef TOOLS_SPEECH_HARNESS_RAW_PCM_FILE_SOURCE_H_
#define TOOLS_SPEECH_HARNESS_RAW_PCM_FILE_SOURCE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "base/files/file_path.h"
#include "base/functional/callback.h"
#include "base/memory/weak_ptr.h"
#include "base/sequence_checker.h"
#include "base/task/sequenced_task_runner.h"
#include "base/time/time.h"
#include "tools/speech_harness/pcm_byte_stream_decoder.h"
#include "tools/speech_harness/pcm_source_session.h"
#include "tools/speech_harness/streaming_types.h"

namespace speech_harness {

inline constexpr size_t kMaxRawPcmFileReadBytes = 64 * 1024;

struct RawPcmFileSourceOptions {
  base::FilePath path;
  uint64_t max_frames_per_read = 0;
  size_t max_bytes_per_read = 0;
  // Real-time pacing is an explicit deterministic-fixture option. It is not a
  // recognition-session or backend setting.
  bool realtime_pacing = false;
};

enum class RawPcmFilePrepareStatus {
  kPrepared,
  kInvalidOptions,
  kOpenFailed,
  kCancelled,
};

struct RawPcmFilePrepareResult {
  RawPcmFilePrepareStatus status =
      RawPcmFilePrepareStatus::kInvalidOptions;
  ErrorCode error_code = ErrorCode::kInvalidArgument;
  std::string diagnostic;

  bool ok() const { return status == RawPcmFilePrepareStatus::kPrepared; }
};

struct RawPcmFileSourceError {
  ErrorCode code = ErrorCode::kSourceIoFailed;
  SourceEpochId source_epoch = 0;
  uint64_t next_epoch_frame = 0;
  std::string diagnostic;
};

class RawPcmFileSourceObserver {
 public:
  virtual ~RawPcmFileSourceObserver() = default;

  // EOF means exact file input has ended and the session has serialized its
  // startup-selected EOF policy. It does not claim backend STOP or session
  // completion.
  virtual void OnRawPcmFileEof(SourceEpochId source_epoch,
                               uint64_t total_frames) = 0;
  virtual void OnRawPcmFileError(RawPcmFileSourceError error) = 0;
};

enum class RawPcmFileSourceState {
  kCreated,
  kPreparing,
  kPrepared,
  kRunning,
  kReading,
  kWaitingForWritable,
  kPacing,
  kCompleted,
  kFailed,
  kCancelled,
};

class RawPcmFileWorkerProxy;

// A deterministic finite-source fixture around the primary live PCM session
// boundary. File I/O runs on file_task_runner. All state, decoding, source
// session calls, and observer calls run on the construction sequence.
class RawPcmFileSource {
 public:
  using PrepareCallback = base::OnceCallback<void(RawPcmFilePrepareResult)>;

  RawPcmFileSource(
      RawPcmFileSourceOptions options,
      PcmStreamDescriptor descriptor,
      RawPcmFileSourceObserver* observer,
      scoped_refptr<base::SequencedTaskRunner> file_task_runner);
  RawPcmFileSource(const RawPcmFileSource&) = delete;
  RawPcmFileSource& operator=(const RawPcmFileSource&) = delete;
  ~RawPcmFileSource();

  TypeValidationResult configuration_validation() const;

  // Prepare opens the file asynchronously so startup failure can be resolved
  // before a recognition backend is started.
  void Prepare(PrepareCallback callback);
  // Start may be called once after successful preparation and backend
  // negotiation. It attaches the source-facing session boundary, opens exactly
  // one process-monotonic timestamped source epoch, and begins incremental
  // reads. Timestamps describe the unchanged file frame timeline; they do not
  // pace, resample, or otherwise modify the PCM.
  BackendCommandResult Start(PcmSourceSession* source_session,
                             SourceEpochId source_epoch);

  // The session forwards writable capacity here. The retry remains posted and
  // non-reentrant even if this call occurs while a source operation is on the
  // stack.
  void OnIngressWritable(uint64_t writable_frames);

  // Cancels only this adapter. Session stop/abort ownership remains with the
  // coordinator; Cancel does not infer either operation.
  void Cancel();

  RawPcmFileSourceState state() const { return state_; }
  uint64_t next_epoch_frame() const { return next_epoch_frame_; }
  uint64_t read_count() const { return read_count_; }
  uint64_t bytes_read() const { return bytes_read_; }
  bool has_pending_retry() const { return pending_frame_.has_value(); }
  uint64_t pending_frames() const {
    return pending_frame_.has_value() ? pending_frame_->frame_count : 0;
  }

 private:
  void OnPrepared(PrepareCallback callback,
                  bool opened,
                  std::string diagnostic);
  void SchedulePump(base::TimeDelta delay);
  void Pump();
  void BeginRead();
  void OnReadComplete(uint64_t max_output_frames,
                      bool succeeded,
                      std::string diagnostic,
                      std::vector<uint8_t> bytes);
  void SubmitPendingFrame();
  void ResumeAfterWritable(uint64_t writable_frames);
  void ScheduleAfterAcceptedFrame();
  std::optional<int64_t> FrameOffsetNanoseconds(uint64_t frame_index) const;
  std::optional<base::TimeDelta> FrameOffset(uint64_t frame_index) const;
  std::optional<int64_t> CaptureTimeForFrame(uint64_t frame_index) const;
  void CompleteEof();
  void Fail(ErrorCode code,
            std::string diagnostic,
            bool report_to_source_session = true);

  const RawPcmFileSourceOptions options_;
  const PcmStreamDescriptor descriptor_;
  base::WeakPtr<PcmSourceSession> source_session_;
  RawPcmFileSourceObserver* const observer_;
  const scoped_refptr<base::SequencedTaskRunner> owner_task_runner_;
  TypeValidationResult configuration_validation_;
  PcmByteStreamDecoder decoder_;
  std::unique_ptr<RawPcmFileWorkerProxy> file_worker_;

  RawPcmFileSourceState state_ = RawPcmFileSourceState::kCreated;
  SourceEpochId source_epoch_ = 0;
  uint64_t next_epoch_frame_ = 0;
  uint64_t read_count_ = 0;
  uint64_t bytes_read_ = 0;
  bool pump_scheduled_ = false;
  bool eof_pending_ = false;
  std::optional<PcmAudioFrame> pending_frame_;
  base::TimeTicks pacing_origin_;
  int64_t capture_origin_ns_ = 0;

  SEQUENCE_CHECKER(sequence_checker_);
  base::WeakPtrFactory<RawPcmFileSource> weak_factory_{this};
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_RAW_PCM_FILE_SOURCE_H_
