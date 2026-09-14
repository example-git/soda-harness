#ifndef TOOLS_SPEECH_HARNESS_RAW_TCP_PCM_SOURCE_H_
#define TOOLS_SPEECH_HARNESS_RAW_TCP_PCM_SOURCE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "base/files/scoped_file.h"
#include "base/functional/callback.h"
#include "base/memory/weak_ptr.h"
#include "base/sequence_checker.h"
#include "base/task/sequenced_task_runner.h"
#include "base/files/file_descriptor_watcher_posix.h"
#include "tools/speech_harness/pcm_byte_stream_decoder.h"
#include "tools/speech_harness/pcm_source_session.h"
#include "tools/speech_harness/streaming_types.h"

namespace speech_harness {

inline constexpr size_t kMaxRawTcpPcmReadBytes = 64 * 1024;

struct RawTcpPcmSourceOptions {
  // Version 1 accepts a numeric IPv4 address. Use 0.0.0.0 only on a trusted
  // deployment boundary: this PCM protocol has no authentication or transport
  // encryption.
  std::string listen_address = "127.0.0.1";
  uint16_t listen_port = 0;
  int listen_backlog = 1;
  uint64_t max_frames_per_read = 0;
  size_t max_bytes_per_read = 0;
  bool stop_on_eof = false;
  bool persistent_listener = false;
};

enum class RawTcpPcmPrepareStatus {
  kPrepared,
  kInvalidOptions,
  kBindFailed,
  kCancelled,
};

struct RawTcpPcmPrepareResult {
  RawTcpPcmPrepareStatus status = RawTcpPcmPrepareStatus::kInvalidOptions;
  ErrorCode error_code = ErrorCode::kInvalidArgument;
  std::string diagnostic;
  std::string bound_address;
  uint16_t bound_port = 0;

  bool ok() const { return status == RawTcpPcmPrepareStatus::kPrepared; }
};

struct RawTcpPcmSourceError {
  ErrorCode code = ErrorCode::kSourceIoFailed;
  SourceEpochId source_epoch = 0;
  uint64_t next_epoch_frame = 0;
  std::string diagnostic;
};

class RawTcpPcmSourceObserver {
 public:
  virtual ~RawTcpPcmSourceObserver() = default;

  virtual void OnRawTcpPcmConnected(SourceEpochId source_epoch) = 0;
  virtual void OnRawTcpPcmEof(SourceEpochId source_epoch,
                              uint64_t total_frames,
                              bool awaiting_reconnect) = 0;
  virtual void OnRawTcpPcmError(RawTcpPcmSourceError error) = 0;
};

enum class RawTcpPcmSourceState {
  kCreated,
  kPrepared,
  kAccepting,
  kReading,
  kWaitingForWritable,
  kWaitingForReconnectBoundary,
  kWaitingForSession,
  kCompleted,
  kFailed,
  kCancelled,
};

// A bounded raw S16LE TCP source. The listener is bound before backend startup,
// but accept/read are armed only after the source session reports readiness.
// Socket readiness, decoding, source-session calls, and observer calls all run
// on the construction sequence, which must use an IO message pump.
class RawTcpPcmSource {
 public:
  using PrepareCallback = base::OnceCallback<void(RawTcpPcmPrepareResult)>;

  RawTcpPcmSource(RawTcpPcmSourceOptions options,
                  PcmStreamDescriptor descriptor,
                  RawTcpPcmSourceObserver* observer);
  RawTcpPcmSource(const RawTcpPcmSource&) = delete;
  RawTcpPcmSource& operator=(const RawTcpPcmSource&) = delete;
  ~RawTcpPcmSource();

  TypeValidationResult configuration_validation() const;

  // Performs finite nonblocking socket/bind/listen setup and posts the result.
  // It deliberately does not accept a peer before Start().
  void Prepare(PrepareCallback callback);
  BackendCommandResult Start(PcmSourceSession* source_session,
                             SourceEpochId first_source_epoch);

  void OnIngressWritable(uint64_t writable_frames);
  // Called after the named prior epoch's source boundary has reached the
  // backend. Stale or premature notifications cannot admit a later peer.
  void OnSourceEpochReady(SourceEpochId ending_epoch);
  BackendCommandResult DetachSession();
  void Cancel();

  RawTcpPcmSourceState state() const { return state_; }
  uint16_t bound_port() const { return bound_port_; }
  SourceEpochId active_source_epoch() const { return active_source_epoch_; }
  uint64_t next_epoch_frame() const { return next_epoch_frame_; }
  uint64_t connection_count() const { return connection_count_; }
  uint64_t rejected_connection_count() const {
    return rejected_connection_count_;
  }
  bool has_pending_connection() const { return pending_client_.is_valid(); }
  uint64_t read_count() const { return read_count_; }
  uint64_t bytes_read() const { return bytes_read_; }
  bool has_pending_retry() const { return pending_frame_.has_value(); }

 private:
  bool ArmAccept();
  void OnListenerReadable();
  void OpenAcceptedConnection(base::ScopedFD client);
  void ArmRead();
  void OnClientReadable();
  void SubmitPendingFrame();
  void ResumeAfterWritable(uint64_t writable_frames);
  void ResumeAfterSourceEpochReady(SourceEpochId ending_epoch);
  void HandleCleanEof();
  void HandleSocketFailure(ErrorCode code, std::string diagnostic);
  void WaitForReconnectBoundary();
  void CloseClient();
  void CloseAllDescriptors();
  void PostPrepareResult(PrepareCallback callback,
                         RawTcpPcmPrepareResult result);
  void DeliverPrepareResult(PrepareCallback callback,
                            RawTcpPcmPrepareResult result);
  void Fail(ErrorCode code,
            std::string diagnostic,
            bool report_to_source_session = true);

  const RawTcpPcmSourceOptions options_;
  const PcmStreamDescriptor descriptor_;
  RawTcpPcmSourceObserver* const observer_;
  const scoped_refptr<base::SequencedTaskRunner> owner_task_runner_;
  TypeValidationResult configuration_validation_;
  base::WeakPtr<PcmSourceSession> source_session_;

  base::ScopedFD listener_;
  base::ScopedFD client_;
  base::ScopedFD pending_client_;
  std::unique_ptr<base::FileDescriptorWatcher::Controller> accept_watcher_;
  std::unique_ptr<base::FileDescriptorWatcher::Controller> read_watcher_;
  std::unique_ptr<PcmByteStreamDecoder> decoder_;

  RawTcpPcmSourceState state_ = RawTcpPcmSourceState::kCreated;
  uint16_t bound_port_ = 0;
  SourceEpochId next_source_epoch_ = 0;
  SourceEpochId active_source_epoch_ = 0;
  SourceEpochId reconnect_ending_epoch_ = 0;
  uint64_t next_epoch_frame_ = 0;
  bool await_reconnect_on_eof_ = false;
  bool reconnect_on_source_error_ = false;
  uint64_t connection_count_ = 0;
  uint64_t rejected_connection_count_ = 0;
  uint64_t read_count_ = 0;
  uint64_t bytes_read_ = 0;
  std::optional<PcmAudioFrame> pending_frame_;

  SEQUENCE_CHECKER(sequence_checker_);
  base::WeakPtrFactory<RawTcpPcmSource> weak_factory_{this};
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_RAW_TCP_PCM_SOURCE_H_
