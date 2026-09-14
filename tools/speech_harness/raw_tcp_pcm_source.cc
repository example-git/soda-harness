#include "tools/speech_harness/raw_tcp_pcm_source.h"

#include <algorithm>
#include <cerrno>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include "base/check.h"
#include "base/functional/bind.h"
#include "base/location.h"
#include "base/numerics/checked_math.h"
#include "base/posix/eintr_wrapper.h"
#include "base/posix/safe_strerror.h"

namespace speech_harness {
namespace {

TypeValidationResult InvalidConfiguration(std::string diagnostic) {
  return {TypeValidationStatus::kInvalidArgument, std::move(diagnostic)};
}

bool IsTerminalState(RawTcpPcmSourceState state) {
  return state == RawTcpPcmSourceState::kCompleted ||
         state == RawTcpPcmSourceState::kFailed ||
         state == RawTcpPcmSourceState::kCancelled;
}

std::string ErrnoDiagnostic(std::string_view operation, int error) {
  std::string diagnostic(operation);
  diagnostic.append(": ");
  diagnostic.append(base::safe_strerror(error));
  return diagnostic;
}

}  // namespace

RawTcpPcmSource::RawTcpPcmSource(RawTcpPcmSourceOptions options,
                                 PcmStreamDescriptor descriptor,
                                 RawTcpPcmSourceObserver* observer)
    : options_(std::move(options)),
      descriptor_(std::move(descriptor)),
      observer_(observer),
      owner_task_runner_(base::SequencedTaskRunner::GetCurrentDefault()),
      configuration_validation_(ValidateV1PcmCapabilities(descriptor_)) {
  CHECK(owner_task_runner_);
  if (!configuration_validation_.ok()) {
    return;
  }
  if (!observer_) {
    configuration_validation_ =
        InvalidConfiguration("Raw TCP PCM source requires an observer.");
  } else if (options_.listen_address.empty()) {
    configuration_validation_ =
        InvalidConfiguration("Raw TCP PCM listen address is empty.");
  } else {
    in_addr parsed_address = {};
    if (inet_pton(AF_INET, options_.listen_address.c_str(), &parsed_address) !=
        1) {
      configuration_validation_ = InvalidConfiguration(
          "Raw TCP PCM listen address must be a numeric IPv4 address.");
    }
  }
  if (configuration_validation_.ok() && options_.listen_backlog != 1) {
    configuration_validation_ = InvalidConfiguration(
        "Raw TCP PCM version 1 requires a listen backlog of one.");
  } else if (configuration_validation_.ok() &&
             (options_.max_frames_per_read == 0 ||
              options_.max_bytes_per_read == 0 ||
              options_.max_bytes_per_read > kMaxRawTcpPcmReadBytes)) {
    configuration_validation_ = InvalidConfiguration(
        "Raw TCP PCM read bounds must be finite, positive, and at most 64 KiB.");
  } else if (configuration_validation_.ok()) {
    base::CheckedNumeric<size_t> maximum_decoded_bytes(
        options_.max_frames_per_read);
    maximum_decoded_bytes *= descriptor_.channel_count;
    maximum_decoded_bytes *= sizeof(int16_t);
    if (!maximum_decoded_bytes.IsValid()) {
      configuration_validation_ = InvalidConfiguration(
          "Raw TCP PCM frame bound overflows its decoded byte size.");
    }
  }
}

RawTcpPcmSource::~RawTcpPcmSource() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  Cancel();
}

TypeValidationResult RawTcpPcmSource::configuration_validation() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  return configuration_validation_;
}

void RawTcpPcmSource::Prepare(PrepareCallback callback) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!callback) {
    return;
  }

  RawTcpPcmPrepareResult result;
  if (!configuration_validation_.ok()) {
    state_ = RawTcpPcmSourceState::kFailed;
    result.status = RawTcpPcmPrepareStatus::kInvalidOptions;
    result.error_code = configuration_validation_.status ==
                                TypeValidationStatus::kUnsupported
                            ? ErrorCode::kCapabilityUnsupported
                            : ErrorCode::kInvalidArgument;
    result.diagnostic = configuration_validation_.diagnostic;
    PostPrepareResult(std::move(callback), std::move(result));
    return;
  }
  if (state_ != RawTcpPcmSourceState::kCreated) {
    result.status = RawTcpPcmPrepareStatus::kInvalidOptions;
    result.error_code = ErrorCode::kInvalidArgument;
    result.diagnostic = "Raw TCP PCM source may be prepared only once.";
    PostPrepareResult(std::move(callback), std::move(result));
    return;
  }

  base::ScopedFD listener(HANDLE_EINTR(socket(
      AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, IPPROTO_TCP)));
  if (!listener.is_valid()) {
    state_ = RawTcpPcmSourceState::kFailed;
    result.status = RawTcpPcmPrepareStatus::kBindFailed;
    result.error_code = ErrorCode::kSourceAdapterStartupFailed;
    result.diagnostic = ErrnoDiagnostic("Unable to create TCP PCM listener", errno);
    PostPrepareResult(std::move(callback), std::move(result));
    return;
  }

  int enabled = 1;
  if (HANDLE_EINTR(setsockopt(listener.get(), SOL_SOCKET, SO_REUSEADDR,
                              &enabled, sizeof(enabled))) != 0) {
    state_ = RawTcpPcmSourceState::kFailed;
    result.status = RawTcpPcmPrepareStatus::kBindFailed;
    result.error_code = ErrorCode::kSourceAdapterStartupFailed;
    result.diagnostic =
        ErrnoDiagnostic("Unable to configure TCP PCM listener", errno);
    PostPrepareResult(std::move(callback), std::move(result));
    return;
  }

  sockaddr_in address = {};
  address.sin_family = AF_INET;
  address.sin_port = htons(options_.listen_port);
  if (inet_pton(AF_INET, options_.listen_address.c_str(),
                &address.sin_addr) != 1) {
    state_ = RawTcpPcmSourceState::kFailed;
    result.status = RawTcpPcmPrepareStatus::kInvalidOptions;
    result.error_code = ErrorCode::kInvalidArgument;
    result.diagnostic =
        "Raw TCP PCM listen address must be a numeric IPv4 address.";
    PostPrepareResult(std::move(callback), std::move(result));
    return;
  }

  if (HANDLE_EINTR(bind(listener.get(),
                        reinterpret_cast<const sockaddr*>(&address),
                        sizeof(address))) != 0 ||
      HANDLE_EINTR(listen(listener.get(), options_.listen_backlog)) != 0) {
    const int error = errno;
    state_ = RawTcpPcmSourceState::kFailed;
    result.status = RawTcpPcmPrepareStatus::kBindFailed;
    result.error_code = ErrorCode::kSourceAdapterStartupFailed;
    result.diagnostic = ErrnoDiagnostic("Unable to bind/listen for TCP PCM", error);
    PostPrepareResult(std::move(callback), std::move(result));
    return;
  }

  sockaddr_in bound_address = {};
  socklen_t bound_size = sizeof(bound_address);
  if (getsockname(listener.get(), reinterpret_cast<sockaddr*>(&bound_address),
                  &bound_size) != 0 || bound_size != sizeof(bound_address)) {
    const int error = errno;
    state_ = RawTcpPcmSourceState::kFailed;
    result.status = RawTcpPcmPrepareStatus::kBindFailed;
    result.error_code = ErrorCode::kSourceAdapterStartupFailed;
    result.diagnostic =
        ErrnoDiagnostic("Unable to inspect bound TCP PCM listener", error);
    PostPrepareResult(std::move(callback), std::move(result));
    return;
  }

  listener_ = std::move(listener);
  bound_port_ = ntohs(bound_address.sin_port);
  state_ = RawTcpPcmSourceState::kPrepared;
  result.status = RawTcpPcmPrepareStatus::kPrepared;
  result.error_code = ErrorCode::kInvalidArgument;
  result.bound_address = options_.listen_address;
  result.bound_port = bound_port_;
  PostPrepareResult(std::move(callback), std::move(result));
}

BackendCommandResult RawTcpPcmSource::Start(PcmSourceSession* source_session,
                                            SourceEpochId first_source_epoch) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if ((state_ != RawTcpPcmSourceState::kPrepared &&
       state_ != RawTcpPcmSourceState::kWaitingForSession) ||
      !listener_.is_valid()) {
    return {BackendCommandStatus::kProtocolError,
            "Raw TCP PCM source is not ready for a session."};
  }
  base::WeakPtr<PcmSourceSession> source_endpoint =
      source_session ? source_session->GetWeakPtr()
                     : base::WeakPtr<PcmSourceSession>();
  if (!source_endpoint || !source_endpoint->ready_for_source()) {
    state_ = RawTcpPcmSourceState::kFailed;
    CloseAllDescriptors();
    return {BackendCommandStatus::kProtocolError,
            "Raw TCP PCM source requires a live, ready PCM source session."};
  }
  if (source_endpoint->pcm_descriptor() != descriptor_) {
    state_ = RawTcpPcmSourceState::kFailed;
    CloseAllDescriptors();
    return {BackendCommandStatus::kProtocolError,
            "Prepared TCP PCM descriptor does not match the session."};
  }
  if (first_source_epoch == 0 ||
      options_.max_frames_per_read >
          source_endpoint->max_queued_audio_frames()) {
    state_ = RawTcpPcmSourceState::kFailed;
    CloseAllDescriptors();
    return {BackendCommandStatus::kProtocolError,
            "TCP PCM epoch or read bound exceeds negotiated session limits."};
  }

  const SourceEofPolicy eof_policy = source_endpoint->source_eof_policy();
  switch (eof_policy) {
    case SourceEofPolicy::kStopAndDrain:
    case SourceEofPolicy::kAbort:
      await_reconnect_on_eof_ = false;
      break;
    case SourceEofPolicy::kAwaitReconnect:
      await_reconnect_on_eof_ = true;
      break;
  }
  if (await_reconnect_on_eof_ == options_.stop_on_eof) {
    state_ = RawTcpPcmSourceState::kFailed;
    CloseAllDescriptors();
    return {BackendCommandStatus::kProtocolError,
            "TCP PCM stop-on-EOF selection does not match the session EOF "
            "policy."};
  }

  switch (source_endpoint->source_error_policy()) {
    case SourceErrorPolicy::kAbortSession:
      reconnect_on_source_error_ = false;
      break;
    case SourceErrorPolicy::kDrainThenAwaitReconnect:
    case SourceErrorPolicy::kEndEpochImmediately:
      reconnect_on_source_error_ = true;
      break;
  }

  source_session_ = std::move(source_endpoint);
  next_source_epoch_ = first_source_epoch;
  state_ = RawTcpPcmSourceState::kAccepting;
  if (pending_client_.is_valid()) {
    OpenAcceptedConnection(std::move(pending_client_));
    return {BackendCommandStatus::kAccepted, {}};
  }
  if (!ArmAccept()) {
    std::string diagnostic =
        "Unable to watch the TCP PCM listener for connections.";
    Fail(ErrorCode::kSourceIoFailed, diagnostic,
         /*report_to_source_session=*/false);
    return {BackendCommandStatus::kProtocolError, std::move(diagnostic)};
  }
  return {BackendCommandStatus::kAccepted, {}};
}

void RawTcpPcmSource::OnIngressWritable(uint64_t writable_frames) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (IsTerminalState(state_)) {
    return;
  }
  owner_task_runner_->PostTask(
      FROM_HERE,
      base::BindOnce(&RawTcpPcmSource::ResumeAfterWritable,
                     weak_factory_.GetWeakPtr(), writable_frames));
}

void RawTcpPcmSource::OnSourceEpochReady(SourceEpochId ending_epoch) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (IsTerminalState(state_)) {
    return;
  }
  owner_task_runner_->PostTask(
      FROM_HERE,
      base::BindOnce(&RawTcpPcmSource::ResumeAfterSourceEpochReady,
                     weak_factory_.GetWeakPtr(), ending_epoch));
}

BackendCommandResult RawTcpPcmSource::DetachSession() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!options_.persistent_listener || !listener_.is_valid() ||
      IsTerminalState(state_)) {
    return {BackendCommandStatus::kClosed,
            "Raw TCP PCM listener cannot detach its session."};
  }
  CloseClient();
  decoder_.reset();
  pending_frame_.reset();
  source_session_ = base::WeakPtr<PcmSourceSession>();
  active_source_epoch_ = 0;
  reconnect_ending_epoch_ = 0;
  next_epoch_frame_ = 0;
  state_ = RawTcpPcmSourceState::kWaitingForSession;
  if (!ArmAccept()) {
    Fail(ErrorCode::kSourceIoFailed,
         "Unable to watch the persistent TCP PCM listener between sessions.",
         /*report_to_source_session=*/false);
    return {BackendCommandStatus::kProtocolError,
            "Unable to watch the persistent TCP PCM listener between "
            "sessions."};
  }
  return {BackendCommandStatus::kAccepted, {}};
}

void RawTcpPcmSource::Cancel() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (IsTerminalState(state_)) {
    return;
  }
  state_ = RawTcpPcmSourceState::kCancelled;
  reconnect_ending_epoch_ = 0;
  pending_frame_.reset();
  decoder_.reset();
  source_session_ = base::WeakPtr<PcmSourceSession>();
  CloseAllDescriptors();
}

bool RawTcpPcmSource::ArmAccept() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  const bool may_accept =
      state_ == RawTcpPcmSourceState::kAccepting ||
      (options_.persistent_listener &&
       state_ != RawTcpPcmSourceState::kCreated &&
       state_ != RawTcpPcmSourceState::kPrepared && !IsTerminalState(state_));
  if (!may_accept || !listener_.is_valid()) {
    return false;
  }
  if (accept_watcher_) {
    return true;
  }
  accept_watcher_ = base::FileDescriptorWatcher::WatchReadable(
      listener_.get(),
      base::BindRepeating(&RawTcpPcmSource::OnListenerReadable,
                          weak_factory_.GetWeakPtr()));
  return accept_watcher_ != nullptr;
}

void RawTcpPcmSource::OnListenerReadable() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  accept_watcher_.reset();
  if (!listener_.is_valid() || IsTerminalState(state_)) {
    return;
  }

  base::ScopedFD client(HANDLE_EINTR(accept4(
      listener_.get(), nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC)));
  if (!client.is_valid()) {
    const int error = errno;
    if (error == EAGAIN || error == EWOULDBLOCK || error == ECONNABORTED ||
        error == EPROTO) {
      if (!ArmAccept()) {
        Fail(ErrorCode::kSourceIoFailed,
             "Unable to rearm the TCP PCM listener after a transient accept "
             "failure.");
      }
      return;
    }
    Fail(ErrorCode::kSourceIoFailed,
         ErrnoDiagnostic("Unable to accept TCP PCM peer", error));
    return;
  }

  int enabled = 1;
  HANDLE_EINTR(setsockopt(client.get(), IPPROTO_TCP, TCP_NODELAY, &enabled,
                          sizeof(enabled)));
  HANDLE_EINTR(setsockopt(client.get(), SOL_SOCKET, SO_KEEPALIVE, &enabled,
                          sizeof(enabled)));
  if (state_ == RawTcpPcmSourceState::kAccepting) {
    OpenAcceptedConnection(std::move(client));
    return;
  }
  if (!options_.persistent_listener) {
    return;
  }
  if (!pending_client_.is_valid()) {
    pending_client_ = std::move(client);
  } else {
    if (rejected_connection_count_ == std::numeric_limits<uint64_t>::max()) {
      Fail(ErrorCode::kSourceIoFailed,
           "Raw TCP PCM rejected connection counter overflowed.");
      return;
    }
    ++rejected_connection_count_;
  }
  if (!ArmAccept()) {
    Fail(ErrorCode::kSourceIoFailed,
         "Unable to rearm the persistent TCP PCM listener.");
  }
}

void RawTcpPcmSource::OpenAcceptedConnection(base::ScopedFD client) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!source_session_ || !source_session_->ready_for_source()) {
    Cancel();
    return;
  }
  if (connection_count_ == std::numeric_limits<uint64_t>::max()) {
    Fail(ErrorCode::kSourceIoFailed,
         "Raw TCP PCM connection counter overflowed.");
    return;
  }

  client_ = std::move(client);
  decoder_ = std::make_unique<PcmByteStreamDecoder>(descriptor_);
  next_epoch_frame_ = 0;
  pending_frame_.reset();
  SourceEpochTiming timing;
  base::WeakPtr<RawTcpPcmSource> weak_self = weak_factory_.GetWeakPtr();
  BackendCommandResult opened =
      source_session_->OpenSourceEpoch(next_source_epoch_, std::move(timing));
  if (!weak_self) {
    return;
  }
  if (opened.status != BackendCommandStatus::kAccepted) {
    CloseClient();
    Fail(ErrorCode::kSourceIoFailed,
         opened.diagnostic.empty()
             ? "Unable to open a source epoch for the accepted TCP peer."
             : std::move(opened.diagnostic));
    return;
  }

  active_source_epoch_ = next_source_epoch_;
  ++connection_count_;
  state_ = RawTcpPcmSourceState::kReading;
  observer_->OnRawTcpPcmConnected(active_source_epoch_);
  if (!weak_self) {
    return;
  }
  ArmRead();
  if (options_.persistent_listener && !ArmAccept()) {
    Fail(ErrorCode::kSourceIoFailed,
         "Unable to watch for a pending TCP PCM producer.");
  }
}

void RawTcpPcmSource::ArmRead() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (state_ != RawTcpPcmSourceState::kReading || !client_.is_valid() ||
      read_watcher_) {
    return;
  }
  read_watcher_ = base::FileDescriptorWatcher::WatchReadable(
      client_.get(),
      base::BindRepeating(&RawTcpPcmSource::OnClientReadable,
                          weak_factory_.GetWeakPtr()));
  if (!read_watcher_) {
    HandleSocketFailure(
        ErrorCode::kSourceIoFailed,
        "Unable to watch the TCP PCM peer for incoming audio.");
  }
}

void RawTcpPcmSource::OnClientReadable() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  read_watcher_.reset();
  if (state_ != RawTcpPcmSourceState::kReading || !client_.is_valid() ||
      !decoder_) {
    return;
  }
  if (!source_session_) {
    Cancel();
    return;
  }

  const uint64_t writable_frames = source_session_->writable_audio_frames();
  if (writable_frames == 0) {
    BackendCommandResult writable =
        source_session_->RequestAudioWritableNotification(1);
    if (writable.status == BackendCommandStatus::kAccepted) {
      state_ = RawTcpPcmSourceState::kWaitingForWritable;
      return;
    }
    if (writable.status == BackendCommandStatus::kClosed) {
      Cancel();
      return;
    }
    Fail(ErrorCode::kSourceIoFailed,
         writable.diagnostic.empty()
             ? "Unable to arm TCP PCM writable notification."
             : std::move(writable.diagnostic));
    return;
  }

  const uint64_t max_output_frames =
      std::min(options_.max_frames_per_read, writable_frames);
  base::CheckedNumeric<size_t> decodable_bytes(max_output_frames);
  decodable_bytes *= decoder_->bytes_per_frame();
  decodable_bytes -= decoder_->partial_byte_count();
  if (!decodable_bytes.IsValid() || decodable_bytes.ValueOrDie() == 0) {
    Fail(ErrorCode::kSourceIoFailed,
         "TCP PCM read capacity overflowed or became zero.");
    return;
  }
  const size_t requested_bytes = std::min<size_t>(
      options_.max_bytes_per_read, decodable_bytes.ValueOrDie());
  std::vector<uint8_t> bytes(requested_bytes);
  const ssize_t received = HANDLE_EINTR(recv(
      client_.get(), bytes.data(), bytes.size(), MSG_DONTWAIT));
  if (received == 0) {
    HandleCleanEof();
    return;
  }
  if (received < 0) {
    const int error = errno;
    if (error == EAGAIN || error == EWOULDBLOCK) {
      ArmRead();
      return;
    }
    HandleSocketFailure(
        error == ECONNRESET || error == ETIMEDOUT
            ? ErrorCode::kSourceDisconnected
            : ErrorCode::kSourceIoFailed,
        ErrnoDiagnostic("Unable to read TCP PCM peer", error));
    return;
  }

  if (read_count_ == std::numeric_limits<uint64_t>::max()) {
    Fail(ErrorCode::kSourceIoFailed, "Raw TCP PCM read counter overflowed.");
    return;
  }
  ++read_count_;
  base::CheckedNumeric<uint64_t> total_bytes(bytes_read_);
  total_bytes += static_cast<uint64_t>(received);
  if (!total_bytes.IsValid()) {
    Fail(ErrorCode::kSourceIoFailed, "Raw TCP PCM byte counter overflowed.");
    return;
  }
  bytes_read_ = total_bytes.ValueOrDie();
  bytes.resize(static_cast<size_t>(received));

  PcmDecodeResult decoded = decoder_->Decode(bytes, max_output_frames);
  if (decoded.bytes_consumed != bytes.size()) {
    HandleSocketFailure(
        ErrorCode::kMalformedPcm,
        "TCP PCM decoder did not consume its bounded socket read.");
    return;
  }
  switch (decoded.status) {
    case PcmDecodeStatus::kDecoded:
      break;
    case PcmDecodeStatus::kNeedMoreData:
      ArmRead();
      return;
    case PcmDecodeStatus::kBackpressured:
    case PcmDecodeStatus::kInvalid:
      HandleSocketFailure(
          ErrorCode::kMalformedPcm,
          decoded.diagnostic.empty()
              ? "TCP PCM decoder rejected a bounded socket read."
              : std::move(decoded.diagnostic));
      return;
  }
  if (decoded.frame_count == 0) {
    HandleSocketFailure(ErrorCode::kMalformedPcm,
                        "TCP PCM decoder produced an empty submission.");
    return;
  }

  base::CheckedNumeric<uint64_t> end_epoch_frame(next_epoch_frame_);
  end_epoch_frame += decoded.frame_count;
  if (!end_epoch_frame.IsValid()) {
    HandleSocketFailure(ErrorCode::kMalformedPcm,
                        "TCP PCM epoch frame index overflowed.");
    return;
  }

  PcmAudioFrame frame;
  frame.source_epoch = active_source_epoch_;
  frame.first_frame_index = next_epoch_frame_;
  frame.frame_count = decoded.frame_count;
  // Raw TCP carries no capture clock. Socket receipt time is not mislabeled as
  // producer capture time; ingress acceptance is measured separately.
  frame.capture_time_ns.reset();
  frame.samples =
      std::make_shared<const std::vector<int16_t>>(std::move(decoded.samples));
  pending_frame_ = std::move(frame);
  SubmitPendingFrame();
}

void RawTcpPcmSource::SubmitPendingFrame() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!pending_frame_.has_value() || !source_session_) {
    Cancel();
    return;
  }
  const uint64_t submitted_frames = pending_frame_->frame_count;
  base::CheckedNumeric<uint64_t> end_epoch_frame(next_epoch_frame_);
  end_epoch_frame += submitted_frames;
  if (!end_epoch_frame.IsValid()) {
    HandleSocketFailure(ErrorCode::kMalformedPcm,
                        "TCP PCM epoch frame index overflowed.");
    return;
  }

  base::WeakPtr<RawTcpPcmSource> weak_self = weak_factory_.GetWeakPtr();
  IngressAcceptResult result = source_session_->SubmitAudio(&*pending_frame_);
  if (!weak_self) {
    return;
  }
  switch (result.status) {
    case AudioSubmitStatus::kAccepted:
      if (pending_frame_->samples) {
        Fail(ErrorCode::kSourceIoFailed,
             "PCM ingress accepted TCP audio without taking ownership.");
        return;
      }
      next_epoch_frame_ = end_epoch_frame.ValueOrDie();
      pending_frame_.reset();
      state_ = RawTcpPcmSourceState::kReading;
      ArmRead();
      return;
    case AudioSubmitStatus::kBackpressured:
      if (!pending_frame_->samples ||
          result.required_frames != submitted_frames ||
          result.writable_frames >= result.required_frames) {
        Fail(ErrorCode::kSourceIoFailed,
             "PCM ingress returned contradictory TCP backpressure state.");
        return;
      }
      state_ = RawTcpPcmSourceState::kWaitingForWritable;
      return;
    case AudioSubmitStatus::kClosed:
      Cancel();
      return;
    case AudioSubmitStatus::kInvalid: {
      // RecognitionSessionCoordinator has already applied the configured
      // source-error policy synchronously. Do not report the same malformed
      // range to the session a second time.
      const SourceEpochId failed_epoch = active_source_epoch_;
      const uint64_t failed_at_frame = next_epoch_frame_;
      std::string observer_diagnostic =
          result.diagnostic.empty()
              ? "PCM source session rejected decoded TCP audio."
              : std::move(result.diagnostic);
      CloseClient();
      decoder_.reset();
      pending_frame_.reset();
      if (reconnect_on_source_error_ && source_session_ &&
          source_session_->ready_for_source()) {
        WaitForReconnectBoundary();
        if (!weak_self ||
            state_ != RawTcpPcmSourceState::kWaitingForReconnectBoundary) {
          return;
        }
      } else if (options_.persistent_listener && listener_.is_valid()) {
        source_session_ = base::WeakPtr<PcmSourceSession>();
        active_source_epoch_ = 0;
        reconnect_ending_epoch_ = 0;
        next_epoch_frame_ = 0;
        state_ = RawTcpPcmSourceState::kWaitingForSession;
      } else {
        state_ = RawTcpPcmSourceState::kFailed;
        active_source_epoch_ = 0;
        listener_.reset();
      }
      observer_->OnRawTcpPcmError(
          {ErrorCode::kMalformedPcm, failed_epoch, failed_at_frame,
           std::move(observer_diagnostic)});
      return;
    }
    case AudioSubmitStatus::kProtocolError:
      Fail(ErrorCode::kSourceIoFailed,
           result.diagnostic.empty()
               ? "PCM source session rejected the exact TCP retry."
               : std::move(result.diagnostic),
           /*report_to_source_session=*/false);
      return;
  }
}

void RawTcpPcmSource::ResumeAfterWritable(uint64_t writable_frames) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (state_ != RawTcpPcmSourceState::kWaitingForWritable) {
    return;
  }
  const uint64_t required_frames =
      pending_frame_.has_value() ? pending_frame_->frame_count : 1;
  if (writable_frames < required_frames) {
    return;
  }
  if (pending_frame_.has_value()) {
    SubmitPendingFrame();
    return;
  }
  state_ = RawTcpPcmSourceState::kReading;
  ArmRead();
}

void RawTcpPcmSource::ResumeAfterSourceEpochReady(
    SourceEpochId ending_epoch) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (state_ != RawTcpPcmSourceState::kWaitingForReconnectBoundary ||
      ending_epoch != reconnect_ending_epoch_) {
    return;
  }
  if (!source_session_ || !source_session_->ready_for_source()) {
    Cancel();
    return;
  }
  reconnect_ending_epoch_ = 0;
  state_ = RawTcpPcmSourceState::kAccepting;
  if (!ArmAccept()) {
    Fail(ErrorCode::kSourceIoFailed,
         "Unable to watch the TCP PCM listener for a reconnecting peer.");
  }
}

void RawTcpPcmSource::HandleCleanEof() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  CloseClient();
  if (!decoder_) {
    Fail(ErrorCode::kSourceIoFailed,
         "TCP PCM decoder disappeared before EOF.");
    return;
  }
  TypeValidationResult finished = decoder_->Finish();
  decoder_.reset();
  if (!finished.ok()) {
    HandleSocketFailure(ErrorCode::kMalformedPcm,
                        std::move(finished.diagnostic));
    return;
  }
  if (!source_session_) {
    Cancel();
    return;
  }

  const SourceEpochId ended_epoch = active_source_epoch_;
  base::WeakPtr<RawTcpPcmSource> weak_self = weak_factory_.GetWeakPtr();
  SessionCommandResult ended = source_session_->HandleSourceEnd(
      ended_epoch, /*clean=*/true, "TCP PCM peer reached EOF.");
  if (!weak_self) {
    return;
  }
  if (ended.status != SessionCommandStatus::kAccepted &&
      ended.status != SessionCommandStatus::kPending &&
      ended.status != SessionCommandStatus::kCompleted) {
    Fail(ErrorCode::kSourceIoFailed,
         ended.diagnostic.empty()
             ? "Unable to serialize TCP PCM EOF with the session."
             : std::move(ended.diagnostic),
         /*report_to_source_session=*/false);
    return;
  }

  const uint64_t ended_frames = next_epoch_frame_;
  if (!await_reconnect_on_eof_) {
    active_source_epoch_ = 0;
    reconnect_ending_epoch_ = 0;
    source_session_ = base::WeakPtr<PcmSourceSession>();
    if (options_.persistent_listener) {
      next_epoch_frame_ = 0;
      state_ = RawTcpPcmSourceState::kWaitingForSession;
      if (!ArmAccept()) {
        Fail(ErrorCode::kSourceIoFailed,
             "Unable to watch the persistent TCP PCM listener after EOF.",
             /*report_to_source_session=*/false);
        return;
      }
    } else {
      state_ = RawTcpPcmSourceState::kCompleted;
      listener_.reset();
    }
  } else {
    WaitForReconnectBoundary();
    if (!weak_self ||
        state_ != RawTcpPcmSourceState::kWaitingForReconnectBoundary) {
      return;
    }
  }
  observer_->OnRawTcpPcmEof(ended_epoch, ended_frames,
                            await_reconnect_on_eof_);
}

void RawTcpPcmSource::HandleSocketFailure(ErrorCode code,
                                          std::string diagnostic) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  read_watcher_.reset();
  client_.reset();
  decoder_.reset();
  pending_frame_.reset();
  const SourceEpochId failed_epoch = active_source_epoch_;
  const uint64_t failed_at_frame = next_epoch_frame_;
  std::string observer_diagnostic = diagnostic;
  bool source_policy_accepted = false;
  base::WeakPtr<RawTcpPcmSource> weak_self = weak_factory_.GetWeakPtr();
  if (source_session_ && failed_epoch != 0) {
    SessionCommandResult handled = source_session_->HandleSourceError(
        failed_epoch, code, diagnostic);
    if (!weak_self) {
      return;
    }
    source_policy_accepted =
        handled.status == SessionCommandStatus::kAccepted ||
        handled.status == SessionCommandStatus::kPending ||
        handled.status == SessionCommandStatus::kCompleted;
    if (!source_policy_accepted && !handled.diagnostic.empty()) {
      observer_diagnostic.append(" Session policy failure: ");
      observer_diagnostic.append(handled.diagnostic);
    }
  }

  if (source_policy_accepted && reconnect_on_source_error_ && source_session_ &&
      source_session_->ready_for_source()) {
    WaitForReconnectBoundary();
    if (!weak_self ||
        state_ != RawTcpPcmSourceState::kWaitingForReconnectBoundary) {
      return;
    }
  } else if (source_policy_accepted && options_.persistent_listener &&
             listener_.is_valid()) {
    source_session_ = base::WeakPtr<PcmSourceSession>();
    active_source_epoch_ = 0;
    reconnect_ending_epoch_ = 0;
    next_epoch_frame_ = 0;
    state_ = RawTcpPcmSourceState::kWaitingForSession;
  } else {
    state_ = RawTcpPcmSourceState::kFailed;
    active_source_epoch_ = 0;
    listener_.reset();
  }
  observer_->OnRawTcpPcmError(
      {code, failed_epoch, failed_at_frame, std::move(observer_diagnostic)});
}

void RawTcpPcmSource::WaitForReconnectBoundary() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (active_source_epoch_ == 0) {
    Fail(ErrorCode::kSourceIoFailed,
         "Raw TCP PCM reconnect lost the ending source epoch.",
         /*report_to_source_session=*/false);
    return;
  }
  if (next_source_epoch_ == std::numeric_limits<SourceEpochId>::max()) {
    Fail(ErrorCode::kSourceIoFailed,
         "Raw TCP PCM source epoch identifier overflowed.",
         /*report_to_source_session=*/false);
    return;
  }
  ++next_source_epoch_;
  reconnect_ending_epoch_ = active_source_epoch_;
  active_source_epoch_ = 0;
  next_epoch_frame_ = 0;
  state_ = RawTcpPcmSourceState::kWaitingForReconnectBoundary;
}

void RawTcpPcmSource::CloseClient() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  read_watcher_.reset();
  client_.reset();
}

void RawTcpPcmSource::CloseAllDescriptors() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  accept_watcher_.reset();
  read_watcher_.reset();
  client_.reset();
  pending_client_.reset();
  listener_.reset();
}

void RawTcpPcmSource::PostPrepareResult(PrepareCallback callback,
                                           RawTcpPcmPrepareResult result) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  owner_task_runner_->PostTask(
      FROM_HERE,
      base::BindOnce(&RawTcpPcmSource::DeliverPrepareResult,
                     weak_factory_.GetWeakPtr(), std::move(callback),
                     std::move(result)));
}

void RawTcpPcmSource::DeliverPrepareResult(PrepareCallback callback,
                                          RawTcpPcmPrepareResult result) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (state_ == RawTcpPcmSourceState::kCancelled && result.ok()) {
    result.status = RawTcpPcmPrepareStatus::kCancelled;
    result.error_code = ErrorCode::kAborted;
    result.diagnostic =
        "Raw TCP PCM source was cancelled before preparation completed.";
    result.bound_address.clear();
    result.bound_port = 0;
  }
  std::move(callback).Run(std::move(result));
}

void RawTcpPcmSource::Fail(ErrorCode code,
                           std::string diagnostic,
                           bool report_to_source_session) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (IsTerminalState(state_)) {
    return;
  }
  state_ = RawTcpPcmSourceState::kFailed;
  pending_frame_.reset();
  decoder_.reset();
  CloseAllDescriptors();
  std::string observer_diagnostic = diagnostic;
  const SourceEpochId failed_epoch = active_source_epoch_;
  const uint64_t failed_at_frame = next_epoch_frame_;
  base::WeakPtr<RawTcpPcmSource> weak_self = weak_factory_.GetWeakPtr();
  if (report_to_source_session && source_session_) {
    SessionCommandResult handled =
        source_session_->FailSourceAdapterRuntime(code, diagnostic);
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
  active_source_epoch_ = 0;
  observer_->OnRawTcpPcmError(
      {code, failed_epoch, failed_at_frame, std::move(observer_diagnostic)});
}

}  // namespace speech_harness
