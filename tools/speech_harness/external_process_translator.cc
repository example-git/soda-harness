#include "tools/speech_harness/external_process_translator.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "base/check.h"
#include "base/files/file.h"
#include "base/files/file_descriptor_watcher_posix.h"
#include "base/files/scoped_file.h"
#include "base/functional/bind.h"
#include "base/location.h"
#include "base/memory/weak_ptr.h"
#include "base/no_destructor.h"
#include "base/numerics/checked_math.h"
#include "base/posix/eintr_wrapper.h"
#include "base/strings/string_util.h"
#include "base/synchronization/lock.h"
#include "base/task/sequenced_task_runner.h"
#include "base/threading/sequence_bound.h"
#include "base/timer/timer.h"
#include "tools/speech_harness/external_process_translator_protocol.h"

namespace speech_harness {
namespace {

constexpr size_t kPipeReadBytes = 16 * 1024;
constexpr size_t kCancelFrameReserveBytes = 64;
constexpr size_t kMaximumExternalTranslatorWireBytes =
    2 * kMaximumTranslationTextBytes;
constexpr size_t kMinimumNegotiatedWireBytes =
    kExternalTranslatorFrameHeaderBytes + 64;
constexpr base::TimeDelta kPreparationPollSlice = base::Milliseconds(20);
constexpr size_t kMaximumStderrReadsPerDrain = 4;
constexpr size_t kMaximumResponseFramesPerDrain = 64;
constexpr size_t kMaximumDeferredReapProcesses = 64;
constexpr char kProviderProtocolArgument[] =
    "--speech-harness-translator-v1";

class DeferredChildReaper {
 public:
  DeferredChildReaper() { std::thread(&DeferredChildReaper::Run, this).detach(); }
  DeferredChildReaper(const DeferredChildReaper&) = delete;
  DeferredChildReaper& operator=(const DeferredChildReaper&) = delete;

  bool TryReserve() {
    std::lock_guard<std::mutex> lock(lock_);
    if (processes_.size() + reservations_ >=
        kMaximumDeferredReapProcesses) {
      return false;
    }
    ++reservations_;
    return true;
  }

  void ReleaseReservation() {
    std::lock_guard<std::mutex> lock(lock_);
    CHECK_GT(reservations_, 0u);
    --reservations_;
  }

  void AddReserved(pid_t process_id) {
    std::lock_guard<std::mutex> lock(lock_);
    CHECK_GT(reservations_, 0u);
    --reservations_;
    processes_.push_back(process_id);
    wake_.notify_one();
  }

 private:
  void Run() {
    for (;;) {
      std::unique_lock<std::mutex> lock(lock_);
      wake_.wait(lock, [this]() { return !processes_.empty(); });
      for (auto it = processes_.begin(); it != processes_.end();) {
        int status = 0;
        const pid_t waited = HANDLE_EINTR(waitpid(*it, &status, WNOHANG));
        if (waited == *it || (waited < 0 && errno == ECHILD)) {
          it = processes_.erase(it);
        } else {
          ++it;
        }
      }
      if (!processes_.empty()) {
        wake_.wait_for(lock, std::chrono::milliseconds(10));
      }
    }
  }

  std::mutex lock_;
  std::condition_variable wake_;
  std::vector<pid_t> processes_;
  size_t reservations_ = 0;
};

DeferredChildReaper& GetDeferredChildReaper() {
  static base::NoDestructor<DeferredChildReaper> reaper;
  return *reaper;
}

TypeValidationResult InvalidConfiguration(std::string diagnostic) {
  return {TypeValidationStatus::kInvalidArgument, std::move(diagnostic)};
}

TranslatorFailure InternalFailure(std::string diagnostic) {
  return {TranslatorFailureCode::kInternal, false, std::move(diagnostic)};
}

TranslatorFailure UnavailableFailure(std::string diagnostic) {
  return {TranslatorFailureCode::kUnavailable, false, std::move(diagnostic)};
}

TranslationSubmitResult Rejected(TranslatorFailure failure) {
  return {TranslationSubmitStatus::kRejected, std::move(failure)};
}

TranslationSubmitResult Closed(std::string diagnostic) {
  return {TranslationSubmitStatus::kClosed,
          UnavailableFailure(std::move(diagnostic))};
}

bool TokensEqual(TranslationRequestToken left,
                 TranslationRequestToken right) {
  return left == right;
}

int PollTimeoutMilliseconds(base::TimeTicks deadline) {
  const base::TimeDelta remaining = deadline - base::TimeTicks::Now();
  if (remaining <= base::TimeDelta()) {
    return 0;
  }
  return static_cast<int>(std::min<int64_t>(
      remaining.InMillisecondsRoundedUp(), std::numeric_limits<int>::max()));
}

bool SetNonBlocking(int descriptor) {
  const int flags = HANDLE_EINTR(fcntl(descriptor, F_GETFL));
  return flags >= 0 &&
         HANDLE_EINTR(fcntl(descriptor, F_SETFL, flags | O_NONBLOCK)) == 0;
}

bool IsRegularFile(const base::FilePath& path) {
  struct stat info = {};
  return HANDLE_EINTR(stat(path.value().c_str(), &info)) == 0 &&
         S_ISREG(info.st_mode);
}

std::string FileErrorDiagnostic(std::string_view prefix) {
  return std::string(prefix) + ": " +
         base::File::ErrorToString(base::File::OSErrorToFileError(errno));
}

struct PipePair {
  base::ScopedFD read_end;
  base::ScopedFD write_end;
};

bool MoveAboveStandardDescriptors(base::ScopedFD* descriptor) {
  CHECK(descriptor);
  if (!descriptor->is_valid() || descriptor->get() > STDERR_FILENO) {
    return descriptor->is_valid();
  }
  const int duplicated = HANDLE_EINTR(
      fcntl(descriptor->get(), F_DUPFD_CLOEXEC, STDERR_FILENO + 1));
  if (duplicated < 0) {
    return false;
  }
  descriptor->reset(duplicated);
  return true;
}

std::optional<PipePair> CreatePipe() {
  int descriptors[2] = {-1, -1};
  if (HANDLE_EINTR(pipe2(descriptors, O_CLOEXEC)) != 0) {
    return std::nullopt;
  }
  PipePair pipe{base::ScopedFD(descriptors[0]),
                base::ScopedFD(descriptors[1])};
  if (!MoveAboveStandardDescriptors(&pipe.read_end) ||
      !MoveAboveStandardDescriptors(&pipe.write_end)) {
    return std::nullopt;
  }
  return pipe;
}

std::optional<PipePair> CreateSocketPair() {
  int descriptors[2] = {-1, -1};
  if (HANDLE_EINTR(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0,
                              descriptors)) != 0) {
    return std::nullopt;
  }
  PipePair pair{base::ScopedFD(descriptors[0]),
                base::ScopedFD(descriptors[1])};
  if (!MoveAboveStandardDescriptors(&pair.read_end) ||
      !MoveAboveStandardDescriptors(&pair.write_end)) {
    return std::nullopt;
  }
  return pair;
}

bool WriteAllUntil(int descriptor,
                   std::span<const uint8_t> bytes,
                   base::TimeTicks deadline) {
  size_t offset = 0;
  while (offset < bytes.size()) {
    const ssize_t written = HANDLE_EINTR(send(
        descriptor, bytes.data() + offset, bytes.size() - offset,
        MSG_NOSIGNAL));
    if (written > 0) {
      offset += static_cast<size_t>(written);
      continue;
    }
    if (written < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
      return false;
    }
    pollfd poll_descriptor = {descriptor, POLLOUT, 0};
    const int polled = HANDLE_EINTR(
        poll(&poll_descriptor, 1, PollTimeoutMilliseconds(deadline)));
    if (polled <= 0 ||
        (poll_descriptor.revents & (POLLERR | POLLHUP | POLLNVAL))) {
      return false;
    }
  }
  return true;
}

void DrainDiagnosticDescriptor(int descriptor,
                               size_t max_bytes,
                               std::string* diagnostic) {
  std::array<char, 4096> bytes{};
  for (size_t reads = 0; reads < kMaximumStderrReadsPerDrain; ++reads) {
    const ssize_t count =
        HANDLE_EINTR(read(descriptor, bytes.data(), bytes.size()));
    if (count <= 0) {
      return;
    }
    const size_t available =
        max_bytes - std::min(max_bytes, diagnostic->size());
    diagnostic->append(bytes.data(),
                       std::min(available, static_cast<size_t>(count)));
  }
}

std::string AppendProviderDiagnostic(std::string diagnostic,
                                     std::string_view provider_stderr) {
  if (provider_stderr.empty()) {
    return diagnostic;
  }
  diagnostic.append(" Provider stderr: ");
  if (base::IsStringUTF8(provider_stderr)) {
    diagnostic.append(provider_stderr);
  } else {
    diagnostic.append("[invalid UTF-8 omitted]");
  }
  if (diagnostic.size() > kMaximumTranslatorDiagnosticBytes) {
    std::string truncated;
    base::TruncateUTF8ToByteSize(diagnostic,
                                 kMaximumTranslatorDiagnosticBytes,
                                 &truncated);
    return truncated;
  }
  return diagnostic;
}

}  // namespace

struct ExternalProcessTranslatorPrepareCompletion {
  ExternalProcessTranslatorPrepareCompletion(
      scoped_refptr<base::SequencedTaskRunner> task_runner,
      ExternalProcessTranslator::PrepareCallback callback)
      : task_runner(std::move(task_runner)), callback(std::move(callback)) {}

  void Complete(ExternalProcessTranslatorPrepareResult result) {
    ExternalProcessTranslator::PrepareCallback callback_to_run;
    {
      base::AutoLock lock(callback_lock);
      callback_to_run = std::move(callback);
    }
    if (callback_to_run) {
      task_runner->PostTask(
          FROM_HERE,
          base::BindOnce(std::move(callback_to_run), std::move(result)));
    }
  }

  const scoped_refptr<base::SequencedTaskRunner> task_runner;
  base::Lock callback_lock;
  ExternalProcessTranslator::PrepareCallback callback
      GUARDED_BY(callback_lock);
};

struct ExternalProcessTranslatorSharedState {
  enum class Lifecycle {
    kCreated,
    kPreparing,
    kReady,
    kClosed,
  };

  struct OutboundFrame {
    uint64_t wire_request_id = 0;
    ExternalTranslatorMessageType type =
        ExternalTranslatorMessageType::kTranslate;
    std::vector<uint8_t> bytes;
  };

  struct PendingRequest {
    uint64_t wire_request_id = 0;
    TranslationRequest request;
    TranslationCallback callback;
    size_t retained_bytes = 0;
    bool sent = false;
    bool cancelled = false;
    bool cancel_queued = false;
  };

  struct IgnoredRequest {
    uint64_t wire_request_id = 0;
    TranslationRequestToken token;
    base::TimeTicks expires_at;
    size_t retained_bytes = 0;
  };

  explicit ExternalProcessTranslatorSharedState(
      ExternalProcessTranslatorOptions options)
      : options(std::move(options)),
        negotiated_max_wire_bytes(this->options.max_wire_message_bytes) {}

  const ExternalProcessTranslatorOptions options;
  mutable base::Lock lock;
  Lifecycle lifecycle GUARDED_BY(lock) = Lifecycle::kCreated;
  size_t negotiated_max_wire_bytes GUARDED_BY(lock);
  uint64_t next_wire_request_id GUARDED_BY(lock) = 1;
  size_t retained_bytes GUARDED_BY(lock) = 0;
  size_t ignored_retained_bytes GUARDED_BY(lock) = 0;
  size_t worker_write_retained_bytes GUARDED_BY(lock) = 0;
  std::deque<OutboundFrame> outbound GUARDED_BY(lock);
  std::deque<PendingRequest> pending GUARDED_BY(lock);
  std::deque<IgnoredRequest> ignored_requests GUARDED_BY(lock);
};

namespace {

using SharedState = ExternalProcessTranslatorSharedState;

SharedState::PendingRequest* FindPendingByTokenLocked(
    SharedState* state,
    TranslationRequestToken token) EXCLUSIVE_LOCKS_REQUIRED(state->lock) {
  auto found = std::ranges::find_if(
      state->pending, [token](const SharedState::PendingRequest& pending) {
        return TokensEqual(pending.request.token, token);
      });
  return found == state->pending.end() ? nullptr : &*found;
}

SharedState::PendingRequest* FindPendingByWireIdLocked(
    SharedState* state,
    uint64_t wire_request_id) EXCLUSIVE_LOCKS_REQUIRED(state->lock) {
  auto found = std::ranges::find_if(
      state->pending,
      [wire_request_id](const SharedState::PendingRequest& pending) {
        return pending.wire_request_id == wire_request_id;
      });
  return found == state->pending.end() ? nullptr : &*found;
}

SharedState::IgnoredRequest* FindIgnoredByWireIdLocked(
    SharedState* state,
    uint64_t wire_request_id) EXCLUSIVE_LOCKS_REQUIRED(state->lock) {
  auto found = std::ranges::find_if(
      state->ignored_requests,
      [wire_request_id](const SharedState::IgnoredRequest& request) {
        return request.wire_request_id == wire_request_id;
      });
  return found == state->ignored_requests.end() ? nullptr : &*found;
}

void EraseOutboundForWireIdLocked(SharedState* state,
                                  uint64_t wire_request_id)
    EXCLUSIVE_LOCKS_REQUIRED(state->lock) {
  std::erase_if(state->outbound,
                [wire_request_id](const SharedState::OutboundFrame& frame) {
                  return frame.wire_request_id == wire_request_id;
                });
}

void ErasePendingLocked(SharedState* state,
                        uint64_t wire_request_id,
                        bool erase_outbound)
    EXCLUSIVE_LOCKS_REQUIRED(state->lock) {
  auto found = std::ranges::find_if(
      state->pending,
      [wire_request_id](const SharedState::PendingRequest& pending) {
        return pending.wire_request_id == wire_request_id;
      });
  if (found == state->pending.end()) {
    return;
  }
  CHECK_LE(found->retained_bytes, state->retained_bytes);
  state->retained_bytes -= found->retained_bytes;
  state->pending.erase(found);
  if (erase_outbound) {
    EraseOutboundForWireIdLocked(state, wire_request_id);
  }
}

void EraseIgnoredLocked(SharedState* state,
                        uint64_t wire_request_id,
                        bool erase_outbound)
    EXCLUSIVE_LOCKS_REQUIRED(state->lock) {
  auto found = std::ranges::find_if(
      state->ignored_requests,
      [wire_request_id](const SharedState::IgnoredRequest& request) {
        return request.wire_request_id == wire_request_id;
      });
  if (found == state->ignored_requests.end()) {
    return;
  }
  CHECK_LE(found->retained_bytes, state->retained_bytes);
  CHECK_LE(found->retained_bytes, state->ignored_retained_bytes);
  state->retained_bytes -= found->retained_bytes;
  state->ignored_retained_bytes -= found->retained_bytes;
  state->ignored_requests.erase(found);
  if (erase_outbound) {
    EraseOutboundForWireIdLocked(state, wire_request_id);
  }
}

bool ConvertPendingToIgnoredLocked(SharedState* state,
                                   uint64_t wire_request_id,
                                   base::TimeTicks expires_at,
                                   bool queue_cancel)
    EXCLUSIVE_LOCKS_REQUIRED(state->lock) {
  SharedState::PendingRequest* pending =
      FindPendingByWireIdLocked(state, wire_request_id);
  if (!pending || !pending->sent ||
      state->ignored_requests.size() >=
          state->options.max_pending_requests) {
    return false;
  }

  std::optional<std::vector<uint8_t>> cancel_frame;
  if (queue_cancel) {
    cancel_frame = EncodeExternalTranslatorMessage(
        ExternalTranslatorCancel{wire_request_id, pending->request.token},
        state->negotiated_max_wire_bytes);
    if (!cancel_frame.has_value() ||
        cancel_frame->size() > kCancelFrameReserveBytes) {
      return false;
    }
  }

  base::CheckedNumeric<size_t> retained(
      sizeof(SharedState::IgnoredRequest));
  if (cancel_frame.has_value()) {
    retained += sizeof(SharedState::OutboundFrame);
    retained += cancel_frame->capacity();
  }
  if (!retained.IsValid()) {
    return false;
  }
  const size_t retained_bytes = retained.ValueOrDie();
  base::CheckedNumeric<size_t> total_after_conversion(
      state->retained_bytes - pending->retained_bytes);
  total_after_conversion += retained_bytes;
  base::CheckedNumeric<size_t> ignored_after_conversion(
      state->ignored_retained_bytes);
  ignored_after_conversion += retained_bytes;
  if (!total_after_conversion.IsValid() ||
      !ignored_after_conversion.IsValid()) {
    return false;
  }
  const TranslationRequestToken token = pending->request.token;
  ErasePendingLocked(state, wire_request_id, /*erase_outbound=*/true);
  state->retained_bytes = total_after_conversion.ValueOrDie();
  state->ignored_retained_bytes =
      ignored_after_conversion.ValueOrDie();
  state->ignored_requests.push_back(
      {wire_request_id, token, expires_at, retained_bytes});
  if (cancel_frame.has_value()) {
    state->outbound.push_back(
        {wire_request_id, ExternalTranslatorMessageType::kCancel,
         std::move(*cancel_frame)});
  }
  return true;
}

std::vector<std::pair<TranslationRequestToken, TranslationCallback>>
CloseStateLocked(SharedState* state) EXCLUSIVE_LOCKS_REQUIRED(state->lock) {
  state->lifecycle = SharedState::Lifecycle::kClosed;
  std::vector<std::pair<TranslationRequestToken, TranslationCallback>>
      callbacks;
  callbacks.reserve(state->pending.size());
  for (SharedState::PendingRequest& pending : state->pending) {
    if (!pending.cancelled && pending.callback) {
      callbacks.emplace_back(pending.request.token,
                             std::move(pending.callback));
    }
  }
  state->pending.clear();
  state->outbound.clear();
  state->ignored_requests.clear();
  state->retained_bytes = 0;
  state->ignored_retained_bytes = 0;
  state->worker_write_retained_bytes = 0;
  return callbacks;
}

class ExternalProcessTranslatorWorker {
 public:
  explicit ExternalProcessTranslatorWorker(std::shared_ptr<SharedState> state)
      : state_(std::move(state)) {}
  ExternalProcessTranslatorWorker(const ExternalProcessTranslatorWorker&) =
      delete;
  ExternalProcessTranslatorWorker& operator=(
      const ExternalProcessTranslatorWorker&) = delete;

  ~ExternalProcessTranslatorWorker() {
    deadline_timer_.Stop();
    read_watcher_.reset();
    write_watcher_.reset();
    stderr_watcher_.reset();
    stdin_descriptor_.reset();
    stdout_descriptor_.reset();
    stderr_descriptor_.reset();
    ShutdownProcess();
  }

  ExternalProcessTranslatorPrepareResult Prepare() {
    {
      base::AutoLock lock(state_->lock);
      if (state_->lifecycle != SharedState::Lifecycle::kPreparing) {
        return {ExternalProcessTranslatorPrepareStatus::kCancelled,
                "External translator preparation was cancelled."};
      }
    }

    if (!IsRegularFile(state_->options.program) ||
        HANDLE_EINTR(access(state_->options.program.value().c_str(), X_OK)) !=
            0) {
      return FailPreparation(
          ExternalProcessTranslatorPrepareStatus::kLaunchFailed,
          "External translator program is not an executable regular file.");
    }
    if (state_->options.config_path.has_value() &&
        (!IsRegularFile(*state_->options.config_path) ||
         HANDLE_EINTR(
             access(state_->options.config_path->value().c_str(), R_OK)) != 0)) {
      return FailPreparation(
          ExternalProcessTranslatorPrepareStatus::kLaunchFailed,
          "External translator config is not a readable regular file.");
    }
    if (PreparationCancelled()) {
      return FailPreparation(
          ExternalProcessTranslatorPrepareStatus::kCancelled,
          "External translator preparation was cancelled.");
    }

    std::optional<PipePair> child_stdin = CreateSocketPair();
    std::optional<PipePair> child_stdout = CreatePipe();
    std::optional<PipePair> child_stderr = CreatePipe();
    if (!child_stdin || !child_stdout || !child_stderr) {
      return FailPreparation(
          ExternalProcessTranslatorPrepareStatus::kLaunchFailed,
          FileErrorDiagnostic("Unable to create translator pipes"));
    }

    if (!GetDeferredChildReaper().TryReserve()) {
      return FailPreparation(
          ExternalProcessTranslatorPrepareStatus::kLaunchFailed,
          "External translator process reaping capacity is unavailable.");
    }
    reaper_reservation_ = true;

    std::vector<std::string> arguments = {
        state_->options.program.value(), kProviderProtocolArgument};
    if (state_->options.config_path.has_value()) {
      arguments.push_back("--config=" +
                          state_->options.config_path->value());
    }
    std::vector<char*> argument_pointers;
    argument_pointers.reserve(arguments.size() + 1);
    for (std::string& argument : arguments) {
      argument_pointers.push_back(argument.data());
    }
    argument_pointers.push_back(nullptr);
    char* const empty_environment[] = {nullptr};

    posix_spawn_file_actions_t file_actions;
    int launch_error = posix_spawn_file_actions_init(&file_actions);
    const bool file_actions_initialized = launch_error == 0;
    posix_spawnattr_t attributes;
    int attribute_error = posix_spawnattr_init(&attributes);
    const bool attributes_initialized = attribute_error == 0;
    if (launch_error == 0 && attribute_error != 0) {
      launch_error = attribute_error;
    }
    if (launch_error == 0) {
      launch_error = posix_spawnattr_setpgroup(&attributes, 0);
    }
    if (launch_error == 0) {
      launch_error =
          posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
    }
    if (launch_error == 0) {
      launch_error = posix_spawn_file_actions_adddup2(
          &file_actions, child_stdin->read_end.get(), STDIN_FILENO);
    }
    if (launch_error == 0) {
      launch_error = posix_spawn_file_actions_adddup2(
          &file_actions, child_stdout->write_end.get(), STDOUT_FILENO);
    }
    if (launch_error == 0) {
      launch_error = posix_spawn_file_actions_adddup2(
          &file_actions, child_stderr->write_end.get(), STDERR_FILENO);
    }
    if (launch_error == 0) {
      launch_error = posix_spawn(
          &process_id_, state_->options.program.value().c_str(), &file_actions,
          &attributes, argument_pointers.data(), empty_environment);
    }
    if (file_actions_initialized) {
      posix_spawn_file_actions_destroy(&file_actions);
    }
    if (attributes_initialized) {
      posix_spawnattr_destroy(&attributes);
    }
    child_stdin->read_end.reset();
    child_stdout->write_end.reset();
    child_stderr->write_end.reset();
    if (launch_error != 0 || process_id_ <= 0) {
      process_id_ = -1;
      process_group_id_ = -1;
      ReleaseReaperReservation();
      return FailPreparation(
          ExternalProcessTranslatorPrepareStatus::kLaunchFailed,
          "Unable to launch the configured external translator process.");
    }
    process_group_id_ = process_id_;
    if (PreparationCancelled()) {
      return FailPreparation(
          ExternalProcessTranslatorPrepareStatus::kCancelled,
          "External translator preparation was cancelled.");
    }

    stdin_descriptor_ = std::move(child_stdin->write_end);
    stdout_descriptor_ = std::move(child_stdout->read_end);
    stderr_descriptor_ = std::move(child_stderr->read_end);
    if (!SetNonBlocking(stdin_descriptor_.get()) ||
        !SetNonBlocking(stdout_descriptor_.get()) ||
        !SetNonBlocking(stderr_descriptor_.get())) {
      return FailPreparation(
          ExternalProcessTranslatorPrepareStatus::kLaunchFailed,
          FileErrorDiagnostic("Unable to configure translator pipes"));
    }

    const std::optional<std::vector<uint8_t>> hello =
        EncodeExternalTranslatorMessage(
            ExternalTranslatorHello{static_cast<uint32_t>(
                state_->options.max_wire_message_bytes)},
            state_->options.max_wire_message_bytes);
    const base::TimeTicks deadline =
        base::TimeTicks::Now() + state_->options.startup_timeout;
    if (!hello.has_value() ||
        !WriteAllUntil(stdin_descriptor_.get(), *hello, deadline)) {
      return FailPreparation(
          ExternalProcessTranslatorPrepareStatus::kHandshakeFailed,
          "External translator did not accept the protocol hello.");
    }

    std::vector<uint8_t> handshake_buffer;
    for (;;) {
      if (PreparationCancelled()) {
        return FailPreparation(
            ExternalProcessTranslatorPrepareStatus::kCancelled,
            "External translator preparation was cancelled.");
      }
      if (base::TimeTicks::Now() >= deadline) {
        return FailPreparation(
            ExternalProcessTranslatorPrepareStatus::kHandshakeFailed,
            AppendProviderDiagnostic("External translator handshake timed out.",
                                     provider_stderr_));
      }
      ExternalTranslatorDecodeResult decoded = DecodeExternalTranslatorMessage(
          &handshake_buffer, state_->options.max_wire_message_bytes);
      if (decoded.status == ExternalTranslatorDecodeStatus::kMalformed) {
        return FailPreparation(
            ExternalProcessTranslatorPrepareStatus::kHandshakeFailed,
            std::move(decoded.diagnostic));
      }
      if (decoded.status == ExternalTranslatorDecodeStatus::kDecoded) {
        const auto* ready =
            std::get_if<ExternalTranslatorReady>(&*decoded.message);
        if (!ready) {
          return FailPreparation(
              ExternalProcessTranslatorPrepareStatus::kHandshakeFailed,
              "External translator sent a non-ready handshake response.");
        }
        const size_t negotiated_max_wire_bytes = std::min<size_t>(
            ready->max_message_bytes, state_->options.max_wire_message_bytes);
        if (negotiated_max_wire_bytes < kMinimumNegotiatedWireBytes) {
          return FailPreparation(
              ExternalProcessTranslatorPrepareStatus::kHandshakeFailed,
              "External translator advertised an unusably small wire bound.");
        }
        if (!handshake_buffer.empty()) {
          return FailPreparation(
              ExternalProcessTranslatorPrepareStatus::kHandshakeFailed,
              "External translator sent unsolicited data during handshake.");
        }
        base::AutoLock lock(state_->lock);
        if (state_->lifecycle != SharedState::Lifecycle::kPreparing) {
          return {ExternalProcessTranslatorPrepareStatus::kCancelled,
                  "External translator preparation was cancelled."};
        }
        state_->negotiated_max_wire_bytes = negotiated_max_wire_bytes;
        state_->lifecycle = SharedState::Lifecycle::kReady;
        break;
      }

      pollfd descriptors[2] = {
          {stdout_descriptor_.get(), POLLIN, 0},
          {stderr_descriptor_.get(), POLLIN, 0},
      };
      const int poll_timeout = std::min(
          PollTimeoutMilliseconds(deadline),
          static_cast<int>(kPreparationPollSlice.InMilliseconds()));
      const int polled =
          HANDLE_EINTR(poll(descriptors, 2, poll_timeout));
      if (PreparationCancelled()) {
        return FailPreparation(
            ExternalProcessTranslatorPrepareStatus::kCancelled,
            "External translator preparation was cancelled.");
      }
      if (polled < 0) {
        return FailPreparation(
            ExternalProcessTranslatorPrepareStatus::kHandshakeFailed,
            FileErrorDiagnostic("External translator handshake poll failed"));
      }
      if (polled == 0) {
        if (base::TimeTicks::Now() < deadline) {
          continue;
        }
        return FailPreparation(
            ExternalProcessTranslatorPrepareStatus::kHandshakeFailed,
            AppendProviderDiagnostic("External translator handshake timed out.",
                                     provider_stderr_));
      }
      if (descriptors[1].revents & POLLIN) {
        DrainDiagnosticDescriptor(stderr_descriptor_.get(),
                                  state_->options.max_stderr_bytes,
                                  &provider_stderr_);
      }
      if (descriptors[0].revents & (POLLERR | POLLHUP | POLLNVAL)) {
        return FailPreparation(
            ExternalProcessTranslatorPrepareStatus::kHandshakeFailed,
            AppendProviderDiagnostic(
                "External translator closed during handshake.",
                provider_stderr_));
      }
      if (descriptors[0].revents & POLLIN) {
        std::array<uint8_t, kPipeReadBytes> bytes{};
        const ssize_t count = HANDLE_EINTR(
            read(stdout_descriptor_.get(), bytes.data(), bytes.size()));
        if (count <= 0) {
          return FailPreparation(
              ExternalProcessTranslatorPrepareStatus::kHandshakeFailed,
              AppendProviderDiagnostic(
                  "External translator produced no ready response.",
                  provider_stderr_));
        }
        handshake_buffer.insert(handshake_buffer.end(), bytes.begin(),
                                bytes.begin() + count);
        if (handshake_buffer.size() >
            state_->options.max_wire_message_bytes +
                kExternalTranslatorFrameHeaderBytes) {
          return FailPreparation(
              ExternalProcessTranslatorPrepareStatus::kHandshakeFailed,
              "External translator handshake exceeded its wire bound.");
        }
      }
    }

    ArmStdoutWatcher();
    stderr_watcher_ = base::FileDescriptorWatcher::WatchReadable(
        stderr_descriptor_.get(),
        base::BindRepeating(
            &ExternalProcessTranslatorWorker::OnStderrReadable,
            base::Unretained(this)));
    UpdateDeadlineTimer();
    return {ExternalProcessTranslatorPrepareStatus::kPrepared, {}};
  }

  void NotifyWork() {
    if (!ProviderReady()) {
      return;
    }
    DrainWrites();
    UpdateDeadlineTimer();
  }

  void Fail(TranslatorFailure failure) { FailProvider(std::move(failure)); }

 private:
  bool PreparationCancelled() const {
    base::AutoLock lock(state_->lock);
    return state_->lifecycle != SharedState::Lifecycle::kPreparing;
  }

  struct CompletedRequest {
    TranslationRequest request;
    TranslationCallback callback;
    bool cancelled = false;
    bool timed_out = false;
  };

  ExternalProcessTranslatorPrepareResult FailPreparation(
      ExternalProcessTranslatorPrepareStatus status,
      std::string diagnostic) {
    {
      base::AutoLock lock(state_->lock);
      CloseStateLocked(state_.get());
    }
    stdin_descriptor_.reset();
    stdout_descriptor_.reset();
    stderr_descriptor_.reset();
    ShutdownProcess();
    return {status, std::move(diagnostic)};
  }

  bool ProviderReady() const {
    base::AutoLock lock(state_->lock);
    return state_->lifecycle == SharedState::Lifecycle::kReady;
  }

  std::optional<SharedState::OutboundFrame> TakeNextOutbound() {
    base::AutoLock lock(state_->lock);
    while (!state_->outbound.empty()) {
      SharedState::OutboundFrame frame =
          std::move(state_->outbound.front());
      state_->outbound.pop_front();
      SharedState::PendingRequest* pending =
          FindPendingByWireIdLocked(state_.get(), frame.wire_request_id);
      if (frame.type == ExternalTranslatorMessageType::kCancel) {
        if (FindIgnoredByWireIdLocked(state_.get(), frame.wire_request_id)) {
          return frame;
        }
        continue;
      }
      if (!pending || pending->cancelled) {
        continue;
      }
      if (frame.type == ExternalTranslatorMessageType::kTranslate) {
        pending->sent = true;
        CHECK_EQ(state_->worker_write_retained_bytes, 0u);
        CHECK_LE(frame.bytes.capacity(), pending->retained_bytes);
        pending->retained_bytes -= frame.bytes.capacity();
        state_->worker_write_retained_bytes = frame.bytes.capacity();
      }
      return frame;
    }
    return std::nullopt;
  }

  void DrainWrites() {
    for (;;) {
      if (write_bytes_.empty()) {
        std::optional<SharedState::OutboundFrame> frame = TakeNextOutbound();
        if (!frame.has_value()) {
          write_watcher_.reset();
          return;
        }
        write_wire_request_id_ = frame->wire_request_id;
        write_bytes_ = std::move(frame->bytes);
        write_offset_ = 0;
      }

      const ssize_t written = HANDLE_EINTR(send(
          stdin_descriptor_.get(), write_bytes_.data() + write_offset_,
          write_bytes_.size() - write_offset_, MSG_NOSIGNAL));
      if (written > 0) {
        write_offset_ += static_cast<size_t>(written);
        if (write_offset_ == write_bytes_.size()) {
          MarkWriteFrameComplete(write_wire_request_id_);
          write_bytes_ = {};
          write_offset_ = 0;
          write_wire_request_id_ = 0;
        }
        continue;
      }
      if (written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        if (!write_watcher_) {
          write_watcher_ = base::FileDescriptorWatcher::WatchWritable(
              stdin_descriptor_.get(),
              base::BindRepeating(
                  &ExternalProcessTranslatorWorker::OnStdinWritable,
                  base::Unretained(this)));
        }
        return;
      }
      FailProvider(UnavailableFailure(AppendProviderDiagnostic(
          "External translator input pipe failed.", provider_stderr_)));
      return;
    }
  }

  void OnStdinWritable() { DrainWrites(); }

  void MarkWriteFrameComplete(uint64_t wire_request_id) {
    base::AutoLock lock(state_->lock);
    CHECK_NE(wire_request_id, 0u);
    CHECK_LE(state_->worker_write_retained_bytes, state_->retained_bytes);
    state_->retained_bytes -= state_->worker_write_retained_bytes;
    state_->worker_write_retained_bytes = 0;
  }

  void ArmStdoutWatcher() {
    if (read_watcher_ || !stdout_descriptor_.is_valid()) {
      return;
    }
    read_watcher_ = base::FileDescriptorWatcher::WatchReadable(
        stdout_descriptor_.get(),
        base::BindRepeating(
            &ExternalProcessTranslatorWorker::OnStdoutReadable,
            base::Unretained(this)));
  }

  void OnStdoutReadable() {
    read_watcher_.reset();
    stdout_drain_posted_ = false;
    size_t frames_remaining = kMaximumResponseFramesPerDrain;
    bool hit_frame_limit = false;
    if (!ProcessReadBuffer(&frames_remaining, &hit_frame_limit)) {
      return;
    }
    if (hit_frame_limit) {
      ScheduleStdoutDrain();
      return;
    }

    std::array<uint8_t, kPipeReadBytes> bytes{};
    const ssize_t count = HANDLE_EINTR(
        read(stdout_descriptor_.get(), bytes.data(), bytes.size()));
    if (count > 0) {
      read_buffer_.insert(read_buffer_.end(), bytes.begin(),
                          bytes.begin() + count);
      if (read_buffer_.size() >
          state_->options.max_wire_message_bytes + kPipeReadBytes) {
        FailProvider(InternalFailure(
            "External translator response buffer exceeded its bound."));
        return;
      }
      if (!ProcessReadBuffer(&frames_remaining, &hit_frame_limit)) {
        return;
      }
      if (hit_frame_limit) {
        ScheduleStdoutDrain();
      } else {
        ArmStdoutWatcher();
      }
      return;
    }
    if (count == 0) {
      FailProvider(UnavailableFailure(AppendProviderDiagnostic(
          "External translator process closed its output.", provider_stderr_)));
      return;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      ArmStdoutWatcher();
      return;
    }
    FailProvider(UnavailableFailure(AppendProviderDiagnostic(
        FileErrorDiagnostic("Unable to read external translator output"),
        provider_stderr_)));
  }

  void ScheduleStdoutDrain() {
    if (stdout_drain_posted_) {
      return;
    }
    stdout_drain_posted_ = true;
    base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
        FROM_HERE,
        base::BindOnce(&ExternalProcessTranslatorWorker::OnStdoutReadable,
                       weak_ptr_factory_.GetWeakPtr()),
        base::Milliseconds(1));
  }

  void OnStderrReadable() {
    DrainDiagnosticDescriptor(stderr_descriptor_.get(),
                              state_->options.max_stderr_bytes,
                              &provider_stderr_);
  }

  bool ProcessReadBuffer(size_t* frames_remaining, bool* hit_frame_limit) {
    CHECK(frames_remaining);
    CHECK(hit_frame_limit);
    *hit_frame_limit = false;
    for (;;) {
      if (*frames_remaining == 0) {
        *hit_frame_limit = true;
        return true;
      }
      size_t negotiated_limit = 0;
      {
        base::AutoLock lock(state_->lock);
        negotiated_limit = state_->negotiated_max_wire_bytes;
      }
      ExternalTranslatorDecodeResult decoded =
          DecodeExternalTranslatorMessage(&read_buffer_, negotiated_limit);
      if (decoded.status == ExternalTranslatorDecodeStatus::kIncomplete) {
        return true;
      }
      if (decoded.status == ExternalTranslatorDecodeStatus::kMalformed) {
        FailProvider(InternalFailure(std::move(decoded.diagnostic)));
        return false;
      }
      --*frames_remaining;
      if (!HandleResponse(std::move(*decoded.message))) {
        return false;
      }
    }
  }

  bool HandleResponse(ExternalTranslatorWireMessage message) {
    uint64_t wire_request_id = 0;
    TranslationRequestToken token;
    TranslationResult result;
    if (auto* success = std::get_if<ExternalTranslatorSuccess>(&message)) {
      wire_request_id = success->wire_request_id;
      token = success->token;
      result = TranslationSuccess{std::move(success->translated_text)};
    } else if (auto* failure =
                   std::get_if<ExternalTranslatorFailure>(&message)) {
      wire_request_id = failure->wire_request_id;
      token = failure->token;
      result = TranslatorFailure{failure->code, failure->retryable,
                                 std::move(failure->diagnostic)};
    } else {
      FailProvider(InternalFailure(
          "External translator sent a non-result message after startup."));
      return false;
    }

    CompletedRequest completed;
    bool ignored = false;
    bool retired = false;
    {
      base::AutoLock lock(state_->lock);
      SharedState::PendingRequest* pending =
          FindPendingByWireIdLocked(state_.get(), wire_request_id);
      if (!pending) {
        SharedState::IgnoredRequest* ignored_request =
            FindIgnoredByWireIdLocked(state_.get(), wire_request_id);
        if (ignored_request && TokensEqual(ignored_request->token, token)) {
          EraseIgnoredLocked(state_.get(), wire_request_id,
                             /*erase_outbound=*/true);
          ignored = true;
        } else if (!ignored_request && wire_request_id != 0 &&
                   wire_request_id < state_->next_wire_request_id) {
          // Wire identifiers are monotonic and never reused. Any non-active
          // identifier below the allocation frontier is a retired request;
          // cancellation and timeout are advisory, so arbitrarily late or
          // duplicate responses are stale rather than provider-fatal.
          retired = true;
        }
      } else if (TokensEqual(pending->request.token, token)) {
        completed.request = pending->request;
        completed.callback = std::move(pending->callback);
        completed.cancelled = pending->cancelled;
        completed.timed_out =
            base::TimeTicks::Now() >= pending->request.absolute_deadline;
        ErasePendingLocked(state_.get(), wire_request_id,
                           /*erase_outbound=*/true);
      }
    }
    if (ignored || retired) {
      UpdateDeadlineTimer();
      return true;
    }
    if (!completed.callback && !completed.cancelled) {
      FailProvider(InternalFailure(
          "External translator response has an unknown token or wire id."));
      return false;
    }
    if (completed.cancelled) {
      UpdateDeadlineTimer();
      return true;
    }
    if (completed.timed_out) {
      std::move(completed.callback)
          .Run(completed.request.token,
               TranslatorFailure{TranslatorFailureCode::kTimeout, false,
                                 "External translator response missed its "
                                 "absolute request deadline."});
      UpdateDeadlineTimer();
      return true;
    }

    TypeValidationResult validation =
        ValidateTranslationResultForRequest(completed.request, result);
    if (!validation.ok()) {
      std::move(completed.callback)
          .Run(completed.request.token,
               InternalFailure(std::move(validation.diagnostic)));
      FailProvider(InternalFailure(
          "External translator returned an invalid bounded result."));
      return false;
    }
    std::move(completed.callback)
        .Run(completed.request.token, std::move(result));
    UpdateDeadlineTimer();
    return true;
  }

  void UpdateDeadlineTimer() {
    if (!ProviderReady()) {
      deadline_timer_.Stop();
      return;
    }
    std::optional<base::TimeTicks> earliest;
    {
      base::AutoLock lock(state_->lock);
      for (const SharedState::PendingRequest& pending : state_->pending) {
        if (!earliest.has_value() ||
            pending.request.absolute_deadline < *earliest) {
          earliest = pending.request.absolute_deadline;
        }
      }
      for (const SharedState::IgnoredRequest& ignored :
           state_->ignored_requests) {
        if (!earliest.has_value() || ignored.expires_at < *earliest) {
          earliest = ignored.expires_at;
        }
      }
    }
    if (!earliest.has_value()) {
      deadline_timer_.Stop();
      return;
    }
    deadline_timer_.Start(
        FROM_HERE,
        std::max(base::TimeDelta(), *earliest - base::TimeTicks::Now()),
        base::BindOnce(&ExternalProcessTranslatorWorker::OnDeadline,
                       base::Unretained(this)));
  }

  void OnDeadline() {
    const base::TimeTicks now = base::TimeTicks::Now();
    std::vector<std::pair<TranslationRequestToken, TranslationCallback>>
        callbacks;
    bool tombstone_overflow = false;
    {
      base::AutoLock lock(state_->lock);
      for (size_t index = 0; index < state_->ignored_requests.size();) {
        if (state_->ignored_requests[index].expires_at > now) {
          ++index;
          continue;
        }
        const uint64_t wire_request_id =
            state_->ignored_requests[index].wire_request_id;
        EraseIgnoredLocked(state_.get(), wire_request_id,
                           /*erase_outbound=*/true);
      }

      for (size_t index = 0; index < state_->pending.size();) {
        SharedState::PendingRequest& pending = state_->pending[index];
        if (pending.request.absolute_deadline > now) {
          ++index;
          continue;
        }
        const uint64_t wire_request_id = pending.wire_request_id;
        const bool sent = pending.sent;
        if (!pending.cancelled && pending.callback) {
          callbacks.emplace_back(pending.request.token,
                                 std::move(pending.callback));
        }
        if (sent) {
          if (!ConvertPendingToIgnoredLocked(
                  state_.get(), wire_request_id,
                  now + state_->options.stale_response_timeout,
                  /*queue_cancel=*/true)) {
            ErasePendingLocked(state_.get(), wire_request_id,
                               /*erase_outbound=*/true);
            tombstone_overflow = true;
            break;
          }
        } else {
          ErasePendingLocked(state_.get(), wire_request_id,
                             /*erase_outbound=*/true);
        }
      }
    }
    for (auto& [token, callback] : callbacks) {
      std::move(callback).Run(
          token, TranslatorFailure{TranslatorFailureCode::kTimeout, false,
                                   "External translator request timed out."});
    }
    if (tombstone_overflow) {
      FailProvider(InternalFailure(
          "External translator stale-response state reached its bound."));
      return;
    }
    DrainWrites();
    UpdateDeadlineTimer();
  }

  void FailProvider(TranslatorFailure failure) {
    if (!ProviderReady()) {
      return;
    }
    if (!base::IsStringUTF8(failure.diagnostic)) {
      failure.diagnostic = "External translator failed with invalid diagnostics.";
    }
    if (failure.diagnostic.size() > kMaximumTranslatorDiagnosticBytes) {
      failure.diagnostic.resize(kMaximumTranslatorDiagnosticBytes);
    }
    std::vector<std::pair<TranslationRequestToken, TranslationCallback>>
        callbacks;
    {
      base::AutoLock lock(state_->lock);
      callbacks = CloseStateLocked(state_.get());
    }
    deadline_timer_.Stop();
    read_watcher_.reset();
    write_watcher_.reset();
    stderr_watcher_.reset();
    stdin_descriptor_.reset();
    stdout_descriptor_.reset();
    stderr_descriptor_.reset();
    ShutdownProcess();
    for (auto& [token, callback] : callbacks) {
      if (callback) {
        std::move(callback).Run(token, failure);
      }
    }
  }

  void ReleaseReaperReservation() {
    if (!reaper_reservation_) {
      return;
    }
    GetDeferredChildReaper().ReleaseReservation();
    reaper_reservation_ = false;
  }

  void ReapDirectProcessWithoutBlocking() {
    if (process_id_ <= 0) {
      return;
    }
    int status = 0;
    const pid_t waited = HANDLE_EINTR(waitpid(process_id_, &status, WNOHANG));
    if (waited == process_id_ || (waited < 0 && errno == ECHILD)) {
      process_id_ = -1;
      ReleaseReaperReservation();
    }
  }

  bool ProcessGroupExists() const {
    if (process_group_id_ <= 0) {
      return false;
    }
    if (HANDLE_EINTR(kill(-process_group_id_, 0)) == 0) {
      return true;
    }
    return errno == EPERM;
  }

  void ShutdownProcess() {
    if (process_id_ <= 0 && process_group_id_ <= 0) {
      return;
    }

    if (process_group_id_ > 0) {
      HANDLE_EINTR(kill(-process_group_id_, SIGTERM));
    } else if (process_id_ > 0) {
      HANDLE_EINTR(kill(process_id_, SIGTERM));
    }
    const base::TimeTicks deadline =
        base::TimeTicks::Now() + state_->options.shutdown_timeout;
    while (base::TimeTicks::Now() < deadline) {
      ReapDirectProcessWithoutBlocking();
      if (process_id_ <= 0 && !ProcessGroupExists()) {
        process_group_id_ = -1;
        return;
      }
      poll(/*fds=*/nullptr, /*nfds=*/0, /*timeout=*/1);
    }

    if (process_group_id_ > 0) {
      HANDLE_EINTR(kill(-process_group_id_, SIGKILL));
    } else if (process_id_ > 0) {
      HANDLE_EINTR(kill(process_id_, SIGKILL));
    }
    if (process_id_ > 0) {
      const pid_t process_to_reap = process_id_;
      const base::TimeTicks reap_deadline =
          base::TimeTicks::Now() + state_->options.shutdown_timeout;
      while (base::TimeTicks::Now() < reap_deadline) {
        int status = 0;
        const pid_t waited =
            HANDLE_EINTR(waitpid(process_to_reap, &status, WNOHANG));
        if (waited == process_to_reap || (waited < 0 && errno == ECHILD)) {
          process_id_ = -1;
          ReleaseReaperReservation();
          break;
        }
        poll(/*fds=*/nullptr, /*nfds=*/0, /*timeout=*/1);
      }
      if (process_id_ > 0) {
        CHECK(reaper_reservation_);
        GetDeferredChildReaper().AddReserved(process_to_reap);
        reaper_reservation_ = false;
        process_id_ = -1;
      }
    }
    process_group_id_ = -1;
  }

  const std::shared_ptr<SharedState> state_;
  pid_t process_id_ = -1;
  pid_t process_group_id_ = -1;
  bool reaper_reservation_ = false;
  base::ScopedFD stdin_descriptor_;
  base::ScopedFD stdout_descriptor_;
  base::ScopedFD stderr_descriptor_;
  std::unique_ptr<base::FileDescriptorWatcher::Controller> read_watcher_;
  std::unique_ptr<base::FileDescriptorWatcher::Controller> write_watcher_;
  std::unique_ptr<base::FileDescriptorWatcher::Controller> stderr_watcher_;
  base::OneShotTimer deadline_timer_;
  std::vector<uint8_t> read_buffer_;
  std::vector<uint8_t> write_bytes_;
  size_t write_offset_ = 0;
  uint64_t write_wire_request_id_ = 0;
  std::string provider_stderr_;
  bool stdout_drain_posted_ = false;
  base::WeakPtrFactory<ExternalProcessTranslatorWorker> weak_ptr_factory_{this};
};

}  // namespace

class ExternalProcessTranslatorWorkerProxy {
 public:
  ExternalProcessTranslatorWorkerProxy(
      scoped_refptr<base::SequencedTaskRunner> io_task_runner,
      std::shared_ptr<SharedState> state)
      : worker_(std::move(io_task_runner), std::move(state)) {}
  ExternalProcessTranslatorWorkerProxy(
      const ExternalProcessTranslatorWorkerProxy&) = delete;
  ExternalProcessTranslatorWorkerProxy& operator=(
      const ExternalProcessTranslatorWorkerProxy&) = delete;
  ~ExternalProcessTranslatorWorkerProxy() = default;

  void Prepare(ExternalProcessTranslator::PrepareCallback callback) {
    worker_.AsyncCall(&ExternalProcessTranslatorWorker::Prepare)
        .Then(std::move(callback));
  }

  void NotifyWork() {
    worker_.AsyncCall(&ExternalProcessTranslatorWorker::NotifyWork);
  }

  void Fail(TranslatorFailure failure) {
    worker_.AsyncCall(&ExternalProcessTranslatorWorker::Fail)
        .WithArgs(std::move(failure));
  }

  void Reset() { worker_.Reset(); }

 private:
  base::SequenceBound<ExternalProcessTranslatorWorker> worker_;
};

TypeValidationResult ValidateExternalProcessTranslatorOptions(
    const ExternalProcessTranslatorOptions& options) {
  if (options.program.empty() || !options.program.IsAbsolute()) {
    return InvalidConfiguration(
        "External translator program must be an absolute path.");
  }
  if (options.config_path.has_value() &&
      (options.config_path->empty() || !options.config_path->IsAbsolute())) {
    return InvalidConfiguration(
        "External translator config must be an absolute path when supplied.");
  }
  if (options.max_pending_requests == 0 ||
      options.max_pending_requests > 4096 || options.max_pending_bytes == 0 ||
      options.max_wire_message_bytes == 0 ||
      options.max_wire_message_bytes > kMaximumExternalTranslatorWireBytes ||
      options.max_stderr_bytes == 0 ||
      options.max_stderr_bytes > kMaximumTranslationTextBytes) {
    return InvalidConfiguration(
        "External translator count, byte, wire, and diagnostic bounds must be "
        "finite and positive.");
  }
  if (options.max_wire_message_bytes <
          kExternalTranslatorFrameHeaderBytes + 64 ||
      options.max_pending_bytes < options.max_wire_message_bytes) {
    return InvalidConfiguration(
        "External translator retained-byte capacity must cover one bounded "
        "wire message.");
  }
  if (!options.startup_timeout.is_positive() ||
      !options.shutdown_timeout.is_positive() ||
      !options.stale_response_timeout.is_positive() ||
      options.startup_timeout > base::Minutes(1) ||
      options.shutdown_timeout > base::Minutes(1) ||
      options.stale_response_timeout > base::Minutes(1)) {
    return InvalidConfiguration(
        "External translator startup, shutdown, and stale-response deadlines "
        "must be finite.");
  }
  return {};
}

ExternalProcessTranslator::ExternalProcessTranslator(
    ExternalProcessTranslatorOptions options,
    scoped_refptr<base::SequencedTaskRunner> io_task_runner)
    : owner_task_runner_(base::SequencedTaskRunner::GetCurrentDefault()),
      configuration_validation_(
          ValidateExternalProcessTranslatorOptions(options)) {
  CHECK(owner_task_runner_);
  if (!configuration_validation_.ok()) {
    return;
  }
  if (!io_task_runner || io_task_runner->RunsTasksInCurrentSequence()) {
    configuration_validation_ = InvalidConfiguration(
        "External translator requires an independent I/O sequence.");
    return;
  }
  state_ = std::make_shared<SharedState>(std::move(options));
  worker_ = std::make_unique<ExternalProcessTranslatorWorkerProxy>(
      std::move(io_task_runner), state_);
}

ExternalProcessTranslator::~ExternalProcessTranslator() {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (prepare_completion_) {
    prepare_completion_->Complete(
        {ExternalProcessTranslatorPrepareStatus::kCancelled,
         "External translator preparation was cancelled by destruction."});
  }
  if (state_) {
    base::AutoLock lock(state_->lock);
    CloseStateLocked(state_.get());
  }
  if (worker_) {
    worker_->Reset();
  }
}

TypeValidationResult
ExternalProcessTranslator::configuration_validation() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  return configuration_validation_;
}

void ExternalProcessTranslator::Prepare(PrepareCallback callback) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!callback) {
    return;
  }
  if (!configuration_validation_.ok() || !state_ || !worker_) {
    owner_task_runner_->PostTask(
        FROM_HERE,
        base::BindOnce(
            std::move(callback),
            ExternalProcessTranslatorPrepareResult{
                ExternalProcessTranslatorPrepareStatus::kInvalidOptions,
                configuration_validation_.diagnostic}));
    return;
  }
  if (prepare_called_) {
    owner_task_runner_->PostTask(
        FROM_HERE,
        base::BindOnce(
            std::move(callback),
            ExternalProcessTranslatorPrepareResult{
                ExternalProcessTranslatorPrepareStatus::kInvalidOptions,
                "External translator may be prepared only once."}));
    return;
  }
  prepare_called_ = true;
  {
    base::AutoLock lock(state_->lock);
    state_->lifecycle = SharedState::Lifecycle::kPreparing;
  }
  prepare_completion_ =
      std::make_shared<ExternalProcessTranslatorPrepareCompletion>(
          owner_task_runner_, std::move(callback));
  worker_->Prepare(base::BindOnce(
      [](std::shared_ptr<ExternalProcessTranslatorPrepareCompletion> completion,
         ExternalProcessTranslatorPrepareResult result) {
        completion->Complete(std::move(result));
      },
      prepare_completion_));
}

TranslationSubmitResult ExternalProcessTranslator::Translate(
    TranslationRequest request,
    TranslationCallback callback) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  TypeValidationResult validation = ValidateTranslationRequest(request);
  if (!configuration_validation_.ok() || !state_ || !worker_) {
    return Closed("External translator configuration is invalid.");
  }
  if (!validation.ok() || !callback) {
    return Rejected(InternalFailure(
        validation.ok() ? "External translation callback is missing."
                        : std::move(validation.diagnostic)));
  }
  const base::TimeDelta deadline_budget =
      request.absolute_deadline - base::TimeTicks::Now();
  if (deadline_budget <= base::TimeDelta()) {
    return Rejected({TranslatorFailureCode::kTimeout, false,
                     "External translation request deadline has expired."});
  }

  uint64_t wire_request_id = 0;
  std::optional<std::vector<uint8_t>> frame;
  {
    base::AutoLock lock(state_->lock);
    if (state_->lifecycle != SharedState::Lifecycle::kReady) {
      return Closed("External translator is not prepared or is closed.");
    }
    if (FindPendingByTokenLocked(state_.get(), request.token)) {
      return Rejected(InternalFailure(
          "External translation request token is already active."));
    }
    if (state_->pending.size() >= state_->options.max_pending_requests) {
      return Rejected({TranslatorFailureCode::kRateLimited, true,
                       "External translator pending-request bound is full."});
    }
    if (state_->next_wire_request_id == 0) {
      return Rejected(InternalFailure(
          "External translator wire request identifier overflowed."));
    }
    wire_request_id = state_->next_wire_request_id++;
    const int64_t budget_ns = deadline_budget.InNanoseconds();
    CHECK_GT(budget_ns, 0);
    frame = EncodeExternalTranslatorMessage(
        ExternalTranslatorTranslate{
            wire_request_id,
            request.token,
            request.is_final,
            static_cast<uint64_t>(budget_ns),
            static_cast<uint32_t>(request.max_output_utf8_bytes),
            request.key.source_language,
            request.key.target_language,
            request.source_text},
        state_->negotiated_max_wire_bytes);
    if (!frame.has_value()) {
      return Rejected(InternalFailure(
          "External translation request exceeds the negotiated wire bound."));
    }

    base::CheckedNumeric<size_t> retained(sizeof(SharedState::PendingRequest));
    retained += request.source_text.capacity();
    retained += request.key.source_language.capacity();
    retained += request.key.target_language.capacity();
    retained += frame->capacity();
    retained += sizeof(SharedState::OutboundFrame);
    retained += sizeof(SharedState::IgnoredRequest);
    retained += sizeof(SharedState::OutboundFrame);
    retained += kCancelFrameReserveBytes;
    if (!retained.IsValid() ||
        retained.ValueOrDie() >
            state_->options.max_pending_bytes -
                std::min(state_->retained_bytes,
                         state_->options.max_pending_bytes)) {
      return Rejected({TranslatorFailureCode::kRateLimited, true,
                       "External translator retained-byte bound is full."});
    }

    const size_t retained_bytes = retained.ValueOrDie();
    base::CheckedNumeric<size_t> total_retained(state_->retained_bytes);
    total_retained += retained_bytes;
    if (!total_retained.IsValid()) {
      return Rejected(InternalFailure(
          "External translator retained-byte accounting overflowed."));
    }
    state_->retained_bytes = total_retained.ValueOrDie();
    state_->pending.push_back(
        {wire_request_id, request, std::move(callback), retained_bytes});
    state_->outbound.push_back(
        {wire_request_id, ExternalTranslatorMessageType::kTranslate,
         std::move(*frame)});
  }
  worker_->NotifyWork();
  return {TranslationSubmitStatus::kAccepted, std::nullopt};
}

void ExternalProcessTranslator::Cancel(TranslationRequestToken token) {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!state_ || !worker_) {
    return;
  }

  bool notify = false;
  bool fail_provider = false;
  {
    base::AutoLock lock(state_->lock);
    if (state_->lifecycle != SharedState::Lifecycle::kReady) {
      return;
    }
    SharedState::PendingRequest* pending =
        FindPendingByTokenLocked(state_.get(), token);
    if (!pending || pending->cancelled) {
      return;
    }
    pending->cancelled = true;
    pending->callback.Reset();
    const uint64_t wire_request_id = pending->wire_request_id;
    if (!pending->sent) {
      ErasePendingLocked(state_.get(), wire_request_id,
                         /*erase_outbound=*/true);
      return;
    }

    const base::TimeTicks tombstone_expiry = std::min(
        pending->request.absolute_deadline,
        base::TimeTicks::Now() + state_->options.stale_response_timeout);
    if (!ConvertPendingToIgnoredLocked(
            state_.get(), wire_request_id, tombstone_expiry,
            /*queue_cancel=*/true)) {
      fail_provider = true;
    } else {
      notify = true;
    }
  }
  if (fail_provider) {
    worker_->Fail(InternalFailure(
        "External translator could not retain bounded cancellation state."));
  } else if (notify) {
    worker_->NotifyWork();
  }
}

size_t ExternalProcessTranslator::pending_request_count_for_testing() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!state_) {
    return 0;
  }
  base::AutoLock lock(state_->lock);
  return state_->pending.size();
}

size_t ExternalProcessTranslator::retained_bytes_for_testing() const {
  DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
  if (!state_) {
    return 0;
  }
  base::AutoLock lock(state_->lock);
  return state_->retained_bytes;
}

}  // namespace speech_harness
