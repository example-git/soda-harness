#include "tools/speech_harness/soda_library_client.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <csignal>
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "base/compiler_specific.h"
#include "base/posix/eintr_wrapper.h"
#include "tools/speech_harness/soda_gasr_protocol.h"

namespace speech_harness {
namespace {

constexpr int kGasrCommandIoTimeoutMs = 1000;
constexpr int kGasrInitializationIoTimeoutMs = 5000;
constexpr int kGasrShutdownIoTimeoutMs = 100;

base::ScopedNativeLibrary LoadSodaLibrary(
    const base::FilePath& library_path,
    SodaLibraryLoadMode load_mode) {
  if (load_mode == SodaLibraryLoadMode::kGasrLocal) {
    return base::ScopedNativeLibrary();
  }
  return base::ScopedNativeLibrary(
      dlopen(library_path.value().c_str(),
             RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE));
}

bool WaitForDescriptor(
    int descriptor,
    short events,
    int timeout_ms,
    std::chrono::steady_clock::time_point deadline) {
  for (;;) {
    int remaining_ms = -1;
    if (timeout_ms >= 0) {
      const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
          deadline - std::chrono::steady_clock::now());
      if (remaining.count() < 0) {
        return false;
      }
      remaining_ms = static_cast<int>(std::min<int64_t>(
          remaining.count() + 1, std::numeric_limits<int>::max()));
    }
    pollfd descriptor_poll = {
        .fd = descriptor,
        .events = events,
        .revents = 0,
    };
    const int result = poll(&descriptor_poll, 1, remaining_ms);
    if (result > 0) {
      return (descriptor_poll.revents & events) != 0;
    }
    if (result == 0 || errno != EINTR) {
      return false;
    }
  }
}

bool ProcessExited(pid_t process_id) {
  siginfo_t process_info{};
  return waitid(P_PID, process_id, &process_info,
                WEXITED | WNOHANG | WNOWAIT) == 0 &&
         process_info.si_pid == process_id;
}

int RemainingTimeoutMs(std::chrono::steady_clock::time_point deadline) {
  const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
      deadline - std::chrono::steady_clock::now());
  if (remaining.count() < 0) {
    return 0;
  }
  return static_cast<int>(std::min<int64_t>(
      remaining.count() + 1, std::numeric_limits<int>::max()));
}

bool ReadAll(int descriptor, void* data, size_t size, int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(std::max(timeout_ms, 0));
  auto* bytes = static_cast<uint8_t*>(data);
  size_t offset = 0;
  while (offset < size) {
    const ssize_t read_size = read(descriptor, bytes + offset, size - offset);
    if (read_size > 0) {
      offset += static_cast<size_t>(read_size);
      continue;
    }
    if (read_size == 0) {
      return false;
    }
    if (errno == EINTR) {
      continue;
    }
    if ((errno == EAGAIN || errno == EWOULDBLOCK) &&
        WaitForDescriptor(descriptor, POLLIN, timeout_ms, deadline)) {
      continue;
    }
    return false;
  }
  return true;
}

bool WriteAll(int descriptor,
              const void* data,
              size_t size,
              int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(std::max(timeout_ms, 0));
  const auto* bytes = static_cast<const uint8_t*>(data);
  size_t offset = 0;
  while (offset < size) {
    const ssize_t written =
        send(descriptor, bytes + offset, size - offset, MSG_NOSIGNAL);
    if (written > 0) {
      offset += static_cast<size_t>(written);
      continue;
    }
    if (written < 0 && errno == EINTR) {
      continue;
    }
    if (written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) &&
        WaitForDescriptor(descriptor, POLLOUT, timeout_ms, deadline)) {
      continue;
    }
    return false;
  }
  return true;
}

base::FilePath CurrentExecutableDirectory() {
  std::array<char, 4096> path{};
  const ssize_t size = readlink("/proc/self/exe", path.data(), path.size() - 1);
  if (size <= 0) {
    return base::FilePath();
  }
  path[static_cast<size_t>(size)] = '\0';
  return base::FilePath(path.data()).DirName();
}

bool ProbeGasrHelper(const base::FilePath& loader_path,
                     const base::FilePath& helper_path,
                     const base::FilePath& library_path) {
  const std::string library_directory = library_path.DirName().value();
  const pid_t child = fork();
  if (child < 0) {
    return false;
  }
  if (child == 0) {
    setpgid(0, 0);
    char* arguments[] = {
        const_cast<char*>(loader_path.value().c_str()),
        const_cast<char*>("--library-path"),
        const_cast<char*>(library_directory.c_str()),
        const_cast<char*>(helper_path.value().c_str()),
        const_cast<char*>(library_path.value().c_str()),
        const_cast<char*>("--probe"), nullptr};
    execv(loader_path.value().c_str(), arguments);
    _exit(127);
  }
  setpgid(child, child);
  for (int attempt = 0; attempt < 500; ++attempt) {
    int status = 0;
    const pid_t waited = HANDLE_EINTR(waitpid(child, &status, WNOHANG));
    if (waited == child) {
      kill(-child, SIGKILL);
      return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    if (waited < 0) {
      kill(-child, SIGKILL);
      return false;
    }
    usleep(10000);
  }
  kill(-child, SIGKILL);
  HANDLE_EINTR(waitpid(child, nullptr, 0));
  return false;
}

}

class SodaLibraryClient::GasrProcessClient {
 public:
  explicit GasrProcessClient(base::FilePath library_path)
      : library_path_(std::move(library_path)),
        loader_path_(library_path_.DirName().Append("ld-linux.so")),
        helper_path_(CurrentExecutableDirectory().Append("soda_gasr_helper")) {
    available_ = access(library_path_.value().c_str(), R_OK) == 0 &&
                 access(loader_path_.value().c_str(), X_OK) == 0 &&
                 access(helper_path_.value().c_str(), X_OK) == 0 &&
                 ProbeGasrHelper(loader_path_, helper_path_, library_path_);
  }

  ~GasrProcessClient() { Shutdown(); }

  bool available() const { return available_; }

  bool Initialize(SerializedSodaConfig config) {
    if (!available_ || process_id_ > 0 || !config.soda_config ||
        config.soda_config_size <= 0 ||
        static_cast<uint64_t>(config.soda_config_size) >
            kMaximumGasrConfigBytes ||
        !config.callback) {
      return false;
    }
    {
      std::lock_guard<std::mutex> lock(callback_state_->lock);
      callback_state_->callback = config.callback;
      callback_state_->callback_handle = config.callback_handle;
      callback_state_->stop.store(false, std::memory_order_release);
      callback_state_->shutting_down.store(false, std::memory_order_release);
    }
    if (!Launch()) {
      ClearCallback();
      return false;
    }
    const GasrWireHeader initialize = {
        static_cast<uint32_t>(GasrCommand::kInitialize),
        static_cast<uint32_t>(config.soda_config_size)};
    const auto write_deadline =
        std::chrono::steady_clock::now() +
        std::chrono::milliseconds(kGasrInitializationIoTimeoutMs);
    if (!WriteAll(input_descriptor_, &initialize, sizeof(initialize),
                  RemainingTimeoutMs(write_deadline)) ||
        !WriteAll(input_descriptor_, config.soda_config,
                  static_cast<size_t>(config.soda_config_size),
                  RemainingTimeoutMs(write_deadline))) {
      Shutdown();
      return false;
    }
    bool initialized = false;
    size_t early_event_bytes = 0;
    const auto initialization_deadline =
        std::chrono::steady_clock::now() +
        std::chrono::milliseconds(kGasrInitializationIoTimeoutMs);
    while (!initialized) {
      GasrWireHeader response{};
      if (!ReadAll(output_descriptor_, &response, sizeof(response),
                   RemainingTimeoutMs(initialization_deadline))) {
        Shutdown();
        return false;
      }
      if (response.type == static_cast<uint32_t>(GasrResponse::kInitialized) &&
          response.size == 1) {
        uint8_t value = 0;
        if (!ReadAll(output_descriptor_, &value, sizeof(value),
                     RemainingTimeoutMs(initialization_deadline)) ||
            value != 1) {
          Shutdown();
          return false;
        }
        initialized = true;
        continue;
      }
      if (response.type != static_cast<uint32_t>(GasrResponse::kEvent) ||
          response.size == 0 || response.size > kMaximumGasrEventBytes ||
          early_event_bytes >
              kMaximumGasrEventBytes - static_cast<size_t>(response.size)) {
        Shutdown();
        return false;
      }
      early_events_.emplace_back(response.size);
      if (!ReadAll(output_descriptor_, early_events_.back().data(),
                   early_events_.back().size(),
                   RemainingTimeoutMs(initialization_deadline))) {
        Shutdown();
        return false;
      }
      early_event_bytes += response.size;
    }
    reader_ = std::thread(
        &GasrProcessClient::ReadEvents, callback_state_, process_id_,
        output_descriptor_, std::move(early_events_));
    return true;
  }

  bool Start() { return Send(GasrCommand::kStart, nullptr, 0); }

  bool AddAudio(const char* audio, int size) {
    if (!audio || size <= 0 ||
        static_cast<uint64_t>(size) > kMaximumGasrAudioBytes) {
      return false;
    }
    return Send(GasrCommand::kAddAudio, audio, static_cast<uint32_t>(size));
  }

  bool MarkDone() { return Send(GasrCommand::kMarkDone, nullptr, 0); }

  void Shutdown() {
    if (process_id_ <= 0) {
      ClearCallback();
      return;
    }
    callback_state_->shutting_down.store(true, std::memory_order_release);
    callback_state_->stop.store(true, std::memory_order_release);
    Send(GasrCommand::kDelete, nullptr, 0, kGasrShutdownIoTimeoutMs);
    if (input_descriptor_ >= 0) {
      close(input_descriptor_);
      input_descriptor_ = -1;
    }
    bool exited = false;
    for (int attempt = 0; attempt < 100; ++attempt) {
      int status = 0;
      const pid_t waited = HANDLE_EINTR(waitpid(process_id_, &status, WNOHANG));
      if (waited == process_id_ || (waited < 0 && errno == ECHILD)) {
        kill(-process_id_, SIGKILL);
        exited = true;
        break;
      }
      usleep(10000);
    }
    if (!exited) {
      kill(-process_id_, SIGKILL);
      HANDLE_EINTR(waitpid(process_id_, nullptr, 0));
    }
    process_id_ = -1;
    if (output_descriptor_ >= 0) {
      shutdown(output_descriptor_, SHUT_RDWR);
      close(output_descriptor_);
      output_descriptor_ = -1;
    }
    if (reader_.joinable()) {
      if (reader_.get_id() == std::this_thread::get_id()) {
        reader_.detach();
      } else {
        reader_.join();
      }
    }
    ClearCallback();
    callback_state_->shutting_down.store(false, std::memory_order_release);
  }

 private:
  bool Launch() {
    const std::string library_directory = library_path_.DirName().value();
    int input_pipe[2] = {-1, -1};
    int output_pipe[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, input_pipe) != 0 ||
        socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, output_pipe) != 0) {
      if (input_pipe[0] >= 0) {
        close(input_pipe[0]);
        close(input_pipe[1]);
      }
      if (output_pipe[0] >= 0) {
        close(output_pipe[0]);
        close(output_pipe[1]);
      }
      return false;
    }
    const int input_flags = fcntl(input_pipe[1], F_GETFL);
    const int output_flags = fcntl(output_pipe[0], F_GETFL);
    if (input_flags < 0 || output_flags < 0 ||
        fcntl(input_pipe[1], F_SETFL, input_flags | O_NONBLOCK) != 0 ||
        fcntl(output_pipe[0], F_SETFL, output_flags | O_NONBLOCK) != 0) {
      close(input_pipe[0]);
      close(input_pipe[1]);
      close(output_pipe[0]);
      close(output_pipe[1]);
      return false;
    }
    const pid_t child = fork();
    if (child < 0) {
      close(input_pipe[0]);
      close(input_pipe[1]);
      close(output_pipe[0]);
      close(output_pipe[1]);
      return false;
    }
    if (child == 0) {
      setpgid(0, 0);
      if (dup2(input_pipe[0], STDIN_FILENO) < 0 ||
          dup2(output_pipe[1], STDOUT_FILENO) < 0) {
        _exit(127);
      }
      close(input_pipe[0]);
      close(input_pipe[1]);
      close(output_pipe[0]);
      close(output_pipe[1]);
      char* arguments[] = {
          const_cast<char*>(loader_path_.value().c_str()),
          const_cast<char*>("--library-path"),
          const_cast<char*>(library_directory.c_str()),
          const_cast<char*>(helper_path_.value().c_str()),
          const_cast<char*>(library_path_.value().c_str()), nullptr};
      execv(loader_path_.value().c_str(), arguments);
      _exit(127);
    }
    setpgid(child, child);
    close(input_pipe[0]);
    close(output_pipe[1]);
    input_descriptor_ = input_pipe[1];
    output_descriptor_ = output_pipe[0];
    process_id_ = child;
    return true;
  }

  bool Send(GasrCommand command,
            const void* data,
            uint32_t size,
            int timeout_ms = kGasrCommandIoTimeoutMs) {
    if (process_id_ <= 0 || input_descriptor_ < 0) {
      return false;
    }
    const GasrWireHeader header = {static_cast<uint32_t>(command), size};
    std::lock_guard<std::mutex> lock(write_lock_);
    return WriteAll(input_descriptor_, &header, sizeof(header), timeout_ms) &&
           (size == 0 ||
            WriteAll(input_descriptor_, data, size, timeout_ms));
  }

  struct CallbackState {
    std::mutex lock;
    SerializedSodaEventHandler callback = nullptr;
    void* callback_handle = nullptr;
    std::atomic<bool> stop{false};
    std::atomic<bool> shutting_down{false};
  };

  static void ReadEvents(std::shared_ptr<CallbackState> callback_state,
                         pid_t watched_process_id,
                         int watched_output_descriptor,
                         std::vector<std::vector<char>> early_events) {
    for (const std::vector<char>& event : early_events) {
      if (!DispatchEvent(callback_state, event)) {
        return;
      }
    }
    bool failed = false;
    for (;;) {
      if (!WaitForDescriptor(watched_output_descriptor, POLLIN, 100,
                             std::chrono::steady_clock::now() +
                                 std::chrono::milliseconds(100))) {
        if (callback_state->stop.load(std::memory_order_acquire)) {
          break;
        }
        if (ProcessExited(watched_process_id)) {
          failed = true;
          break;
        }
        continue;
      }
      GasrWireHeader header{};
      if (!ReadAll(watched_output_descriptor, &header, sizeof(header),
                   kGasrCommandIoTimeoutMs)) {
        failed =
            !callback_state->shutting_down.load(std::memory_order_acquire);
        break;
      }
      if (header.type != static_cast<uint32_t>(GasrResponse::kEvent) ||
          header.size == 0 || header.size > kMaximumGasrEventBytes) {
        failed = true;
        break;
      }
      std::vector<char> event(header.size);
      if (!ReadAll(watched_output_descriptor, event.data(), event.size(),
                   kGasrCommandIoTimeoutMs)) {
        failed = true;
        break;
      }
      if (!DispatchEvent(callback_state, event)) {
        return;
      }
    }
    if (failed &&
        !callback_state->shutting_down.load(std::memory_order_acquire)) {
      DispatchTransportFailure(callback_state);
    }
  }

  static bool DispatchEvent(
      const std::shared_ptr<CallbackState>& callback_state,
      const std::vector<char>& event) {
    SerializedSodaEventHandler callback = nullptr;
    void* callback_handle = nullptr;
    {
      std::lock_guard<std::mutex> lock(callback_state->lock);
      if (callback_state->stop.load(std::memory_order_acquire)) {
        return false;
      }
      callback = callback_state->callback;
      callback_handle = callback_state->callback_handle;
    }
    if (callback) {
      callback(event.data(), static_cast<int>(event.size()), callback_handle);
    }
    return !callback_state->stop.load(std::memory_order_acquire);
  }

  static void DispatchTransportFailure(
      const std::shared_ptr<CallbackState>& callback_state) {
    SerializedSodaEventHandler callback = nullptr;
    void* callback_handle = nullptr;
    {
      std::lock_guard<std::mutex> lock(callback_state->lock);
      if (callback_state->stop.load(std::memory_order_acquire)) {
        return;
      }
      callback = callback_state->callback;
      callback_handle = callback_state->callback_handle;
    }
    if (callback) {
      constexpr char kShutdownResponse[] = {'\x08', '\x03'};
      callback(kShutdownResponse, sizeof(kShutdownResponse), callback_handle);
    }
  }

  void ClearCallback() {
    callback_state_->stop.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lock(callback_state_->lock);
    callback_state_->callback = nullptr;
    callback_state_->callback_handle = nullptr;
  }

  const base::FilePath library_path_;
  const base::FilePath loader_path_;
  const base::FilePath helper_path_;
  bool available_ = false;
  pid_t process_id_ = -1;
  int input_descriptor_ = -1;
  int output_descriptor_ = -1;
  std::thread reader_;
  std::vector<std::vector<char>> early_events_;
  std::mutex write_lock_;
  std::shared_ptr<CallbackState> callback_state_ =
      std::make_shared<CallbackState>();
};

SodaLibraryClient::SodaLibraryClient(base::FilePath library_path,
                                     SodaLibraryLoadMode load_mode)
    : load_mode_(load_mode),
      library_(LoadSodaLibrary(library_path, load_mode)),
      create_soda_(reinterpret_cast<CreateSodaFunction>(
          library_.GetFunctionPointer("CreateExtendedSodaAsync"))),
      delete_soda_(reinterpret_cast<DeleteSodaFunction>(
          library_.GetFunctionPointer("DeleteExtendedSodaAsync"))),
      add_audio_(reinterpret_cast<AddAudioFunction>(
          library_.GetFunctionPointer("ExtendedAddAudio"))),
      mark_done_(reinterpret_cast<MarkDoneFunction>(
          library_.GetFunctionPointer("ExtendedSodaMarkDone"))),
      start_soda_(reinterpret_cast<SodaStartFunction>(
          library_.GetFunctionPointer("ExtendedSodaStart"))),
      update_recognition_context_(
          reinterpret_cast<UpdateRecognitionContextFunction>(
              library_.GetFunctionPointer("UpdateRecognitionContext"))) {
  if (load_mode_ == SodaLibraryLoadMode::kGasrLocal) {
    gasr_process_ = std::make_unique<GasrProcessClient>(library_path);
    is_loaded_ = gasr_process_->available();
  } else {
    is_loaded_ = library_.is_valid() && create_soda_ && delete_soda_ &&
                 add_audio_ && mark_done_ && start_soda_;
  }
}

SodaLibraryClient::~SodaLibraryClient() {
  Shutdown();
}

bool SodaLibraryClient::is_loaded() const {
  return is_loaded_;
}

bool SodaLibraryClient::is_initialized() const {
  return soda_instance_ != nullptr;
}

bool SodaLibraryClient::supports_context_updates() const {
  return load_mode_ == SodaLibraryLoadMode::kDesktopGlobal && is_loaded_ &&
         update_recognition_context_ != nullptr;
}

bool SodaLibraryClient::DidAudioFormatChange(int sample_rate,
                                             int channel_count) const {
  return sample_rate != sample_rate_ || channel_count != channel_count_;
}

NO_SANITIZE("cfi-icall")
bool SodaLibraryClient::Initialize(::SerializedSodaConfig config,
                                   int sample_rate,
                                   int channel_count) {
  if (!is_loaded_ || !config.soda_config || config.soda_config_size <= 0 ||
      !config.callback || sample_rate <= 0 || channel_count <= 0) {
    return false;
  }
  Shutdown();
  if (gasr_process_) {
    if (!gasr_process_->Initialize(config)) {
      return false;
    }
    soda_instance_ = this;
  } else {
    soda_instance_ = create_soda_(config);
    if (!soda_instance_) {
      return false;
    }
  }
  sample_rate_ = sample_rate;
  channel_count_ = channel_count;
  return true;
}

NO_SANITIZE("cfi-icall")
bool SodaLibraryClient::Start() {
  if (!soda_instance_ || started_) {
    return false;
  }
  if (gasr_process_) {
    if (!gasr_process_->Start()) {
      return false;
    }
  } else {
    start_soda_(soda_instance_);
  }
  started_ = true;
  return true;
}

NO_SANITIZE("cfi-icall")
bool SodaLibraryClient::AddAudio(const char* audio, int size) {
  if (!soda_instance_ || !started_ || !audio || size <= 0) {
    return false;
  }
  if (gasr_process_) {
    return gasr_process_->AddAudio(audio, size);
  }
  add_audio_(soda_instance_, audio, size);
  return true;
}

NO_SANITIZE("cfi-icall")
bool SodaLibraryClient::MarkDone() {
  if (!soda_instance_ || !started_) {
    return false;
  }
  if (gasr_process_) {
    return gasr_process_->MarkDone();
  }
  mark_done_(soda_instance_);
  return true;
}

NO_SANITIZE("cfi-icall")
bool SodaLibraryClient::UpdateRecognitionContext(
    ::RecognitionContext context) {
  if (gasr_process_ || !soda_instance_ || !started_ ||
      !update_recognition_context_ || !context.recognition_context ||
      context.recognition_context_size < 0) {
    return false;
  }
  update_recognition_context_(soda_instance_, context);
  return true;
}

NO_SANITIZE("cfi-icall")
void SodaLibraryClient::Shutdown() {
  if (gasr_process_) {
    gasr_process_->Shutdown();
  } else if (soda_instance_) {
    delete_soda_(soda_instance_);
  }
  soda_instance_ = nullptr;
  sample_rate_ = 0;
  channel_count_ = 0;
  started_ = false;
}

bool SodaLibraryClient::Reset(::SerializedSodaConfig config,
                              int sample_rate,
                              int channel_count) {
  return Initialize(config, sample_rate, channel_count) && Start();
}

}
