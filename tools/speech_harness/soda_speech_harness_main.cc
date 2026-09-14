#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "base/at_exit.h"
#include "base/command_line.h"
#include "base/environment.h"
#include "base/files/file_descriptor_watcher_posix.h"
#include "base/files/file_path.h"
#include "base/functional/bind.h"
#include "base/functional/callback.h"
#include "base/location.h"
#include "base/posix/eintr_wrapper.h"
#include "base/run_loop.h"
#include "base/strings/string_number_conversions.h"
#include "base/task/sequenced_task_runner.h"
#include "base/task/single_thread_task_executor.h"
#include "base/threading/thread.h"
#include "base/time/time.h"
#include "tools/speech_harness/canonical_ndjson_output.h"
#include "tools/speech_harness/external_process_translator.h"
#include "tools/speech_harness/network_web_speech_recognition_backend.h"
#include "tools/speech_harness/raw_pcm_file_source.h"
#include "tools/speech_harness/raw_tcp_pcm_source.h"
#include "tools/speech_harness/recognition_session_coordinator.h"
#include "tools/speech_harness/runner_surface_options.h"
#include "tools/speech_harness/soda_backend_config.h"
#include "tools/speech_harness/soda_profile_resources.h"
#include "tools/speech_harness/soda_recognition_backend.h"
#include "tools/speech_harness/streaming_event.h"
#include "tools/speech_harness/streaming_types.h"

namespace {

constexpr char kBackendSwitch[] = "backend";
constexpr char kSodaComponentRootSwitch[] = "soda-component-root";
constexpr char kPcmSwitch[] = "pcm";
constexpr char kSodaConfigTemplateSwitch[] = "soda-config-template";
constexpr char kLegacyConfigTemplateSwitch[] = "config-template";
constexpr char kLanguageSwitch[] = "language";
constexpr char kSampleRateSwitch[] = "sample-rate";
constexpr char kChannelsSwitch[] = "channels";
constexpr char kListenAddressSwitch[] = "listen-address";
constexpr char kListenPortSwitch[] = "listen-port";
constexpr char kStopOnEofSwitch[] = "stop-on-eof";
constexpr char kRealtimePacingSwitch[] = "realtime-pacing";
constexpr char kSurfaceSwitch[] = "surface";
constexpr char kTargetLanguageSwitch[] = "target-language";
constexpr char kTranslatorSwitch[] = "translator";
constexpr char kTranslatorProgramSwitch[] = "translator-program";
constexpr char kTranslatorConfigSwitch[] = "translator-config";
constexpr char kControlStdinSwitch[] = "control-stdin";
constexpr char kAutoLanguageSwitch[] = "auto-language";
constexpr char kSodaApiKeyEnvironment[] = "GOOGLE_API_KEY_SODA";
// This standalone build is unbranded. Chromium's DefaultApiKeys uses this
// exact sentinel when no generated SODA key or environment override exists.
constexpr char kChromiumUnsetApiToken[] = "dummytoken";
constexpr char kGasrApiToken[] = "dummy_api_key";
constexpr char kSodaBackend[] = "soda";
constexpr char kNetworkWebSpeechBackend[] = "network-web-speech";

constexpr uint64_t kMaxQueuedAudioFrames = 32768;
constexpr uint64_t kMaxBackendSubmissionFrames = 4096;
constexpr uint64_t kGasrSubmissionFrames = 1024;
constexpr base::TimeDelta kGasrFileSubmissionDelay = base::Milliseconds(20);
constexpr size_t kQueueBytes = 1024 * 1024;
constexpr size_t kTerminalReserveBytes = 128 * 1024;
constexpr size_t kMaxSourceRanges = 256;
constexpr size_t kMaxOutputRecordBytes = 2 * 1024 * 1024;
constexpr size_t kMaxPendingSessionEvents = 4096;
constexpr base::TimeDelta kOutputWriteDeadline = base::Seconds(2);

constexpr speech_harness::SurfaceId kRawSurfaceId = 1;
constexpr speech_harness::SurfaceId kCaptionSurfaceId = 2;
constexpr speech_harness::SurfaceId kTranslatedSurfaceId = 3;

enum class RunnerBackendKind {
  kSoda,
  kNetworkWebSpeech,
};

class ScopedNonBlockingOutput {
 public:
  ScopedNonBlockingOutput() {
    stdout_flags_ = HANDLE_EINTR(fcntl(STDOUT_FILENO, F_GETFL));
    if (stdout_flags_ < 0) {
      return;
    }
    stdout_changed_ =
        HANDLE_EINTR(fcntl(STDOUT_FILENO, F_SETFL,
                           stdout_flags_ | O_NONBLOCK)) == 0;
    valid_ = stdout_changed_;
    if (!valid_) {
      Restore();
    }
  }

  ScopedNonBlockingOutput(const ScopedNonBlockingOutput&) = delete;
  ScopedNonBlockingOutput& operator=(const ScopedNonBlockingOutput&) = delete;

  ~ScopedNonBlockingOutput() { Restore(); }

  bool valid() const { return valid_; }

 private:
  void Restore() {
    if (stdout_changed_) {
      HANDLE_EINTR(fcntl(STDOUT_FILENO, F_SETFL, stdout_flags_));
      stdout_changed_ = false;
    }
  }

  int stdout_flags_ = -1;
  bool stdout_changed_ = false;
  bool valid_ = false;
};

class RunnerControlInput {
 public:
  RunnerControlInput() {
    stdin_flags_ = HANDLE_EINTR(fcntl(STDIN_FILENO, F_GETFL));
    if (stdin_flags_ < 0) {
      diagnostic_ = "Unable to read harness control descriptor flags.";
      return;
    }
    stdin_changed_ =
        HANDLE_EINTR(fcntl(STDIN_FILENO, F_SETFL,
                           stdin_flags_ | O_NONBLOCK)) == 0;
    if (!stdin_changed_) {
      diagnostic_ = "Unable to make harness control input nonblocking.";
      return;
    }
    watcher_ = base::FileDescriptorWatcher::WatchReadable(
        STDIN_FILENO,
        base::BindRepeating(&RunnerControlInput::OnReadable,
                            base::Unretained(this)));
    if (!watcher_) {
      diagnostic_ = "Unable to watch harness control input.";
      return;
    }
    valid_ = true;
  }

  RunnerControlInput(const RunnerControlInput&) = delete;
  RunnerControlInput& operator=(const RunnerControlInput&) = delete;

  ~RunnerControlInput() {
    watcher_.reset();
    if (stdin_changed_) {
      HANDLE_EINTR(fcntl(STDIN_FILENO, F_SETFL, stdin_flags_));
    }
  }

  bool valid() const { return valid_; }
  bool failed() const { return failed_; }
  bool translation_enabled() const { return translation_enabled_; }
  const std::string& diagnostic() const { return diagnostic_; }

  bool BindCoordinator(
      speech_harness::RecognitionSessionCoordinator* coordinator) {
    coordinator_ = coordinator;
    if (failed_) {
      return false;
    }
    return ApplyTranslationState();
  }

  void UnbindCoordinator() { coordinator_ = nullptr; }

 private:
  void OnReadable() {
    std::array<char, 1024> bytes;
    size_t received = 0;
    while (received < 4096) {
      const size_t limit = std::min(bytes.size(), 4096 - received);
      const ssize_t result =
          HANDLE_EINTR(read(STDIN_FILENO, bytes.data(), limit));
      if (result > 0) {
        received += static_cast<size_t>(result);
        buffer_.append(bytes.data(), static_cast<size_t>(result));
        if (buffer_.size() > 4096) {
          Fail("Harness control input exceeded its finite buffer.");
          return;
        }
        if (!ProcessLines()) {
          return;
        }
        continue;
      }
      if (result == 0) {
        watcher_.reset();
        if (!buffer_.empty()) {
          Fail("Harness control input ended with an incomplete command.");
        }
        return;
      }
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        return;
      }
      Fail("Harness control input failed while reading a command.");
      return;
    }
  }

  bool ProcessLines() {
    for (;;) {
      const size_t newline = buffer_.find('\n');
      if (newline == std::string::npos) {
        return true;
      }
      std::string command = buffer_.substr(0, newline);
      buffer_.erase(0, newline + 1);
      if (!command.empty() && command.back() == '\r') {
        command.pop_back();
      }
      if (command == "translation=on") {
        translation_enabled_ = true;
      } else if (command == "translation=off") {
        translation_enabled_ = false;
      } else {
        Fail("Harness control input contains an unsupported command.");
        return false;
      }
      if (!ApplyTranslationState()) {
        return false;
      }
    }
  }

  bool ApplyTranslationState() {
    if (!coordinator_) {
      return true;
    }
    speech_harness::BackendCommandResult result =
        coordinator_->SetTranslationEnabled(kTranslatedSurfaceId,
                                             translation_enabled_);
    if (result.status == speech_harness::BackendCommandStatus::kAccepted ||
        result.status == speech_harness::BackendCommandStatus::kClosed) {
      return true;
    }
    Fail(result.diagnostic.empty()
             ? "Harness could not apply the translation control state."
             : std::move(result.diagnostic));
    return false;
  }

  void Fail(std::string diagnostic) {
    if (failed_) {
      return;
    }
    failed_ = true;
    valid_ = false;
    diagnostic_ = std::move(diagnostic);
    watcher_.reset();
    if (coordinator_) {
      coordinator_->Abort();
    }
  }

  std::unique_ptr<base::FileDescriptorWatcher::Controller> watcher_;
  speech_harness::RecognitionSessionCoordinator* coordinator_ = nullptr;
  std::string buffer_;
  std::string diagnostic_;
  int stdin_flags_ = -1;
  bool stdin_changed_ = false;
  bool valid_ = false;
  bool failed_ = false;
  bool translation_enabled_ = false;
};

bool IsSupportedSwitch(std::string_view name) {
  return name == kBackendSwitch || name == kSodaComponentRootSwitch ||
         name == kPcmSwitch || name == kSodaConfigTemplateSwitch ||
         name == kLegacyConfigTemplateSwitch || name == kLanguageSwitch ||
         name == kSampleRateSwitch || name == kChannelsSwitch ||
         name == kListenAddressSwitch || name == kListenPortSwitch ||
         name == kStopOnEofSwitch || name == kRealtimePacingSwitch ||
         name == kSurfaceSwitch ||
         name == kTargetLanguageSwitch ||
         name == kTranslatorSwitch || name == kTranslatorProgramSwitch ||
         name == kTranslatorConfigSwitch || name == kControlStdinSwitch ||
         name == kAutoLanguageSwitch;
}

std::string_view SurfaceName(speech_harness::RunnerSurfaceKind kind) {
  switch (kind) {
    case speech_harness::RunnerSurfaceKind::kRaw:
      return "raw";
    case speech_harness::RunnerSurfaceKind::kCaption:
      return "caption";
    case speech_harness::RunnerSurfaceKind::kTranslatedCaption:
      return "translated";
  }
}

speech_harness::SurfaceId SurfaceIdForKind(
    speech_harness::RunnerSurfaceKind kind) {
  switch (kind) {
    case speech_harness::RunnerSurfaceKind::kRaw:
      return kRawSurfaceId;
    case speech_harness::RunnerSurfaceKind::kCaption:
      return kCaptionSurfaceId;
    case speech_harness::RunnerSurfaceKind::kTranslatedCaption:
      return kTranslatedSurfaceId;
  }
}

class RunnerCompletionState {
 public:
  RunnerCompletionState(
      std::vector<speech_harness::SurfaceId> expected_surfaces,
      base::OnceClosure quit)
      : quit_(std::move(quit)) {
    for (speech_harness::SurfaceId surface_id : expected_surfaces) {
      surfaces_.push_back({surface_id, false, false});
    }
  }

  void OnCompletion(speech_harness::SurfaceId surface_id,
                    speech_harness::CompletionEvent completion) {
    if (completion.success_class ==
            speech_harness::CompletionSuccessClass::kFailed ||
        completion.success_class ==
            speech_harness::CompletionSuccessClass::kCancelled) {
      failed_ = true;
    }
    if (completion.scope == speech_harness::EventScope::kSession) {
      session_completed_ = true;
    } else if (SurfaceState* surface = FindSurface(surface_id)) {
      surface->completed = true;
    }
    MaybeQuit();
  }

  void OnSinkFailure(speech_harness::SurfaceId surface_id) {
    failed_ = true;
    output_failed_ = true;
    if (SurfaceState* surface = FindSurface(surface_id)) {
      surface->completed = true;
      surface->unavailable = true;
    }
    MaybeQuit();
  }

  bool failed() const { return failed_; }
  bool output_failed() const { return output_failed_; }
  bool session_completed() const { return session_completed_; }

 private:
  struct SurfaceState {
    speech_harness::SurfaceId surface_id = 0;
    bool completed = false;
    bool unavailable = false;
  };

  SurfaceState* FindSurface(speech_harness::SurfaceId surface_id) {
    const auto found = std::ranges::find_if(
        surfaces_, [surface_id](const SurfaceState& surface) {
          return surface.surface_id == surface_id;
        });
    return found == surfaces_.end() ? nullptr : &*found;
  }

  void MaybeQuit() {
    if (!quit_) {
      return;
    }
    const bool all_completed =
        std::ranges::all_of(surfaces_, &SurfaceState::completed);
    const bool all_unavailable =
        std::ranges::all_of(surfaces_, &SurfaceState::unavailable);
    if ((session_completed_ && all_completed) || all_unavailable) {
      std::move(quit_).Run();
    }
  }

  std::vector<SurfaceState> surfaces_;
  base::OnceClosure quit_;
  bool session_completed_ = false;
  bool failed_ = false;
  bool output_failed_ = false;
};

class RunnerTextSink final : public speech_harness::TextSurfaceSink {
 public:
  using CompletionCallback = base::RepeatingCallback<void(
      speech_harness::SurfaceId, speech_harness::CompletionEvent)>;
  using FailureCallback =
      base::OnceCallback<void(speech_harness::SurfaceId)>;

  RunnerTextSink(
      speech_harness::RunnerSurfaceKind kind,
      speech_harness::SurfaceId surface_id,
      std::shared_ptr<speech_harness::CanonicalNdjsonOutput> output,
      scoped_refptr<base::SequencedTaskRunner> owner_task_runner,
      CompletionCallback completion_callback,
      FailureCallback failure_callback)
      : kind_(kind),
        surface_id_(surface_id),
        output_(std::move(output)),
        owner_task_runner_(std::move(owner_task_runner)),
        completion_callback_(std::move(completion_callback)),
        failure_callback_(std::move(failure_callback)) {}

  speech_harness::SinkDeliveryResult OnCanonicalEvent(
      std::shared_ptr<const speech_harness::CanonicalEvent> event) override {
    if (!SurfaceAcceptsKind(event->envelope.kind)) {
      return FailOutput(speech_harness::SinkDeliveryResult::kFailed);
    }
    const speech_harness::CanonicalNdjsonOutputResult written =
        output_->WriteEvent(*event, surface_id_,
                            base::TimeTicks::Now() + kOutputWriteDeadline);
    if (!written.ok()) {
      speech_harness::SinkDeliveryResult result =
          speech_harness::SinkDeliveryResult::kFailed;
      if (written.status ==
          speech_harness::CanonicalNdjsonOutputStatus::kDisconnected) {
        result = speech_harness::SinkDeliveryResult::kDisconnected;
      } else if (written.status ==
                 speech_harness::CanonicalNdjsonOutputStatus::kDeadline) {
        result = speech_harness::SinkDeliveryResult::kDeadline;
      }
      return FailOutput(result);
    }

    if (event->envelope.kind ==
        speech_harness::CanonicalEventKind::kCompletion) {
      const speech_harness::CompletionEvent& completion =
          std::get<speech_harness::CompletionEvent>(event->payload);
      if (!owner_task_runner_->PostTask(
              FROM_HERE,
              base::BindOnce(completion_callback_, surface_id_, completion))) {
        return FailOutput(speech_harness::SinkDeliveryResult::kDisconnected);
      }
    }
    return speech_harness::SinkDeliveryResult::kDelivered;
  }

 private:
  bool SurfaceAcceptsKind(speech_harness::CanonicalEventKind kind) const {
    if (kind == speech_harness::CanonicalEventKind::kRecognitionUpdate) {
      return kind_ == speech_harness::RunnerSurfaceKind::kRaw;
    }
    if (kind == speech_harness::CanonicalEventKind::kCaptionRevision) {
      return kind_ == speech_harness::RunnerSurfaceKind::kCaption;
    }
    if (kind ==
        speech_harness::CanonicalEventKind::kTranslatedCaptionRevision) {
      return kind_ ==
             speech_harness::RunnerSurfaceKind::kTranslatedCaption;
    }
    return true;
  }

  speech_harness::SinkDeliveryResult FailOutput(
      speech_harness::SinkDeliveryResult result) {
    if (failure_callback_) {
      output_->RemoveSubscription(surface_id_);
      owner_task_runner_->PostTask(
          FROM_HERE,
          base::BindOnce(std::move(failure_callback_), surface_id_));
    }
    return result;
  }

  const speech_harness::RunnerSurfaceKind kind_;
  const speech_harness::SurfaceId surface_id_;
  const std::shared_ptr<speech_harness::CanonicalNdjsonOutput> output_;
  const scoped_refptr<base::SequencedTaskRunner> owner_task_runner_;
  CompletionCallback completion_callback_;
  FailureCallback failure_callback_;
};

class RunnerFileObserver final
    : public speech_harness::RawPcmFileSourceObserver {
 public:
  void OnRawPcmFileEof(speech_harness::SourceEpochId, uint64_t) override {}
  void OnRawPcmFileError(
      speech_harness::RawPcmFileSourceError) override {}
};

class RunnerTcpObserver final
    : public speech_harness::RawTcpPcmSourceObserver {
 public:
  void OnRawTcpPcmConnected(speech_harness::SourceEpochId) override {}
  void OnRawTcpPcmEof(speech_harness::SourceEpochId,
                      uint64_t,
                      bool) override {}
  void OnRawTcpPcmError(
      speech_harness::RawTcpPcmSourceError error) override {
    if (!error.diagnostic.empty()) {
      std::cerr << error.diagnostic << std::endl;
    }
  }
};

enum class RunnerSourceKind {
  kFile,
  kTcp,
};

std::optional<int> ParsePositiveInt(const base::CommandLine& command_line,
                                    const char* name,
                                    int default_value) {
  if (!command_line.HasSwitch(name)) {
    return default_value;
  }
  int parsed = 0;
  if (!base::StringToInt(command_line.GetSwitchValueASCII(name), &parsed) ||
      parsed <= 0) {
    return std::nullopt;
  }
  return parsed;
}

std::optional<base::FilePath> ParseAliasedPath(
    const base::CommandLine& command_line,
    const char* primary_switch,
    const char* legacy_switch) {
  const bool has_primary = command_line.HasSwitch(primary_switch);
  const bool has_legacy = command_line.HasSwitch(legacy_switch);
  if (!has_primary && !has_legacy) {
    return std::nullopt;
  }
  const std::string primary =
      has_primary ? command_line.GetSwitchValueASCII(primary_switch) : "";
  const std::string legacy =
      has_legacy ? command_line.GetSwitchValueASCII(legacy_switch) : "";
  if ((has_primary && primary.empty()) || (has_legacy && legacy.empty()) ||
      (has_primary && has_legacy && primary != legacy)) {
    return std::nullopt;
  }
  return base::FilePath::FromUTF8Unsafe(has_primary ? primary : legacy);
}

void PrintUsage() {
  std::cerr
      << "Usage: soda_speech_harness "
         "--backend=soda --soda-component-root=DIR (--pcm=FILE | "
         "--listen-port=PORT), or --backend=network-web-speech "
         "(--pcm=FILE | --listen-port=PORT). "
         "[--listen-address=127.0.0.1] [--stop-on-eof] "
         "[--soda-config-template=FILE] [--language=en-US] [--auto-language] "
         "[--sample-rate=16000] [--channels=1] [--realtime-pacing] "
         "[--surface=raw|caption|translated[,..]]\n"
         "Translated output additionally requires --target-language=TAG "
         "--translator=process --translator-program=/absolute/path "
         "[--translator-config=/absolute/path] [--control-stdin]. "
         "--surface may be repeated; "
         "raw remains the default. Identity translation is never used.\n"
         "Deprecated SODA-only alias: --config-template=FILE. "
         "A gasr prep root containing libsoda.so, SODAModels, and "
         "ld-linux.so is selected automatically. --auto-language also "
         "requires the packaged SODAMultilangModels set. "
         "GOOGLE_API_KEY_SODA supplies the "
         "SODA-specific verification credential. The network Web Speech "
         "credential is embedded with build.py --api-key-file; "
         "neither credential is exposed in the process command line. "
         "--realtime-pacing is file-only. TCP accepts "
         "one producer at a time; --stop-on-eof keeps the listener alive and "
         "uses a fresh recognition session for each feed. Without it, clean "
         "EOF waits for a bounded reconnect and requires a boundary-capable "
         "backend."
      << std::endl;
}

speech_harness::SessionCoordinatorOptions MakeSessionOptions(
    speech_harness::SessionId session_id,
    speech_harness::PcmStreamDescriptor descriptor,
    std::string language,
    RunnerBackendKind backend_kind,
    RunnerSourceKind source_kind,
    bool stop_on_eof) {
  speech_harness::SessionCoordinatorOptions options;
  options.session_id = session_id;
  options.backend_options.pcm = descriptor;
  options.backend_options.primary_language = std::move(language);
  options.backend_options.continuous = true;
  options.backend_options.interim_results = true;
  options.backend_options.max_alternatives = 1;
  options.backend_options.quality =
      speech_harness::RecognitionQuality::kConversation;
  options.backend_options.enable_formatting = true;
  options.backend_options.mask_offensive_words = false;
  if (backend_kind == RunnerBackendKind::kNetworkWebSpeech) {
    options.backend_options.on_device =
        speech_harness::OnDevicePreference::kNoPreference;
    options.backend_options.allow_cloud_fallback = true;
  } else {
    options.backend_options.on_device =
        speech_harness::OnDevicePreference::kRequireOnDevice;
    options.backend_options.allow_cloud_fallback = false;
  }
  options.max_queued_audio_frames = kMaxQueuedAudioFrames;
  options.backend_stall_timeout = base::Seconds(10);
  options.finalization_timeout =
      backend_kind == RunnerBackendKind::kNetworkWebSpeech
          ? base::Seconds(15)
          : base::Seconds(5);
  options.reconnect_timeout = base::Seconds(30);
  options.terminal_output_timeout = base::Seconds(5);
  options.source_eof_policy =
      source_kind == RunnerSourceKind::kTcp && !stop_on_eof
          ? speech_harness::SourceEofPolicy::kAwaitReconnect
          : speech_harness::SourceEofPolicy::kStopAndDrain;
  options.source_error_policy =
      source_kind == RunnerSourceKind::kTcp && !stop_on_eof
          ? speech_harness::SourceErrorPolicy::kDrainThenAwaitReconnect
          : speech_harness::SourceErrorPolicy::kAbortSession;
  options.backend_callback_queue = {64, kQueueBytes};
  options.max_accepted_source_ranges = kMaxSourceRanges;
  options.max_submitted_source_ranges = kMaxSourceRanges;
  options.max_discarded_source_ranges = kMaxSourceRanges;
  return options;
}

speech_harness::RawTextSurfaceOptions MakeRawSurfaceOptions() {
  speech_harness::RawTextSurfaceOptions options;
  options.surface_id = kRawSurfaceId;
  options.interim_results = true;
  options.max_alternatives = 1;
  options.continuous = true;
  options.output_queue = {128, kQueueBytes};
  options.terminal_error_reserve_bytes = kTerminalReserveBytes;
  options.terminal_completion_reserve_bytes = kTerminalReserveBytes;
  return options;
}

speech_harness::CaptionTextSurfaceOptions MakeCaptionSurfaceOptions(
    std::string_view language) {
  speech_harness::CaptionTextSurfaceOptions options;
  options.surface_id = kCaptionSurfaceId;
  options.continuous = true;
  options.stabilizer.min_token_frequency = 2;
  options.stabilizer.max_utf8_bytes = 16 * 1024;
  options.stabilizer.max_unicode_scalars = 4096;
  const bool format_english =
      speech_harness::IsEnglishCaptionLanguage(language);
  options.stabilizer.display_format.normalize_spacing = format_english;
  options.stabilizer.display_format.capitalize_sentences = format_english;
  options.stabilizer.display_format.append_period_to_final = format_english;
  options.output_queue = {128, kQueueBytes};
  options.terminal_error_reserve_bytes = kTerminalReserveBytes;
  options.terminal_completion_reserve_bytes = kTerminalReserveBytes;
  return options;
}

speech_harness::TranslatedCaptionSurfaceOptions
MakeTranslatedSurfaceOptions(std::string source_language,
                             std::string target_language,
                             bool initially_enabled) {
  speech_harness::TranslatedCaptionSurfaceOptions options;
  options.surface_id = kTranslatedSurfaceId;
  options.continuous = true;
  options.initially_enabled = initially_enabled;
  options.stabilizer.min_token_frequency = 2;
  options.stabilizer.max_utf8_bytes = 16 * 1024;
  options.stabilizer.max_unicode_scalars = 4096;
  // Preserve exact source text for translation. English display formatting is
  // applied only after a successful translation and is keyed to the target
  // language inside TranslatedCaptionSurface.
  options.target_display_format.normalize_spacing = true;
  options.target_display_format.capitalize_sentences = true;
  options.target_display_format.append_period_to_final = true;
  options.source_language = std::move(source_language);
  options.target_language = std::move(target_language);
  options.failure_policy =
      speech_harness::TranslationFailurePolicy::kContinue;
  options.request_timeout = base::Seconds(5);
  options.max_retries = 0;
  options.max_active_final_requests = 2;
  options.max_queued_final_requests = 8;
  options.max_reorder_records = 16;
  options.max_retained_text_bytes = 256 * 1024;
  options.max_output_utf8_bytes = 16 * 1024;
  options.max_output_unicode_scalars = 4096;
  options.output_queue = {128, kQueueBytes};
  options.terminal_error_reserve_bytes = kTerminalReserveBytes;
  options.terminal_completion_reserve_bytes = kTerminalReserveBytes;
  return options;
}

}  // namespace

int main(int argc, char** argv) {
  base::AtExitManager exit_manager;
  std::signal(SIGPIPE, SIG_IGN);
  ScopedNonBlockingOutput nonblocking_output;
  if (!nonblocking_output.valid()) {
    return 1;
  }
  base::CommandLine::Init(argc, argv);
  const base::CommandLine& command_line =
      *base::CommandLine::ForCurrentProcess();
  std::vector<std::string_view> raw_arguments;
  raw_arguments.reserve(argc > 1 ? static_cast<size_t>(argc - 1) : 0);
  for (int index = 1; index < argc; ++index) {
    raw_arguments.emplace_back(argv[index]);
  }
  speech_harness::RunnerSurfaceOptionsParseResult surface_parse =
      speech_harness::ParseRunnerSurfaceOptions(raw_arguments);
  if (!surface_parse.validation.ok()) {
    std::cerr << surface_parse.validation.diagnostic << std::endl;
    PrintUsage();
    return 2;
  }
  speech_harness::RunnerSurfaceOptions surface_options =
      std::move(surface_parse.options);

  for (const auto& entry : command_line.GetSwitches()) {
    if (!IsSupportedSwitch(entry.first)) {
      std::cerr << "Unsupported option: --" << entry.first << std::endl;
      PrintUsage();
      return 2;
    }
  }

  const bool has_file_source = command_line.HasSwitch(kPcmSwitch);
  const bool has_tcp_source = command_line.HasSwitch(kListenPortSwitch);
  const bool control_stdin = command_line.HasSwitch(kControlStdinSwitch);
  const bool auto_language = command_line.HasSwitch(kAutoLanguageSwitch);
  if (has_file_source == has_tcp_source ||
      !command_line.GetSwitchValueASCII(kRealtimePacingSwitch).empty() ||
      !command_line.GetSwitchValueASCII(kStopOnEofSwitch).empty() ||
      !command_line.GetSwitchValueASCII(kControlStdinSwitch).empty() ||
      !command_line.GetSwitchValueASCII(kAutoLanguageSwitch).empty()) {
    std::cerr << "Select exactly one PCM file or TCP listener; boolean switches "
                 "must not have values."
              << std::endl;
    PrintUsage();
    return 2;
  }
  const RunnerSourceKind source_kind =
      has_tcp_source ? RunnerSourceKind::kTcp : RunnerSourceKind::kFile;
  const bool realtime_pacing =
      command_line.HasSwitch(kRealtimePacingSwitch);
  const bool stop_on_eof = command_line.HasSwitch(kStopOnEofSwitch);
  if ((source_kind == RunnerSourceKind::kTcp && realtime_pacing) ||
      (source_kind == RunnerSourceKind::kFile &&
       (command_line.HasSwitch(kListenAddressSwitch) || stop_on_eof))) {
    std::cerr << "Realtime pacing is file-only; listen-address and stop-on-eof "
                 "are TCP-only."
              << std::endl;
    PrintUsage();
    return 2;
  }

  const std::string backend_value =
      command_line.GetSwitchValueASCII(kBackendSwitch);
  RunnerBackendKind backend_kind;
  if (backend_value == kSodaBackend) {
    backend_kind = RunnerBackendKind::kSoda;
  } else if (backend_value == kNetworkWebSpeechBackend) {
    backend_kind = RunnerBackendKind::kNetworkWebSpeech;
  } else {
    std::cerr << "Backend must be soda or network-web-speech." << std::endl;
    PrintUsage();
    return 2;
  }
  if (source_kind == RunnerSourceKind::kTcp && !stop_on_eof) {
    std::cerr << "The selected backend requires --stop-on-eof because it "
                 "cannot safely separate delayed recognition across TCP "
                 "reconnect boundaries."
              << std::endl;
    return 2;
  }

  const bool has_soda_resource_switch =
      command_line.HasSwitch(kSodaComponentRootSwitch) ||
      command_line.HasSwitch(kSodaConfigTemplateSwitch) ||
      command_line.HasSwitch(kLegacyConfigTemplateSwitch) || auto_language;
  std::optional<base::FilePath> component_root;
  std::optional<base::FilePath> config_template;
  speech_harness::SodaRuntimeKind soda_runtime =
      speech_harness::SodaRuntimeKind::kLinuxDesktop;
  if (backend_kind == RunnerBackendKind::kSoda) {
    const std::string component_root_value =
        command_line.GetSwitchValueASCII(kSodaComponentRootSwitch);
    if (component_root_value.empty()) {
      std::cerr << "SODA requires one nonempty component root." << std::endl;
      PrintUsage();
      return 2;
    }
    component_root = base::FilePath::FromUTF8Unsafe(component_root_value);
    if (speech_harness::IsGasrSodaRoot(*component_root)) {
      soda_runtime = speech_harness::SodaRuntimeKind::kGasrChromeOs;
    }
    if (command_line.HasSwitch(kSodaConfigTemplateSwitch) ||
        command_line.HasSwitch(kLegacyConfigTemplateSwitch)) {
      config_template = ParseAliasedPath(command_line,
                                         kSodaConfigTemplateSwitch,
                                         kLegacyConfigTemplateSwitch);
      if (!config_template.has_value()) {
        std::cerr << "SODA config-template aliases conflict or are empty."
                  << std::endl;
        return 2;
      }
      if (soda_runtime == speech_harness::SodaRuntimeKind::kGasrChromeOs) {
        std::cerr << "The gasr SODA runtime does not accept config templates."
                  << std::endl;
        return 2;
      }
    }
  } else if (has_soda_resource_switch) {
    std::cerr << "SODA resource switches require --backend=soda." << std::endl;
    return 2;
  }

  const std::optional<int> sample_rate =
      ParsePositiveInt(command_line, kSampleRateSwitch, 16000);
  const std::optional<int> channels =
      ParsePositiveInt(command_line, kChannelsSwitch, 1);
  if (!sample_rate.has_value() || !channels.has_value() || *channels != 1) {
    std::cerr << "Input must be positive-rate signed-16 little-endian mono PCM."
              << std::endl;
    return 2;
  }
  const std::string language =
      command_line.GetSwitchValueASCII(kLanguageSwitch).empty()
          ? "en-US"
          : command_line.GetSwitchValueASCII(kLanguageSwitch);
  speech_harness::PcmStreamDescriptor descriptor{
      speech_harness::PcmSampleFormat::kS16Le,
      static_cast<uint32_t>(*sample_rate), 1,
      speech_harness::PcmChannelLayout::kMono};
  speech_harness::TypeValidationResult descriptor_validation =
      speech_harness::ValidateV1PcmCapabilities(descriptor);
  if (!descriptor_validation.ok() ||
      !speech_harness::ValidateLanguageTag(language).ok()) {
    std::cerr << (descriptor_validation.ok()
                      ? "Language must be a valid BCP 47 tag."
                      : descriptor_validation.diagnostic)
              << std::endl;
    return 2;
  }

  base::FilePath pcm_path;
  std::string listen_address = "127.0.0.1";
  uint16_t listen_port = 0;
  if (source_kind == RunnerSourceKind::kFile) {
    pcm_path = base::FilePath::FromUTF8Unsafe(
        command_line.GetSwitchValueASCII(kPcmSwitch));
    if (pcm_path.empty()) {
      std::cerr << "PCM input path is empty." << std::endl;
      return 2;
    }
  } else {
    const std::optional<int> parsed_port =
        ParsePositiveInt(command_line, kListenPortSwitch, 0);
    if (!parsed_port.has_value() || *parsed_port > 65535) {
      std::cerr << "TCP listen port must be in the range 1..65535."
                << std::endl;
      return 2;
    }
    listen_port = static_cast<uint16_t>(*parsed_port);
    if (command_line.HasSwitch(kListenAddressSwitch)) {
      listen_address =
          command_line.GetSwitchValueASCII(kListenAddressSwitch);
    }
    if (listen_address.empty()) {
      std::cerr << "TCP listen address must not be empty." << std::endl;
      return 2;
    }
  }

  std::unique_ptr<base::Environment> environment = base::Environment::Create();
  std::optional<speech_harness::SodaBackendSelection> soda_selection;
  std::optional<speech_harness::NetworkWebSpeechBackendSelection>
      network_selection;
  if (backend_kind == RunnerBackendKind::kSoda) {
    soda_selection.emplace();
    soda_selection->component_root = *component_root;
    soda_selection->runtime = soda_runtime;
    soda_selection->config_template_path = config_template;
    if (std::optional<std::string> api_key =
            environment->GetVar(kSodaApiKeyEnvironment)) {
      if (api_key->empty()) {
        std::cerr << kSodaApiKeyEnvironment << " must not be empty when set."
                  << std::endl;
        return 2;
      }
      soda_selection->api_key = std::move(*api_key);
    } else {
      soda_selection->api_key =
          soda_runtime == speech_harness::SodaRuntimeKind::kGasrChromeOs
              ? kGasrApiToken
              : kChromiumUnsetApiToken;
    }
    soda_selection->max_submission_frames =
        soda_runtime == speech_harness::SodaRuntimeKind::kGasrChromeOs
            ? kGasrSubmissionFrames
            : kMaxBackendSubmissionFrames;
    soda_selection->submission_credit_delay =
        soda_runtime == speech_harness::SodaRuntimeKind::kGasrChromeOs &&
                source_kind == RunnerSourceKind::kFile
            ? kGasrFileSubmissionDelay
            : base::TimeDelta();
    soda_selection->max_native_callback_events = 64;
    soda_selection->max_native_callback_bytes = kQueueBytes;
    soda_selection->enable_language_identification = auto_language;
    soda_selection->allow_multilingual =
        auto_language ||
        soda_runtime == speech_harness::SodaRuntimeKind::kLinuxDesktop;
    speech_harness::TypeValidationResult preflight =
        speech_harness::PreflightSodaRecognitionBackend(*soda_selection,
                                                         language);
    if (!preflight.ok()) {
      std::cerr << preflight.diagnostic << std::endl;
      return 1;
    }
  } else {
    network_selection.emplace();
    network_selection->max_submission_frames = kMaxBackendSubmissionFrames;
    network_selection->audio_capacity_frames = kMaxBackendSubmissionFrames;
    speech_harness::TypeValidationResult preflight =
        speech_harness::PreflightNetworkWebSpeechRecognitionBackend(
            *network_selection);
    if (!preflight.ok()) {
      std::cerr << preflight.diagnostic << std::endl;
      return 1;
    }
  }

  const bool translated_selected =
      std::ranges::find(
          surface_options.surfaces,
          speech_harness::RunnerSurfaceKind::kTranslatedCaption) !=
      surface_options.surfaces.end();
  if (control_stdin && !translated_selected) {
    std::cerr << "Harness control input requires a translated surface."
              << std::endl;
    return 2;
  }

  base::SingleThreadTaskExecutor task_executor(base::MessagePumpType::IO);
  base::FileDescriptorWatcher file_descriptor_watcher(
      task_executor.task_runner());
  std::unique_ptr<RunnerControlInput> control_input;
  if (control_stdin) {
    control_input = std::make_unique<RunnerControlInput>();
    if (!control_input->valid()) {
      std::cerr << control_input->diagnostic() << std::endl;
      return 1;
    }
  }
  RunnerTcpObserver tcp_observer;
  std::unique_ptr<speech_harness::RawTcpPcmSource> tcp_source;
  speech_harness::SessionId session_id = 1;
  for (;;) {
    if (control_input && control_input->failed()) {
      std::cerr << control_input->diagnostic() << std::endl;
      return 1;
    }
    std::unique_ptr<base::Thread> translator_thread;
    std::unique_ptr<speech_harness::ExternalProcessTranslator> translator;
    if (translated_selected) {
      translator_thread =
          std::make_unique<base::Thread>("external-translator-io");
      base::Thread::Options translator_thread_options(
          base::MessagePumpType::IO, 0);
      if (!translator_thread->StartWithOptions(
              std::move(translator_thread_options))) {
        std::cerr << "Unable to start the external translator I/O sequence."
                  << std::endl;
        return 1;
      }

      speech_harness::ExternalProcessTranslatorOptions translator_options;
      translator_options.program = *surface_options.translator_program;
      translator_options.config_path = surface_options.translator_config;
      translator_options.max_pending_requests = 32;
      translator_options.max_pending_bytes = 4 * 1024 * 1024;
      translator_options.max_wire_message_bytes = 2 * 1024 * 1024;
      translator_options.max_stderr_bytes = 16 * 1024;
      translator_options.startup_timeout = base::Seconds(5);
      translator_options.shutdown_timeout = base::Seconds(1);
      translator_options.stale_response_timeout = base::Seconds(1);
      translator =
          std::make_unique<speech_harness::ExternalProcessTranslator>(
              std::move(translator_options), translator_thread->task_runner());
      if (!translator->configuration_validation().ok()) {
        std::cerr << translator->configuration_validation().diagnostic
                  << std::endl;
        return 2;
      }

      std::optional<speech_harness::ExternalProcessTranslatorPrepareResult>
          translator_prepare_result;
      base::RunLoop translator_prepare_loop;
      translator->Prepare(base::BindOnce(
          [](std::optional<
                 speech_harness::ExternalProcessTranslatorPrepareResult>* result,
             base::OnceClosure quit,
             speech_harness::ExternalProcessTranslatorPrepareResult prepared) {
            *result = std::move(prepared);
            std::move(quit).Run();
          },
          base::Unretained(&translator_prepare_result),
          translator_prepare_loop.QuitClosure()));
      translator_prepare_loop.Run();
      if (!translator_prepare_result.has_value() ||
          !translator_prepare_result->ok()) {
        std::cerr << (translator_prepare_result.has_value()
                          ? translator_prepare_result->diagnostic
                          : "External translator preparation was lost.")
                  << std::endl;
        return 1;
      }
    }

    std::unique_ptr<base::Thread> file_thread;
    if (source_kind == RunnerSourceKind::kFile) {
      file_thread = std::make_unique<base::Thread>("pcm-file-io");
      if (!file_thread->Start()) {
        std::cerr << "Unable to start the bounded file I/O sequence."
                  << std::endl;
        return 1;
      }
    }

    std::vector<speech_harness::SurfaceId> expected_surface_ids;
    expected_surface_ids.reserve(surface_options.surfaces.size());
    for (speech_harness::RunnerSurfaceKind kind : surface_options.surfaces) {
      expected_surface_ids.push_back(SurfaceIdForKind(kind));
    }
    base::RunLoop session_run_loop;
    RunnerCompletionState completion_state(
        expected_surface_ids, session_run_loop.QuitClosure());
    auto output_writer =
        std::make_shared<speech_harness::CanonicalNdjsonOutput>(
            STDOUT_FILENO, kMaxOutputRecordBytes, kMaxPendingSessionEvents,
            expected_surface_ids);
    std::vector<std::unique_ptr<base::Thread>> output_threads;
    std::vector<std::shared_ptr<RunnerTextSink>> sinks;
    output_threads.reserve(surface_options.surfaces.size());
    sinks.reserve(surface_options.surfaces.size());

    std::unique_ptr<speech_harness::RecognitionBackend> recognition_backend;
    if (backend_kind == RunnerBackendKind::kSoda) {
      recognition_backend =
          speech_harness::CreateSodaRecognitionBackend(*soda_selection);
    } else {
      recognition_backend =
          speech_harness::CreateNetworkWebSpeechRecognitionBackend(
              *network_selection);
    }
    speech_harness::RecognitionSessionCoordinator coordinator(
        MakeSessionOptions(session_id, descriptor, language, backend_kind,
                           source_kind, stop_on_eof),
        std::move(recognition_backend));
    speech_harness::TypeValidationResult coordinator_validation =
        coordinator.configuration_validation();
    if (!coordinator_validation.ok()) {
      std::cerr << coordinator_validation.diagnostic << std::endl;
      return 2;
    }

    for (speech_harness::RunnerSurfaceKind kind : surface_options.surfaces) {
      const speech_harness::SurfaceId surface_id = SurfaceIdForKind(kind);
      auto output_thread = std::make_unique<base::Thread>(
          "speech-output-" + std::string(SurfaceName(kind)));
      if (!output_thread->Start()) {
        std::cerr << "Unable to start a bounded text-surface output sequence."
                  << std::endl;
        return 1;
      }
      auto sink = std::make_shared<RunnerTextSink>(
          kind, surface_id, output_writer,
          base::SequencedTaskRunner::GetCurrentDefault(),
          base::BindRepeating(&RunnerCompletionState::OnCompletion,
                              base::Unretained(&completion_state)),
          base::BindOnce(&RunnerCompletionState::OnSinkFailure,
                         base::Unretained(&completion_state)));

      speech_harness::TypeValidationResult surface_result;
      switch (kind) {
        case speech_harness::RunnerSurfaceKind::kRaw:
          surface_result = coordinator.AttachRawSurface(
              MakeRawSurfaceOptions(), sink, output_thread->task_runner());
          break;
        case speech_harness::RunnerSurfaceKind::kCaption:
          surface_result = coordinator.AttachCaptionSurface(
              MakeCaptionSurfaceOptions(language), sink,
              output_thread->task_runner());
          break;
        case speech_harness::RunnerSurfaceKind::kTranslatedCaption:
          surface_result = coordinator.AttachTranslatedCaptionSurface(
              MakeTranslatedSurfaceOptions(
                  language, *surface_options.target_language,
                  control_input ? control_input->translation_enabled() : true),
              std::move(translator), sink, output_thread->task_runner());
          break;
      }
      if (!surface_result.ok()) {
        std::cerr << surface_result.diagnostic << std::endl;
        return 2;
      }
      output_threads.push_back(std::move(output_thread));
      sinks.push_back(std::move(sink));
    }

    RunnerFileObserver file_observer;
    std::unique_ptr<speech_harness::RawPcmFileSource> file_source;
    std::string source_prepare_diagnostic;
    if (source_kind == RunnerSourceKind::kFile) {
      speech_harness::RawPcmFileSourceOptions file_options;
      file_options.path = pcm_path;
      file_options.max_frames_per_read = kMaxBackendSubmissionFrames;
      file_options.max_bytes_per_read =
          speech_harness::kMaxRawPcmFileReadBytes;
      file_options.realtime_pacing = realtime_pacing;
      file_source = std::make_unique<speech_harness::RawPcmFileSource>(
          std::move(file_options), descriptor, &file_observer,
          file_thread->task_runner());
      const speech_harness::TypeValidationResult source_validation =
          file_source->configuration_validation();
      if (!source_validation.ok()) {
        std::cerr << source_validation.diagnostic << std::endl;
        return 2;
      }

      std::optional<speech_harness::RawPcmFilePrepareResult> prepare_result;
      base::RunLoop prepare_run_loop;
      file_source->Prepare(base::BindOnce(
          [](std::optional<speech_harness::RawPcmFilePrepareResult>* result,
             base::OnceClosure quit,
             speech_harness::RawPcmFilePrepareResult prepared) {
            *result = std::move(prepared);
            std::move(quit).Run();
          },
          base::Unretained(&prepare_result), prepare_run_loop.QuitClosure()));
      prepare_run_loop.Run();
      if (!prepare_result.has_value() || !prepare_result->ok()) {
        source_prepare_diagnostic =
            prepare_result.has_value() && !prepare_result->diagnostic.empty()
                ? prepare_result->diagnostic
                : "Unable to prepare the raw PCM file source.";
      }
    } else if (!tcp_source) {
      speech_harness::RawTcpPcmSourceOptions tcp_options;
      tcp_options.listen_address = listen_address;
      tcp_options.listen_port = listen_port;
      tcp_options.max_frames_per_read = kMaxBackendSubmissionFrames;
      tcp_options.max_bytes_per_read =
          speech_harness::kMaxRawTcpPcmReadBytes;
      tcp_options.stop_on_eof = stop_on_eof;
      tcp_options.persistent_listener = true;
      tcp_source = std::make_unique<speech_harness::RawTcpPcmSource>(
          std::move(tcp_options), descriptor, &tcp_observer);
      const speech_harness::TypeValidationResult source_validation =
          tcp_source->configuration_validation();
      if (!source_validation.ok()) {
        std::cerr << source_validation.diagnostic << std::endl;
        return 2;
      }

      std::optional<speech_harness::RawTcpPcmPrepareResult> prepare_result;
      base::RunLoop prepare_run_loop;
      tcp_source->Prepare(base::BindOnce(
          [](std::optional<speech_harness::RawTcpPcmPrepareResult>* result,
             base::OnceClosure quit,
             speech_harness::RawTcpPcmPrepareResult prepared) {
            *result = std::move(prepared);
            std::move(quit).Run();
          },
          base::Unretained(&prepare_result), prepare_run_loop.QuitClosure()));
      prepare_run_loop.Run();
      if (!prepare_result.has_value() || !prepare_result->ok()) {
        source_prepare_diagnostic =
            prepare_result.has_value() && !prepare_result->diagnostic.empty()
                ? prepare_result->diagnostic
                : "Unable to prepare the raw TCP PCM source.";
      }
    }
    if (!source_prepare_diagnostic.empty()) {
      coordinator.FailSourceAdapterStartup(source_prepare_diagnostic);
      session_run_loop.Run();
      base::RunLoop().RunUntilIdle();
      return 1;
    }

    const uint64_t tcp_connections_before =
        tcp_source ? tcp_source->connection_count() : 0;
    speech_harness::BackendCommandResult source_callback;
    if (file_source) {
      coordinator.SetIngressWritableCallback(base::BindRepeating(
          &speech_harness::RawPcmFileSource::OnIngressWritable,
          base::Unretained(file_source.get())));
      source_callback = coordinator.SetSourceReadyCallback(base::BindOnce(
          [](speech_harness::RawPcmFileSource* source,
             speech_harness::RecognitionSessionCoordinator* coordinator) {
            return source->Start(coordinator, 1);
          },
          base::Unretained(file_source.get()), base::Unretained(&coordinator)));
    } else {
      coordinator.SetIngressWritableCallback(base::BindRepeating(
          &speech_harness::RawTcpPcmSource::OnIngressWritable,
          base::Unretained(tcp_source.get())));
      coordinator.SetSourceEpochReadyCallback(base::BindRepeating(
          &speech_harness::RawTcpPcmSource::OnSourceEpochReady,
          base::Unretained(tcp_source.get())));
      source_callback = coordinator.SetSourceReadyCallback(base::BindOnce(
          [](speech_harness::RawTcpPcmSource* source,
             speech_harness::RecognitionSessionCoordinator* coordinator) {
            return source->Start(coordinator, 1);
          },
          base::Unretained(tcp_source.get()), base::Unretained(&coordinator)));
    }
    if (source_callback.status !=
        speech_harness::BackendCommandStatus::kAccepted) {
      std::cerr << source_callback.diagnostic << std::endl;
      return 2;
    }
    if (control_input && !control_input->BindCoordinator(&coordinator)) {
      std::cerr << control_input->diagnostic() << std::endl;
      return 1;
    }

    const speech_harness::BackendStartResult started = coordinator.Start();
    if (started.status == speech_harness::BackendStartStatus::kPending) {
      session_run_loop.Run();
    } else {
      if (!started.diagnostic.empty()) {
        std::cerr << started.diagnostic << std::endl;
      }
      session_run_loop.Run();
    }

    if (control_input) {
      control_input->UnbindCoordinator();
    }
    if (file_source) {
      file_source->Cancel();
    }
    coordinator.SetIngressWritableCallback({});
    coordinator.SetSourceEpochReadyCallback({});
    if (!completion_state.session_completed()) {
      coordinator.Abort();
    }

    speech_harness::BackendCommandResult detached;
    if (tcp_source) {
      detached = tcp_source->DetachSession();
    }
    base::RunLoop().RunUntilIdle();

    if (control_input && control_input->failed()) {
      std::cerr << control_input->diagnostic() << std::endl;
      return 1;
    }
    if (file_source) {
      return completion_state.failed() ? 1 : 0;
    }
    const bool accepted_connection =
        tcp_source->connection_count() > tcp_connections_before;
    if (detached.status != speech_harness::BackendCommandStatus::kAccepted ||
        completion_state.output_failed() || !accepted_connection) {
      if (!detached.diagnostic.empty()) {
        std::cerr << detached.diagnostic << std::endl;
      }
      tcp_source->Cancel();
      return 1;
    }
    if (session_id == std::numeric_limits<speech_harness::SessionId>::max()) {
      std::cerr << "Recognition session identity overflowed." << std::endl;
      tcp_source->Cancel();
      return 1;
    }
    ++session_id;
  }
}
