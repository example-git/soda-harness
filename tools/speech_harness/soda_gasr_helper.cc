#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cctype>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <dlfcn.h>
#include <ffi.h>
#include <unistd.h>

#include "tools/speech_harness/ambernet_language_detector.h"
#include "tools/speech_harness/proto/soda_api.pb.h"
#include "tools/speech_harness/soda_gasr_protocol.h"
#include "tools/speech_harness/soda_library_abi.h"

namespace speech_harness {
namespace {

constexpr size_t kMaximumWarmWorkerQueueDepth = 64;
constexpr std::array<std::string_view, 5> kSupportedClassifierLanguages = {
    "en", "es", "fr", "ja", "ko"};
constexpr uint32_t kIndependentReplayHistorySeconds = 10;
constexpr size_t kMaximumReplaySubmissionBytes = 256 * 1024;
constexpr auto kWarmWorkerQueueTimeout = std::chrono::seconds(1);
constexpr auto kWarmWorkerStartupTimeout = std::chrono::seconds(10);
constexpr uint32_t kLanguageDetectorWindowSeconds = 5;
constexpr uint32_t kLanguageDetectorHopMilliseconds = 2500;
constexpr uint32_t kMaximumLanguageDetectorSampleRate = 192000;

bool ReadAll(int descriptor, void* data, size_t size) {
  auto* bytes = static_cast<uint8_t*>(data);
  size_t offset = 0;
  while (offset < size) {
    const ssize_t read_size = read(descriptor, bytes + offset, size - offset);
    if (read_size <= 0) {
      return false;
    }
    offset += static_cast<size_t>(read_size);
  }
  return true;
}

bool WriteAll(int descriptor, const void* data, size_t size) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  size_t offset = 0;
  while (offset < size) {
    const ssize_t written = write(descriptor, bytes + offset, size - offset);
    if (written <= 0) {
      return false;
    }
    offset += static_cast<size_t>(written);
  }
  return true;
}

class ResponseWriter {
 public:
  bool Send(GasrResponse response, const void* data, uint32_t size) {
    const GasrWireHeader header = {static_cast<uint32_t>(response), size};
    std::lock_guard lock(lock_);
    return WriteAll(STDOUT_FILENO, &header, sizeof(header)) &&
           (size == 0 || WriteAll(STDOUT_FILENO, data, size));
  }

  bool SendEvent(const char* data, int size) {
    if (!data || size <= 0 ||
        static_cast<uint32_t>(size) > kMaximumGasrEventBytes) {
      return false;
    }
    return Send(GasrResponse::kEvent, data, static_cast<uint32_t>(size));
  }

  bool SendInitialized(bool initialized) {
    const uint8_t value = initialized ? 1 : 0;
    return Send(GasrResponse::kInitialized, &value, sizeof(value));
  }

 private:
  std::mutex lock_;
};

class GasrInvoker {
 public:
  using EventCallback = std::function<void(const char*, int)>;

  GasrInvoker(const char* library_path, EventCallback event_callback)
      : event_callback_(std::move(event_callback)) {
    library_ = dlopen(library_path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!library_) {
      return;
    }
    create_ = dlsym(library_, "CreateExtendedSodaAsync");
    delete_ = dlsym(library_, "DeleteExtendedSodaAsync");
    add_audio_ = dlsym(library_, "ExtendedAddAudio");
    mark_done_ = dlsym(library_, "ExtendedSodaMarkDone");
    start_ = dlsym(library_, "ExtendedSodaStart");
    callback_argument_types_ = {
        &ffi_type_pointer, &ffi_type_sint, &ffi_type_pointer};
    config_elements_ = {&ffi_type_pointer, &ffi_type_sint, &ffi_type_pointer,
                        &ffi_type_pointer, nullptr};
    config_type_.type = FFI_TYPE_STRUCT;
    config_type_.elements = config_elements_.data();
    create_argument_types_ = {&config_type_};
    one_pointer_argument_types_ = {&ffi_type_pointer};
    add_audio_argument_types_ = {
        &ffi_type_pointer, &ffi_type_pointer, &ffi_type_sint};
    valid_ = create_ && delete_ && add_audio_ && mark_done_ && start_ &&
             ffi_prep_cif(&callback_cif_, FFI_DEFAULT_ABI,
                          callback_argument_types_.size(), &ffi_type_void,
                          callback_argument_types_.data()) == FFI_OK &&
             ffi_prep_cif(&create_cif_, FFI_DEFAULT_ABI,
                          create_argument_types_.size(), &ffi_type_pointer,
                          create_argument_types_.data()) == FFI_OK &&
             ffi_prep_cif(&one_pointer_cif_, FFI_DEFAULT_ABI,
                          one_pointer_argument_types_.size(), &ffi_type_void,
                          one_pointer_argument_types_.data()) == FFI_OK &&
             ffi_prep_cif(&add_audio_cif_, FFI_DEFAULT_ABI,
                          add_audio_argument_types_.size(), &ffi_type_void,
                          add_audio_argument_types_.data()) == FFI_OK;
    if (!valid_) {
      return;
    }
    closure_ = static_cast<ffi_closure*>(
        ffi_closure_alloc(sizeof(ffi_closure), &callback_code_));
    valid_ = closure_ &&
             ffi_prep_closure_loc(closure_, &callback_cif_, &Dispatch, this,
                                  callback_code_) == FFI_OK;
  }

  ~GasrInvoker() {
    Delete();
    if (closure_) {
      ffi_closure_free(closure_);
    }
  }

  bool valid() const { return valid_; }

  bool Initialize(const std::string& config_bytes) {
    if (!valid_ || instance_ || config_bytes.empty() ||
        config_bytes.size() >
            static_cast<size_t>(std::numeric_limits<int>::max())) {
      return false;
    }
    SerializedSodaConfig config = {
        config_bytes.data(), static_cast<int>(config_bytes.size()),
        reinterpret_cast<SerializedSodaEventHandler>(callback_code_), nullptr};
    void* arguments[] = {&config};
    ffi_call(&create_cif_, FFI_FN(create_), &instance_, arguments);
    return instance_ != nullptr;
  }

  bool Start() {
    if (!instance_) {
      return false;
    }
    CallOnePointer(start_);
    return true;
  }

  bool AddAudio(const char* audio, int size) {
    if (!instance_ || !audio || size <= 0) {
      return false;
    }
    void* arguments[] = {&instance_, &audio, &size};
    ffi_call(&add_audio_cif_, FFI_FN(add_audio_), nullptr, arguments);
    return true;
  }

  bool MarkDone() {
    if (!instance_) {
      return false;
    }
    CallOnePointer(mark_done_);
    return true;
  }

  void Delete() {
    if (!instance_) {
      return;
    }
    CallOnePointer(delete_);
    instance_ = nullptr;
  }

 private:
  static void Dispatch(ffi_cif*, void*, void** arguments, void* user_data) {
    auto* self = static_cast<GasrInvoker*>(user_data);
    const char* data = *static_cast<const char**>(arguments[0]);
    const int size = *static_cast<int*>(arguments[1]);
    if (self && data && size > 0 &&
        static_cast<uint32_t>(size) <= kMaximumGasrEventBytes) {
      self->event_callback_(data, size);
    }
  }

  void CallOnePointer(void* function) {
    if (!instance_ || !function) {
      return;
    }
    void* arguments[] = {&instance_};
    ffi_call(&one_pointer_cif_, FFI_FN(function), nullptr, arguments);
  }

  EventCallback event_callback_;
  void* library_ = nullptr;
  void* create_ = nullptr;
  void* delete_ = nullptr;
  void* add_audio_ = nullptr;
  void* mark_done_ = nullptr;
  void* start_ = nullptr;
  void* instance_ = nullptr;
  std::array<ffi_type*, 3> callback_argument_types_{};
  std::array<ffi_type*, 5> config_elements_{};
  ffi_type config_type_{};
  std::array<ffi_type*, 1> create_argument_types_{};
  std::array<ffi_type*, 1> one_pointer_argument_types_{};
  std::array<ffi_type*, 3> add_audio_argument_types_{};
  ffi_cif callback_cif_{};
  ffi_cif create_cif_{};
  ffi_cif one_pointer_cif_{};
  ffi_cif add_audio_cif_{};
  ffi_closure* closure_ = nullptr;
  void* callback_code_ = nullptr;
  bool valid_ = false;
};

std::string PrimaryLanguage(std::string language) {
  std::ranges::transform(language, language.begin(),
                         [](unsigned char value) {
                           return static_cast<char>(std::tolower(value));
                         });
  const size_t separator = language.find('-');
  return language.substr(0, separator);
}

struct SherpaOnnxOfflineStream;
struct SherpaOnnxSpokenLanguageIdentification;

struct SherpaOnnxSpokenLanguageIdentificationWhisperConfig {
  const char* encoder;
  const char* decoder;
  int32_t tail_paddings;
};

struct SherpaOnnxSpokenLanguageIdentificationConfig {
  SherpaOnnxSpokenLanguageIdentificationWhisperConfig whisper;
  int32_t num_threads;
  int32_t debug;
  const char* provider;
};

struct SherpaOnnxSpokenLanguageIdentificationResult {
  const char* lang;
};

class ShadowLanguageDetector {
 public:
  static std::unique_ptr<ShadowLanguageDetector> Create(
      const std::string& serialized_config,
      bool* requested) {
    *requested = false;
    const char* enabled = getenv("SPEECH_HARNESS_LID_SHADOW");
    if (!enabled || strcmp(enabled, "1") != 0) {
      return nullptr;
    }
    *requested = true;

    const char* library_path = getenv("SPEECH_HARNESS_LID_LIBRARY");
    const char* encoder_path = getenv("SPEECH_HARNESS_LID_ENCODER");
    const char* decoder_path = getenv("SPEECH_HARNESS_LID_DECODER");
    if (!IsAbsolutePath(library_path) || !IsAbsolutePath(encoder_path) ||
        !IsAbsolutePath(decoder_path)) {
      return nullptr;
    }

    speech::soda::chrome::ExtendedSodaConfigMsg config;
    if (!config.ParseFromString(serialized_config) ||
        config.channel_count() != 1 || config.sample_rate() <= 0 ||
        config.sample_rate() >
            static_cast<int32_t>(kMaximumLanguageDetectorSampleRate)) {
      return nullptr;
    }

    auto detector = std::unique_ptr<ShadowLanguageDetector>(
        new ShadowLanguageDetector(config.sample_rate()));
    return detector->Initialize(library_path, encoder_path, decoder_path)
               ? std::move(detector)
               : nullptr;
  }

  ~ShadowLanguageDetector() {
    {
      std::lock_guard lock(lock_);
      stopping_ = true;
      pending_window_.reset();
      work_available_.notify_all();
    }
    if (thread_.joinable()) {
      thread_.join();
    }
    if (identifier_) {
      destroy_identifier_(identifier_);
    }
    if (library_) {
      dlclose(library_);
    }
  }

  bool AddAudio(const char* audio, int size) {
    if (!audio || size <= 0 || size % static_cast<int>(sizeof(int16_t)) != 0) {
      return false;
    }
    const size_t frame_count = static_cast<size_t>(size) / sizeof(int16_t);
    std::vector<int16_t> decoded(frame_count);
    for (size_t index = 0; index < frame_count; ++index) {
      const size_t offset = index * sizeof(int16_t);
      const uint16_t value =
          static_cast<uint8_t>(audio[offset]) |
          (static_cast<uint16_t>(static_cast<uint8_t>(audio[offset + 1])) << 8);
      decoded[index] = static_cast<int16_t>(value);
    }

    std::lock_guard lock(lock_);
    if (stopping_ || total_frames_ >
                         std::numeric_limits<uint64_t>::max() - frame_count) {
      return false;
    }
    total_frames_ += frame_count;
    window_.insert(window_.end(), decoded.begin(), decoded.end());
    if (window_.size() > window_frames_) {
      window_.erase(window_.begin(),
                    window_.begin() + (window_.size() - window_frames_));
    }
    while (total_frames_ >= next_window_end_frame_) {
      if (window_.size() == window_frames_) {
        pending_window_ = Window{window_,
                                 next_window_end_frame_ - window_frames_,
                                 next_window_end_frame_};
        work_available_.notify_one();
      }
      if (next_window_end_frame_ >
          std::numeric_limits<uint64_t>::max() - hop_frames_) {
        next_window_end_frame_ = std::numeric_limits<uint64_t>::max();
        break;
      }
      next_window_end_frame_ += hop_frames_;
    }
    return true;
  }

 private:
  using CreateIdentifier = const SherpaOnnxSpokenLanguageIdentification* (*)(
      const SherpaOnnxSpokenLanguageIdentificationConfig*);
  using DestroyIdentifier = void (*)(
      const SherpaOnnxSpokenLanguageIdentification*);
  using CreateStream = SherpaOnnxOfflineStream* (*)(
      const SherpaOnnxSpokenLanguageIdentification*);
  using AcceptWaveform = void (*)(const SherpaOnnxOfflineStream*,
                                  int32_t,
                                  const float*,
                                  int32_t);
  using Compute = const SherpaOnnxSpokenLanguageIdentificationResult* (*)(
      const SherpaOnnxSpokenLanguageIdentification*,
      const SherpaOnnxOfflineStream*);
  using DestroyResult = void (*)(
      const SherpaOnnxSpokenLanguageIdentificationResult*);
  using DestroyStream = void (*)(const SherpaOnnxOfflineStream*);

  struct Window {
    std::vector<int16_t> samples;
    uint64_t start_frame;
    uint64_t end_frame;
  };

  explicit ShadowLanguageDetector(int32_t sample_rate)
      : sample_rate_(sample_rate),
        window_frames_(static_cast<size_t>(sample_rate) *
                       kLanguageDetectorWindowSeconds),
        hop_frames_((static_cast<uint64_t>(sample_rate) *
                     kLanguageDetectorHopMilliseconds) /
                    1000),
        next_window_end_frame_(window_frames_) {
    window_.reserve(window_frames_);
  }

  static bool IsAbsolutePath(const char* path) {
    return path && path[0] == '/' && path[1] != '\0';
  }

  template <typename Function>
  bool LoadFunction(const char* name, Function* function) {
    *function = reinterpret_cast<Function>(dlsym(library_, name));
    return *function != nullptr;
  }

  bool Initialize(const char* library_path,
                  const char* encoder_path,
                  const char* decoder_path) {
    library_ = dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
    if (!library_ ||
        !LoadFunction("SherpaOnnxCreateSpokenLanguageIdentification",
                      &create_identifier_) ||
        !LoadFunction("SherpaOnnxDestroySpokenLanguageIdentification",
                      &destroy_identifier_) ||
        !LoadFunction(
            "SherpaOnnxSpokenLanguageIdentificationCreateOfflineStream",
            &create_stream_) ||
        !LoadFunction("SherpaOnnxAcceptWaveformOffline", &accept_waveform_) ||
        !LoadFunction("SherpaOnnxSpokenLanguageIdentificationCompute",
                      &compute_) ||
        !LoadFunction("SherpaOnnxDestroySpokenLanguageIdentificationResult",
                      &destroy_result_) ||
        !LoadFunction("SherpaOnnxDestroyOfflineStream", &destroy_stream_)) {
      return false;
    }
    const SherpaOnnxSpokenLanguageIdentificationConfig config = {
        {encoder_path, decoder_path, 0}, 2, 0, "cpu"};
    identifier_ = create_identifier_(&config);
    if (!identifier_) {
      return false;
    }
    thread_ = std::thread(&ShadowLanguageDetector::ThreadMain, this);
    return true;
  }

  void ThreadMain() {
    for (;;) {
      Window window;
      {
        std::unique_lock lock(lock_);
        work_available_.wait(
            lock, [this] { return stopping_ || pending_window_.has_value(); });
        if (stopping_) {
          return;
        }
        window = std::move(*pending_window_);
        pending_window_.reset();
      }

      const auto started = std::chrono::steady_clock::now();
      std::string language;
      SherpaOnnxOfflineStream* stream = create_stream_(identifier_);
      if (stream) {
        std::vector<float> samples(window.samples.size());
        std::ranges::transform(window.samples, samples.begin(),
                               [](int16_t sample) {
                                 return static_cast<float>(sample) / 32768.0f;
                               });
        accept_waveform_(stream, sample_rate_, samples.data(),
                         static_cast<int32_t>(samples.size()));
        const SherpaOnnxSpokenLanguageIdentificationResult* result =
            compute_(identifier_, stream);
        if (result && result->lang) {
          language = PrimaryLanguage(result->lang);
        }
        if (result) {
          destroy_result_(result);
        }
        destroy_stream_(stream);
      }
      const double compute_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - started)
              .count();
      const bool valid_language =
          !language.empty() && language.size() <= 8 &&
          std::ranges::all_of(language, [](unsigned char value) {
            return std::islower(value) != 0;
          });
      const bool supported =
          valid_language &&
          std::ranges::find(kSupportedClassifierLanguages, language) !=
              kSupportedClassifierLanguages.end();
      fprintf(stderr,
              "INDEPENDENT_LID window_start_frame=%" PRIu64
              " window_end_frame=%" PRIu64
              " language=%s supported=%d compute_ms=%.3f\n",
              window.start_frame, window.end_frame,
              valid_language ? language.c_str() : "invalid", supported ? 1 : 0,
              compute_ms);
    }
  }

  const int32_t sample_rate_;
  const size_t window_frames_;
  const uint64_t hop_frames_;
  uint64_t next_window_end_frame_;
  void* library_ = nullptr;
  CreateIdentifier create_identifier_ = nullptr;
  DestroyIdentifier destroy_identifier_ = nullptr;
  CreateStream create_stream_ = nullptr;
  AcceptWaveform accept_waveform_ = nullptr;
  Compute compute_ = nullptr;
  DestroyResult destroy_result_ = nullptr;
  DestroyStream destroy_stream_ = nullptr;
  const SherpaOnnxSpokenLanguageIdentification* identifier_ = nullptr;
  std::mutex lock_;
  std::condition_variable work_available_;
  std::vector<int16_t> window_;
  std::optional<Window> pending_window_;
  std::thread thread_;
  uint64_t total_frames_ = 0;
  bool stopping_ = false;
};

class WarmEventRouter {
 public:
  WarmEventRouter(ResponseWriter* writer,
                  std::vector<std::string> worker_languages,
                  std::string primary_language,
                  bool start_with_primary_language,
                  bool has_native_detector)
      : writer_(writer),
        worker_languages_(std::move(worker_languages)),
        selected_language_(start_with_primary_language
                               ? PrimaryLanguage(std::move(primary_language))
                               : std::string()),
        independently_routed_(!has_native_detector),
        worker_stop_index_offset_(has_native_detector ? 1 : 0),
        stopped_(worker_languages_.size() + worker_stop_index_offset_, false),
        routed_workers_(worker_languages_.size(), false) {
    if (!selected_language_.empty() && selected_language_ != "en") {
      sticky_secondary_language_ = selected_language_;
    }
  }

  std::optional<size_t> SelectedWorkerIndex() {
    std::lock_guard lock(lock_);
    const auto selected =
        std::ranges::find(worker_languages_, selected_language_);
    if (selected == worker_languages_.end()) {
      return std::nullopt;
    }
    return static_cast<size_t>(selected - worker_languages_.begin());
  }

  void OnIndependentCandidate(
      const AmberNetLanguagePrediction& prediction) {
    std::lock_guard lock(lock_);
    if (shutting_down_ ||
        std::ranges::find(worker_languages_, prediction.language) ==
            worker_languages_.end()) {
      return;
    }
    SendEventLocked(LanguageEvent(
        prediction.language, ConfidenceLevel(prediction.probability),
        speech::soda::chrome::SodaLangIdEvent::DEFAULT_NO_SWITCH));
  }

  bool BeginIndependentRoute(size_t worker_index) {
    std::lock_guard lock(lock_);
    if (shutting_down_ || !independently_routed_ ||
        worker_index >= worker_languages_.size() ||
        installing_worker_.has_value()) {
      return false;
    }
    installing_worker_ = worker_index;
    routed_workers_[worker_index] = true;
    return true;
  }

  void CommitIndependentRoute(
      const AmberNetLanguagePrediction& prediction,
      const AmberNetRoutingDecision& decision) {
    std::lock_guard lock(lock_);
    if (shutting_down_ || !installing_worker_.has_value() ||
        *installing_worker_ >= worker_languages_.size() ||
        worker_languages_[*installing_worker_] != decision.language) {
      _exit(1);
    }
    selected_language_ = decision.language;
    published_language_ = selected_language_;
    SendEventLocked(LanguageEvent(
        prediction.language, ConfidenceLevel(prediction.probability),
        speech::soda::chrome::SodaLangIdEvent::SWITCH_SUCCEEDED));
    installing_worker_.reset();
    while (!pending_route_events_.empty()) {
      const std::string event = std::move(pending_route_events_.front());
      pending_route_events_.pop_front();
      pending_route_event_bytes_ -= event.size();
      SendEventLocked(event.data(), static_cast<int>(event.size()));
    }
  }

  void OnDetectorEvent(const char* data, int size) {
    speech::soda::chrome::SodaResponse response;
    if (!response.ParseFromArray(data, size)) {
      return;
    }
    std::lock_guard lock(lock_);
    if (shutting_down_) {
      return;
    }
    switch (response.soda_type()) {
      case speech::soda::chrome::SodaResponse::LANGID:
        if (!response.has_langid_event()) {
          return;
        }
        {
          const std::string detected_language =
              PrimaryLanguage(response.langid_event().language());
          if (std::ranges::find(worker_languages_, detected_language) ==
              worker_languages_.end()) {
            return;
          }
          response.mutable_langid_event()->set_asr_switch_result(
              ApplyDetectedLanguageLocked(
                  detected_language,
                  response.langid_event().confidence_level())
                  ? speech::soda::chrome::SodaLangIdEvent::SWITCH_SUCCEEDED
                  : speech::soda::chrome::SodaLangIdEvent::DEFAULT_NO_SWITCH);
          SendEventLocked(response);
        }
        return;
      case speech::soda::chrome::SodaResponse::STOP:
        HandleStopLocked(0, data, size);
        return;
      case speech::soda::chrome::SodaResponse::SHUTDOWN:
        SendEventLocked(data, size);
        return;
      case speech::soda::chrome::SodaResponse::UNKNOWN:
      case speech::soda::chrome::SodaResponse::RECOGNITION:
      case speech::soda::chrome::SodaResponse::START:
      case speech::soda::chrome::SodaResponse::ENDPOINT:
      case speech::soda::chrome::SodaResponse::AUDIO_LEVEL:
      case speech::soda::chrome::SodaResponse::LOGS_ONLY_ARTIFICIAL_MESSAGE:
        return;
    }
  }

  void OnWorkerEvent(size_t worker_index, const char* data, int size) {
    speech::soda::chrome::SodaResponse response;
    if (!response.ParseFromArray(data, size)) {
      return;
    }
    std::lock_guard lock(lock_);
    if (shutting_down_ || worker_index >= worker_languages_.size()) {
      return;
    }
    switch (response.soda_type()) {
      case speech::soda::chrome::SodaResponse::RECOGNITION:
        if (independently_routed_) {
          if (!routed_workers_[worker_index]) {
            return;
          }
          if (installing_worker_ == worker_index) {
            if (static_cast<size_t>(size) > kMaximumPendingRouteEventBytes ||
                pending_route_events_.size() >= kMaximumPendingRouteEvents ||
                pending_route_event_bytes_ >
                    kMaximumPendingRouteEventBytes - static_cast<size_t>(size)) {
              _exit(1);
            }
            pending_route_events_.emplace_back(data, static_cast<size_t>(size));
            pending_route_event_bytes_ += static_cast<size_t>(size);
            return;
          }
          if (published_language_ != worker_languages_[worker_index]) {
            SendEventLocked(LanguageEvent(
                worker_languages_[worker_index], 3,
                speech::soda::chrome::SodaLangIdEvent::SWITCH_SUCCEEDED));
            published_language_ = worker_languages_[worker_index];
          }
          SendEventLocked(data, size);
          return;
        }
        if (worker_languages_[worker_index] == selected_language_) {
          if (selected_language_ == "en" &&
              response.has_recognition_result() &&
              response.recognition_result().result_type() ==
                  speech::soda::chrome::SodaRecognitionResult::FINAL &&
              english_final_lines_ < kEnglishFinalsBeforeNewLanguage) {
            ++english_final_lines_;
          }
          SendEventLocked(data, size);
        }
        return;
      case speech::soda::chrome::SodaResponse::STOP:
        HandleStopLocked(worker_index + worker_stop_index_offset_, data, size);
        return;
      case speech::soda::chrome::SodaResponse::SHUTDOWN:
        SendEventLocked(data, size);
        return;
      case speech::soda::chrome::SodaResponse::UNKNOWN:
      case speech::soda::chrome::SodaResponse::START:
      case speech::soda::chrome::SodaResponse::ENDPOINT:
      case speech::soda::chrome::SodaResponse::AUDIO_LEVEL:
      case speech::soda::chrome::SodaResponse::LANGID:
      case speech::soda::chrome::SodaResponse::LOGS_ONLY_ARTIFICIAL_MESSAGE:
        return;
    }
  }

  void ShutDown() {
    std::lock_guard lock(lock_);
    shutting_down_ = true;
  }

 private:
  static int ConfidenceLevel(double probability) {
    return probability >= 0.90 ? 3 : probability >= 0.75 ? 2 : 1;
  }

  static speech::soda::chrome::SodaResponse LanguageEvent(
      std::string_view language,
      int confidence_level,
      speech::soda::chrome::SodaLangIdEvent::AsrSwitchResult switch_result) {
    speech::soda::chrome::SodaResponse response;
    response.set_soda_type(speech::soda::chrome::SodaResponse::LANGID);
    auto* event = response.mutable_langid_event();
    if (language == "en") {
      event->set_language("en-US");
    } else if (language == "es") {
      event->set_language("es-ES");
    } else if (language == "fr") {
      event->set_language("fr-FR");
    } else if (language == "ja") {
      event->set_language("ja-JP");
    } else {
      event->set_language("ko-KR");
    }
    event->set_confidence_level(confidence_level);
    event->set_asr_switch_result(switch_result);
    return response;
  }

  static constexpr size_t kEnglishFinalsBeforeNewLanguage = 3;
  static constexpr size_t kHighConfidenceDetectionsBeforeSwitch = 20;
  static constexpr size_t kMaximumPendingRouteEvents = 256;
  static constexpr size_t kMaximumPendingRouteEventBytes = 4 * 1024 * 1024;

  void ResetCandidateLocked() {
    candidate_language_.clear();
    candidate_high_confidence_events_ = 0;
  }

  bool ApplyDetectedLanguageLocked(const std::string& detected_language,
                                   int confidence_level) {
    if (confidence_level != 3 || detected_language == selected_language_) {
      ResetCandidateLocked();
      return false;
    }
    if (selected_language_ != "en" && detected_language != "en") {
      ResetCandidateLocked();
      return false;
    }
    const bool returning_to_sticky_secondary =
        selected_language_ == "en" && sticky_secondary_language_.has_value() &&
        detected_language == *sticky_secondary_language_;
    if (selected_language_ == "en" && !returning_to_sticky_secondary &&
        english_final_lines_ < kEnglishFinalsBeforeNewLanguage) {
      ResetCandidateLocked();
      return false;
    }
    if (candidate_language_ != detected_language) {
      candidate_language_ = detected_language;
      candidate_high_confidence_events_ = 1;
    } else if (candidate_high_confidence_events_ <
               kHighConfidenceDetectionsBeforeSwitch) {
      ++candidate_high_confidence_events_;
    }
    if (candidate_high_confidence_events_ <
        kHighConfidenceDetectionsBeforeSwitch) {
      return false;
    }
    ResetCandidateLocked();
    if (detected_language == "en") {
      selected_language_ = "en";
      english_final_lines_ = 0;
      return true;
    }
    sticky_secondary_language_ = detected_language;
    selected_language_ = detected_language;
    english_final_lines_ = 0;
    return true;
  }

  void HandleStopLocked(size_t index, const char* data, int size) {
    if (index >= stopped_.size() || stopped_[index]) {
      return;
    }
    stopped_[index] = true;
    if (stop_event_.empty()) {
      stop_event_.assign(data, static_cast<size_t>(size));
    }
    if (std::ranges::all_of(stopped_, [](bool stopped) { return stopped; })) {
      SendEventLocked(stop_event_.data(), static_cast<int>(stop_event_.size()));
    }
  }

  void SendEventLocked(const speech::soda::chrome::SodaResponse& response) {
    const std::string serialized = response.SerializeAsString();
    SendEventLocked(serialized.data(), static_cast<int>(serialized.size()));
  }

  void SendEventLocked(const char* data, int size) {
    if (!writer_->SendEvent(data, size)) {
      _exit(1);
    }
  }

  ResponseWriter* const writer_;
  const std::vector<std::string> worker_languages_;
  std::string selected_language_;
  std::string candidate_language_;
  std::optional<std::string> sticky_secondary_language_;
  size_t english_final_lines_ = 0;
  size_t candidate_high_confidence_events_ = 0;
  const bool independently_routed_;
  const size_t worker_stop_index_offset_;
  std::vector<bool> stopped_;
  std::vector<bool> routed_workers_;
  std::optional<size_t> installing_worker_;
  std::deque<std::string> pending_route_events_;
  size_t pending_route_event_bytes_ = 0;
  std::string published_language_;
  std::string stop_event_;
  std::mutex lock_;
  bool shutting_down_ = false;
};

enum class WorkerCommandType {
  kStart,
  kAudio,
  kMarkDone,
};

struct WorkerCommand {
  WorkerCommandType type;
  std::shared_ptr<const std::string> audio;
};

class NativeWorker {
 public:
  NativeWorker(std::string library_path,
               std::string config,
               GasrInvoker::EventCallback event_callback)
      : library_path_(std::move(library_path)),
        config_(std::move(config)),
        event_callback_(std::move(event_callback)) {}

  ~NativeWorker() { Stop(); }

  void StartThread() { thread_ = std::thread(&NativeWorker::ThreadMain, this); }

  bool WaitUntilReady() {
    std::unique_lock lock(lock_);
    return state_changed_.wait_for(
               lock, kWarmWorkerStartupTimeout,
               [this] { return ready_ || failed_; }) &&
           ready_;
  }

  bool StartRecognition() {
    if (!Enqueue({WorkerCommandType::kStart, nullptr})) {
      return false;
    }
    std::unique_lock lock(lock_);
    return state_changed_.wait_for(
               lock, kWarmWorkerStartupTimeout,
               [this] { return started_ || failed_; }) &&
           started_;
  }

  bool AddAudio(std::shared_ptr<const std::string> audio) {
    return audio && !audio->empty() &&
           Enqueue({WorkerCommandType::kAudio, std::move(audio)});
  }

  bool MarkDone() {
    return Enqueue({WorkerCommandType::kMarkDone, nullptr});
  }

  void Stop() {
    {
      std::lock_guard lock(lock_);
      stopping_ = true;
      commands_.clear();
      state_changed_.notify_all();
    }
    if (thread_.joinable()) {
      thread_.join();
    }
  }

 private:
  bool Enqueue(WorkerCommand command) {
    std::unique_lock lock(lock_);
    if (!state_changed_.wait_for(
            lock, kWarmWorkerQueueTimeout,
            [this] {
              return stopping_ || failed_ ||
                     commands_.size() < kMaximumWarmWorkerQueueDepth;
            }) ||
        stopping_ || failed_) {
      return false;
    }
    commands_.push_back(std::move(command));
    state_changed_.notify_all();
    return true;
  }

  void ThreadMain() {
    GasrInvoker invoker(library_path_.c_str(), event_callback_);
    if (!invoker.valid() || !invoker.Initialize(config_)) {
      std::lock_guard lock(lock_);
      failed_ = true;
      state_changed_.notify_all();
      return;
    }
    {
      std::lock_guard lock(lock_);
      ready_ = true;
      state_changed_.notify_all();
    }

    for (;;) {
      WorkerCommand command;
      {
        std::unique_lock lock(lock_);
        state_changed_.wait(
            lock, [this] { return stopping_ || !commands_.empty(); });
        if (stopping_) {
          break;
        }
        command = std::move(commands_.front());
        commands_.pop_front();
        state_changed_.notify_all();
      }

      bool succeeded = false;
      switch (command.type) {
        case WorkerCommandType::kStart:
          succeeded = invoker.Start();
          break;
        case WorkerCommandType::kAudio:
          succeeded = invoker.AddAudio(command.audio->data(),
                                       static_cast<int>(command.audio->size()));
          break;
        case WorkerCommandType::kMarkDone:
          succeeded = invoker.MarkDone();
          break;
      }
      if (!succeeded) {
        std::lock_guard lock(lock_);
        failed_ = true;
        state_changed_.notify_all();
        break;
      }
      if (command.type == WorkerCommandType::kStart) {
        std::lock_guard lock(lock_);
        started_ = true;
        state_changed_.notify_all();
      }
    }
    invoker.Delete();
  }

  const std::string library_path_;
  const std::string config_;
  const GasrInvoker::EventCallback event_callback_;
  std::mutex lock_;
  std::condition_variable state_changed_;
  std::deque<WorkerCommand> commands_;
  std::thread thread_;
  bool ready_ = false;
  bool started_ = false;
  bool failed_ = false;
  bool stopping_ = false;
};

enum class WarmPoolDetectorKind {
  kNativeTest,
  kAmberNet,
};

struct PcmHistoryChunk {
  std::shared_ptr<const std::string> audio;
  uint64_t start_frame;
  uint64_t end_frame;
};

struct WorkerPcmMapping {
  uint64_t local_start_frame;
  uint64_t local_end_frame;
  uint64_t session_start_frame;
  uint64_t session_end_frame;
};

class WarmLanguagePool {
 public:
  static std::unique_ptr<WarmLanguagePool> Create(
      std::string library_path,
      const std::string& serialized_config,
      ResponseWriter* writer,
      bool* requested) {
    *requested = false;
    const char* ambernet_enabled =
        getenv("SPEECH_HARNESS_AMBERNET_LID_ROUTER");
    const char* native_test_enabled =
        getenv("SPEECH_HARNESS_WARM_LANGUAGE_POOL");
    const bool ambernet_requested =
        ambernet_enabled && strcmp(ambernet_enabled, "1") == 0;
    const bool native_test_requested =
        native_test_enabled && strcmp(native_test_enabled, "1") == 0;
    if (!ambernet_requested && !native_test_requested) {
      return nullptr;
    }
    *requested = true;
    const WarmPoolDetectorKind detector_kind =
        ambernet_requested ? WarmPoolDetectorKind::kAmberNet
                           : WarmPoolDetectorKind::kNativeTest;
    speech::soda::chrome::ExtendedSodaConfigMsg detector_config;
    if (!detector_config.ParseFromString(serialized_config) ||
        detector_config.channel_count() != 1 ||
        detector_config.sample_rate() <= 0 ||
        !detector_config.enable_lang_id() ||
        !detector_config.has_multilang_config() ||
        detector_config.multilang_config()
                .multilang_language_pack_directory_size() < 2) {
      return nullptr;
    }

    std::vector<std::pair<std::string, std::string>> models;
    std::optional<std::string> primary_language;
    for (const auto& [language, path] :
         detector_config.multilang_config()
             .multilang_language_pack_directory()) {
      const std::string primary = PrimaryLanguage(language);
      if (primary.empty() || path.empty() ||
          std::ranges::find_if(models, [&primary](const auto& model) {
            return model.first == primary;
          }) != models.end()) {
        return nullptr;
      }
      models.emplace_back(primary, path);
      if (path == detector_config.language_pack_directory()) {
        primary_language = primary;
      }
    }
    if (!primary_language.has_value()) {
      return nullptr;
    }
    std::ranges::sort(models);
    if (models.size() != kSupportedClassifierLanguages.size()) {
      return nullptr;
    }
    for (size_t index = 0; index < models.size(); ++index) {
      if (models[index].first != kSupportedClassifierLanguages[index]) {
        return nullptr;
      }
    }
    auto pool = std::unique_ptr<WarmLanguagePool>(new WarmLanguagePool(
        detector_kind, std::move(library_path), std::move(detector_config),
        std::move(models), std::move(*primary_language), writer));
    return pool->Initialize() ? std::move(pool) : nullptr;
  }

  ~WarmLanguagePool() { ShutDown(); }

  bool Start() {
    if (detector_worker_ && !detector_worker_->StartRecognition()) {
      return false;
    }
    for (auto& worker : workers_) {
      if (!worker->StartRecognition()) {
        return false;
      }
    }
    return true;
  }

  bool AddAudio(const char* audio, int size) {
    if (!audio || size <= 0 || size % static_cast<int>(sizeof(int16_t)) != 0 ||
        static_cast<uint32_t>(size) > kMaximumGasrAudioBytes) {
      return false;
    }
    auto shared_audio =
        std::make_shared<const std::string>(audio, static_cast<size_t>(size));
    if (detector_kind_ == WarmPoolDetectorKind::kNativeTest) {
      if (!detector_worker_->AddAudio(shared_audio)) {
        return false;
      }
      const std::optional<size_t> selected = router_->SelectedWorkerIndex();
      return selected.has_value() && *selected < models_.size() &&
             workers_[*selected]->AddAudio(std::move(shared_audio));
    }

    std::lock_guard lock(route_lock_);
    const uint64_t submission_start_frame = total_frames_;
    if (!AppendHistory(shared_audio) ||
        !ambernet_detector_->AddAudio(audio, size)) {
      return false;
    }
    const std::optional<size_t> selected = router_->SelectedWorkerIndex();
    if (!selected.has_value()) {
      return true;
    }
    if (*selected >= workers_.size() ||
        !workers_[*selected]->AddAudio(std::move(shared_audio)) ||
        !RecordWorkerAudio(*selected, submission_start_frame, total_frames_)) {
      return false;
    }
    worker_accepted_end_frames_[*selected] = total_frames_;
    return true;
  }

  bool MarkDone() {
    if (detector_worker_ && !detector_worker_->MarkDone()) {
      return false;
    }
    for (auto& worker : workers_) {
      if (!worker->MarkDone()) {
        return false;
      }
    }
    return true;
  }

  void ShutDown() {
    if (shut_down_) {
      return;
    }
    shut_down_ = true;
    router_->ShutDown();
    ambernet_detector_.reset();
    if (detector_worker_) {
      detector_worker_->Stop();
    }
    for (auto& worker : workers_) {
      worker->Stop();
    }
  }

 private:
  WarmLanguagePool(
      WarmPoolDetectorKind detector_kind,
      std::string library_path,
      speech::soda::chrome::ExtendedSodaConfigMsg detector_config,
      std::vector<std::pair<std::string, std::string>> models,
      std::string primary_language,
      ResponseWriter* writer)
      : detector_kind_(detector_kind),
        library_path_(std::move(library_path)),
        detector_config_(std::move(detector_config)),
        models_(std::move(models)),
        maximum_history_frames_(
            static_cast<uint64_t>(detector_config_.sample_rate()) *
            kIndependentReplayHistorySeconds),
        routing_policy_(WorkerLanguages()),
        worker_accepted_end_frames_(models_.size(), 0),
        worker_local_end_frames_(models_.size(), 0),
        worker_pcm_mappings_(models_.size()) {
    router_ = std::make_unique<WarmEventRouter>(
        writer, WorkerLanguages(), std::move(primary_language),
        detector_kind_ == WarmPoolDetectorKind::kNativeTest,
        detector_kind_ == WarmPoolDetectorKind::kNativeTest);
  }

  bool Initialize() {
    if (detector_kind_ == WarmPoolDetectorKind::kNativeTest) {
      detector_worker_ = std::make_unique<NativeWorker>(
          library_path_, detector_config_.SerializeAsString(),
          [this](const char* data, int size) {
            router_->OnDetectorEvent(data, size);
          });
    } else {
      ambernet_detector_ = AmberNetLanguageDetector::Create(
          detector_config_.sample_rate(),
          [this](const AmberNetLanguagePrediction& prediction) {
            OnAmberNetPrediction(prediction);
          });
      if (!ambernet_detector_) {
        return false;
      }
    }
    for (size_t index = 0; index < models_.size(); ++index) {
      auto worker_config = detector_config_;
      worker_config.set_language_pack_directory(models_[index].second);
      worker_config.set_enable_lang_id(false);
      worker_config.set_recognition_mode(
          speech::soda::chrome::ExtendedSodaConfigMsg::CAPTION);
      worker_config.set_reset_on_final_result(true);
      worker_config.clear_multilang_config();
      workers_.push_back(std::make_unique<NativeWorker>(
          library_path_, worker_config.SerializeAsString(),
          [this, index](const char* data, int size) {
            OnWorkerEvent(index, data, size);
          }));
    }
    if (detector_worker_) {
      detector_worker_->StartThread();
    }
    for (auto& worker : workers_) {
      worker->StartThread();
    }
    if (detector_worker_ && !detector_worker_->WaitUntilReady()) {
      ShutDown();
      return false;
    }
    for (auto& worker : workers_) {
      if (!worker->WaitUntilReady()) {
        ShutDown();
        return false;
      }
    }
    return true;
  }

  std::vector<std::string> WorkerLanguages() const {
    std::vector<std::string> languages;
    languages.reserve(models_.size());
    for (const auto& [language, path] : models_) {
      languages.push_back(language);
    }
    return languages;
  }

  bool AppendHistory(std::shared_ptr<const std::string> audio) {
    const uint64_t frame_count = audio->size() / sizeof(int16_t);
    if (total_frames_ > std::numeric_limits<uint64_t>::max() - frame_count) {
      return false;
    }
    const uint64_t start_frame = total_frames_;
    total_frames_ += frame_count;
    history_.push_back({std::move(audio), start_frame, total_frames_});
    const uint64_t minimum_frame =
        total_frames_ > maximum_history_frames_
            ? total_frames_ - maximum_history_frames_
            : 0;
    while (!history_.empty() && history_.front().end_frame <= minimum_frame) {
      history_.pop_front();
    }
    if (!history_.empty() && history_.front().start_frame < minimum_frame) {
      PcmHistoryChunk& front = history_.front();
      const size_t discarded_bytes = static_cast<size_t>(
          (minimum_frame - front.start_frame) * sizeof(int16_t));
      front.audio = std::make_shared<const std::string>(
          front.audio->substr(discarded_bytes));
      front.start_frame = minimum_frame;
    }
    return true;
  }

  bool RecordWorkerAudio(size_t worker_index,
                         uint64_t session_start_frame,
                         uint64_t session_end_frame) {
    if (worker_index >= worker_pcm_mappings_.size() ||
        session_start_frame >= session_end_frame) {
      return false;
    }
    const uint64_t frame_count = session_end_frame - session_start_frame;
    if (worker_local_end_frames_[worker_index] >
        std::numeric_limits<uint64_t>::max() - frame_count) {
      return false;
    }
    const uint64_t local_start_frame =
        worker_local_end_frames_[worker_index];
    const uint64_t local_end_frame = local_start_frame + frame_count;
    auto& mappings = worker_pcm_mappings_[worker_index];
    if (!mappings.empty() &&
        mappings.back().local_end_frame == local_start_frame &&
        mappings.back().session_end_frame == session_start_frame) {
      mappings.back().local_end_frame = local_end_frame;
      mappings.back().session_end_frame = session_end_frame;
    } else {
      if (mappings.size() >= kMaximumWorkerPcmMappings) {
        return false;
      }
      mappings.push_back({local_start_frame, local_end_frame,
                          session_start_frame, session_end_frame});
    }
    worker_local_end_frames_[worker_index] = local_end_frame;
    return true;
  }

  std::optional<std::pair<uint64_t, uint64_t>> MapWorkerTiming(
      size_t worker_index,
      uint64_t local_start_frame,
      uint64_t local_end_frame) const {
    if (worker_index >= worker_pcm_mappings_.size() ||
        local_start_frame >= local_end_frame) {
      return std::nullopt;
    }
    const auto& mappings = worker_pcm_mappings_[worker_index];
    std::optional<uint64_t> session_start_frame;
    uint64_t expected_local_frame = local_start_frame;
    uint64_t expected_session_frame = 0;
    for (const WorkerPcmMapping& mapping : mappings) {
      if (mapping.local_end_frame <= expected_local_frame) {
        continue;
      }
      if (mapping.local_start_frame > expected_local_frame) {
        return std::nullopt;
      }
      const uint64_t range_local_end =
          std::min(local_end_frame, mapping.local_end_frame);
      const uint64_t range_session_start =
          mapping.session_start_frame +
          (expected_local_frame - mapping.local_start_frame);
      const uint64_t range_session_end =
          range_session_start + (range_local_end - expected_local_frame);
      if (!session_start_frame.has_value()) {
        session_start_frame = range_session_start;
      } else if (range_session_start != expected_session_frame) {
        return std::nullopt;
      }
      expected_local_frame = range_local_end;
      expected_session_frame = range_session_end;
      if (expected_local_frame == local_end_frame) {
        return std::pair(*session_start_frame, expected_session_frame);
      }
    }
    return std::nullopt;
  }

  std::optional<uint64_t> FramesFromMicroseconds(int64_t microseconds,
                                                  bool round_up) const {
    if (microseconds < 0) {
      return std::nullopt;
    }
    const unsigned __int128 numerator =
        static_cast<uint64_t>(microseconds) *
        static_cast<uint64_t>(detector_config_.sample_rate());
    const unsigned __int128 adjusted =
        round_up ? numerator + 999999 : numerator;
    const unsigned __int128 frames = adjusted / 1000000;
    if (frames > std::numeric_limits<uint64_t>::max()) {
      return std::nullopt;
    }
    return static_cast<uint64_t>(frames);
  }

  int64_t StartMicrosecondsFromFrame(uint64_t frame) const {
    const unsigned __int128 numerator =
        static_cast<unsigned __int128>(frame) * 1000000;
    return static_cast<int64_t>(
        (numerator + detector_config_.sample_rate() - 1) /
        detector_config_.sample_rate());
  }

  int64_t EndMicrosecondsFromFrame(uint64_t frame) const {
    const unsigned __int128 numerator =
        static_cast<unsigned __int128>(frame) * 1000000;
    return static_cast<int64_t>(numerator / detector_config_.sample_rate());
  }

  void OnWorkerEvent(size_t worker_index, const char* data, int size) {
    speech::soda::chrome::SodaResponse response;
    if (!response.ParseFromArray(data, size)) {
      return;
    }
    if (response.soda_type() ==
            speech::soda::chrome::SodaResponse::RECOGNITION &&
        response.has_recognition_result() &&
        response.recognition_result().has_timing_metrics()) {
      std::lock_guard lock(route_lock_);
      auto* timing = response.mutable_recognition_result()->mutable_timing_metrics();
      const std::optional<uint64_t> local_start =
          timing->has_audio_start_time_usec()
              ? FramesFromMicroseconds(timing->audio_start_time_usec(), false)
              : std::nullopt;
      const std::optional<uint64_t> local_end =
          timing->has_event_end_time_usec()
              ? FramesFromMicroseconds(timing->event_end_time_usec(), true)
              : std::nullopt;
      const std::optional<std::pair<uint64_t, uint64_t>> session_range =
          local_start.has_value() && local_end.has_value()
              ? MapWorkerTiming(worker_index, *local_start, *local_end)
              : std::nullopt;
      if (session_range.has_value()) {
        timing->set_audio_start_time_usec(
            StartMicrosecondsFromFrame(session_range->first));
        timing->set_event_end_time_usec(
            EndMicrosecondsFromFrame(session_range->second));
      } else {
        response.mutable_recognition_result()->clear_timing_metrics();
      }
    }
    const std::string serialized = response.SerializeAsString();
    router_->OnWorkerEvent(worker_index, serialized.data(),
                           static_cast<int>(serialized.size()));
  }

  bool ReplayHistory(size_t worker_index, uint64_t start_frame) {
    if (worker_index >= workers_.size()) {
      return false;
    }
    start_frame =
        std::max(start_frame, worker_accepted_end_frames_[worker_index]);
    std::optional<uint64_t> first_replayed_frame;
    std::string replay;
    for (const PcmHistoryChunk& chunk : history_) {
      if (chunk.end_frame <= start_frame) {
        continue;
      }
      const uint64_t first_frame = std::max(start_frame, chunk.start_frame);
      const size_t offset = static_cast<size_t>(
          (first_frame - chunk.start_frame) * sizeof(int16_t));
      if (!first_replayed_frame.has_value()) {
        first_replayed_frame = first_frame;
      }
      replay.append(chunk.audio->data() + offset, chunk.audio->size() - offset);
    }
    if (replay.empty()) {
      worker_accepted_end_frames_[worker_index] =
          std::max(worker_accepted_end_frames_[worker_index], total_frames_);
      return true;
    }
    size_t offset = 0;
    while (offset < replay.size()) {
      size_t chunk_size =
          std::min(kMaximumReplaySubmissionBytes, replay.size() - offset);
      chunk_size -= chunk_size % sizeof(int16_t);
      if (chunk_size == 0 ||
          !workers_[worker_index]->AddAudio(
              std::make_shared<const std::string>(replay.substr(offset,
                                                                chunk_size)))) {
        return false;
      }
      offset += chunk_size;
    }
    if (!first_replayed_frame.has_value() ||
        !RecordWorkerAudio(worker_index, *first_replayed_frame, total_frames_)) {
      return false;
    }
    worker_accepted_end_frames_[worker_index] = total_frames_;
    return true;
  }

  void OnAmberNetPrediction(const AmberNetLanguagePrediction& prediction) {
    std::lock_guard lock(route_lock_);
    const AmberNetRoutingDecision decision = routing_policy_.Observe(prediction);
    if (std::ranges::find(kSupportedClassifierLanguages,
                          prediction.language) ==
        kSupportedClassifierLanguages.end()) {
      return;
    }
    fprintf(stderr,
            "INDEPENDENT_LID_DECISION language=%s status=%d"
            " consecutive=%zu replay_start_frame=%" PRIu64 "\n",
            prediction.language.c_str(), static_cast<int>(decision.status),
            decision.consecutive_predictions, decision.replay_start_frame);
    if (decision.status != AmberNetRoutingDecisionStatus::kApplied) {
      router_->OnIndependentCandidate(prediction);
      return;
    }
    const auto selected =
        std::ranges::find_if(models_, [&decision](const auto& model) {
          return model.first == decision.language;
        });
    if (selected == models_.end()) {
      _exit(1);
    }
    const size_t worker_index =
        static_cast<size_t>(selected - models_.begin());
    if (!router_->BeginIndependentRoute(worker_index) ||
        !ReplayHistory(worker_index, decision.replay_start_frame)) {
      _exit(1);
    }
    router_->CommitIndependentRoute(prediction, decision);
  }

  const WarmPoolDetectorKind detector_kind_;
  const std::string library_path_;
  const speech::soda::chrome::ExtendedSodaConfigMsg detector_config_;
  const std::vector<std::pair<std::string, std::string>> models_;
  const uint64_t maximum_history_frames_;
  AmberNetLanguageRoutingPolicy routing_policy_;
  std::unique_ptr<WarmEventRouter> router_;
  std::unique_ptr<NativeWorker> detector_worker_;
  std::unique_ptr<AmberNetLanguageDetector> ambernet_detector_;
  std::vector<std::unique_ptr<NativeWorker>> workers_;
  std::mutex route_lock_;
  std::deque<PcmHistoryChunk> history_;
  static constexpr size_t kMaximumWorkerPcmMappings = 1024;
  std::vector<uint64_t> worker_accepted_end_frames_;
  std::vector<uint64_t> worker_local_end_frames_;
  std::vector<std::vector<WorkerPcmMapping>> worker_pcm_mappings_;
  uint64_t total_frames_ = 0;
  bool shut_down_ = false;
};

int Probe(const char* library_path) {
  GasrInvoker invoker(library_path, [](const char*, int) {});
  return invoker.valid() ? 0 : 1;
}

int Run(const char* library_path) {
  ResponseWriter writer;
  GasrWireHeader header{};
  if (!ReadAll(STDIN_FILENO, &header, sizeof(header)) ||
      header.type != static_cast<uint32_t>(GasrCommand::kInitialize) ||
      header.size == 0 || header.size > kMaximumGasrConfigBytes) {
    return 1;
  }
  std::string config(header.size, '\0');
  if (!ReadAll(STDIN_FILENO, config.data(), config.size())) {
    return 1;
  }

  const char* ambernet_router_enabled =
      getenv("SPEECH_HARNESS_AMBERNET_LID_ROUTER");
  const bool ambernet_router_requested =
      ambernet_router_enabled && strcmp(ambernet_router_enabled, "1") == 0;

  bool detector_requested = false;
  std::unique_ptr<ShadowLanguageDetector> detector;
  if (!ambernet_router_requested) {
    detector = ShadowLanguageDetector::Create(config, &detector_requested);
  }
  if (detector_requested && !detector) {
    writer.SendInitialized(false);
    return 1;
  }

  const char* ambernet_enabled =
      getenv("SPEECH_HARNESS_AMBERNET_LID_SHADOW");
  const bool ambernet_requested =
      !ambernet_router_requested && ambernet_enabled &&
      strcmp(ambernet_enabled, "1") == 0;
  std::unique_ptr<AmberNetLanguageDetector> ambernet_detector;
  if (ambernet_requested) {
    speech::soda::chrome::ExtendedSodaConfigMsg soda_config;
    if (!soda_config.ParseFromString(config) ||
        soda_config.channel_count() != 1) {
      writer.SendInitialized(false);
      return 1;
    }
    ambernet_detector =
        AmberNetLanguageDetector::Create(soda_config.sample_rate());
    if (!ambernet_detector) {
      writer.SendInitialized(false);
      return 1;
    }
  }

  bool pool_requested = false;
  std::unique_ptr<WarmLanguagePool> pool =
      WarmLanguagePool::Create(library_path, config, &writer, &pool_requested);
  std::unique_ptr<GasrInvoker> invoker;
  bool initialized = pool != nullptr;
  if (!pool_requested) {
    invoker = std::make_unique<GasrInvoker>(
        library_path, [&writer](const char* data, int size) {
          if (!writer.SendEvent(data, size)) {
            _exit(1);
          }
        });
    initialized = invoker->valid() && invoker->Initialize(config);
  }
  if (!writer.SendInitialized(initialized)) {
    return 1;
  }
  if (!initialized) {
    return 1;
  }

  for (;;) {
    header = {};
    if (!ReadAll(STDIN_FILENO, &header, sizeof(header))) {
      break;
    }
    const auto command = static_cast<GasrCommand>(header.type);
    if (command == GasrCommand::kStart && header.size == 0) {
      if (!(pool ? pool->Start() : invoker->Start())) {
        break;
      }
      continue;
    }
    if (command == GasrCommand::kMarkDone && header.size == 0) {
      if (!(pool ? pool->MarkDone() : invoker->MarkDone())) {
        break;
      }
      continue;
    }
    if (command == GasrCommand::kDelete && header.size == 0) {
      if (pool) {
        pool->ShutDown();
      } else {
        invoker->Delete();
      }
      ambernet_detector.reset();
      detector.reset();
      return 0;
    }
    if (command != GasrCommand::kAddAudio || header.size == 0 ||
        header.size > kMaximumGasrAudioBytes) {
      break;
    }
    std::string audio(header.size, '\0');
    if (!ReadAll(STDIN_FILENO, audio.data(), audio.size())) {
      break;
    }
    const bool audio_added =
        pool ? pool->AddAudio(audio.data(), static_cast<int>(audio.size()))
             : invoker->AddAudio(audio.data(), static_cast<int>(audio.size()));
    if (!audio_added ||
        (detector &&
         !detector->AddAudio(audio.data(), static_cast<int>(audio.size()))) ||
        (ambernet_detector &&
         !ambernet_detector->AddAudio(audio.data(),
                                      static_cast<int>(audio.size())))) {
      break;
    }
  }
  if (pool) {
    pool->ShutDown();
  } else {
    invoker->Delete();
  }
  ambernet_detector.reset();
  detector.reset();
  return 1;
}

}
}

int main(int argc, char** argv) {
  if (argc == 3 && strcmp(argv[2], "--probe") == 0) {
    return speech_harness::Probe(argv[1]);
  }
  if (argc != 2) {
    return 2;
  }
  return speech_harness::Run(argv[1]);
}
