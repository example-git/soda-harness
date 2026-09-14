#include "tools/speech_harness/ambernet_language_detector.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cctype>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <ratio>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <dlfcn.h>

#include "tools/speech_harness/onnxruntime_c_api.h"

namespace speech_harness {
namespace {

constexpr int32_t kModelSampleRate = 16000;
constexpr uint32_t kWindowSeconds = 5;
constexpr uint32_t kHopMilliseconds = 1000;
constexpr int32_t kMaximumSampleRate = 192000;
constexpr size_t kLanguageCount = 107;
constexpr double kMinimumSpeechRms = 0.005;
constexpr double kMinimumRoutingProbability = 0.65;
constexpr double kMinimumRoutingProbabilityMargin = 0.45;
constexpr size_t kRoutingPredictionsBeforeSwitch = 2;
constexpr std::array<std::string_view, kLanguageCount> kLanguages = {
    "ab",  "af", "am", "ar", "as", "az",  "ba", "be", "bg", "bn",
    "bo",  "br", "bs", "ca", "ceb", "cs",  "cy", "da", "de", "el",
    "en",  "eo", "es", "et", "eu", "fa",  "fi", "fo", "fr", "gl",
    "gn",  "gu", "gv", "ha", "haw", "hi",  "hr", "ht", "hu", "hy",
    "ia",  "id", "is", "it", "iw", "ja",  "jw", "ka", "kk", "km",
    "kn",  "ko", "la", "lb", "ln", "lo",  "lt", "lv", "mg", "mi",
    "mk",  "ml", "mn", "mr", "ms", "mt",  "my", "ne", "nl", "nn",
    "no",  "oc", "pa", "pl", "ps", "pt",  "ro", "ru", "sa", "sco",
    "sd",  "si", "sk", "sl", "sn", "so",  "sq", "sr", "su", "sv",
    "sw",  "ta", "te", "tg", "th", "tk",  "tl", "tr", "tt", "uk",
    "ur",  "uz", "vi", "war", "yi", "yo", "zh"};
constexpr std::array<std::string_view, 5> kRoutingLanguages = {
    "en", "es", "fr", "ja", "ko"};

bool IsAbsolutePath(const char* path) {
  return path && path[0] == '/' && path[1] != '\0';
}

std::vector<float> ResamplePcmImpl(std::span<const int16_t> input,
                                   int32_t input_sample_rate) {
  if (input_sample_rate == kModelSampleRate) {
    std::vector<float> output(input.size());
    std::ranges::transform(input, output.begin(), [](int16_t sample) {
      return static_cast<float>(sample) / 32768.0f;
    });
    return output;
  }
  const size_t output_size = static_cast<size_t>(
      (static_cast<uint64_t>(input.size()) * kModelSampleRate) /
      input_sample_rate);
  std::vector<float> output(output_size);
  const double scale = static_cast<double>(input_sample_rate) /
                       static_cast<double>(kModelSampleRate);
  for (size_t output_index = 0; output_index < output_size; ++output_index) {
    const double source_begin = static_cast<double>(output_index) * scale;
    const double source_end = source_begin + scale;
    const size_t first = static_cast<size_t>(source_begin);
    const size_t last = std::min(static_cast<size_t>(std::ceil(source_end)),
                                 input.size());
    double weighted_sum = 0.0;
    double weight_sum = 0.0;
    for (size_t input_index = first; input_index < last; ++input_index) {
      const double weight =
          std::max(0.0, std::min(source_end, input_index + 1.0) -
                            std::max(source_begin,
                                     static_cast<double>(input_index)));
      weighted_sum += static_cast<double>(input[input_index]) * weight;
      weight_sum += weight;
    }
    output[output_index] =
        weight_sum > 0.0
            ? static_cast<float>(weighted_sum / weight_sum / 32768.0)
            : 0.0f;
  }
  return output;
}

std::optional<AmberNetLanguagePrediction> SelectPredictionImpl(
    std::span<const float> logits) {
  if (logits.size() != kLanguageCount ||
      !std::ranges::all_of(logits, [](float value) {
        return std::isfinite(value);
      })) {
    return std::nullopt;
  }
  size_t first = 0;
  size_t second = 1;
  if (logits[second] > logits[first]) {
    std::swap(first, second);
  }
  for (size_t index = 2; index < logits.size(); ++index) {
    if (logits[index] > logits[first]) {
      second = first;
      first = index;
    } else if (logits[index] > logits[second]) {
      second = index;
    }
  }
  const float maximum = logits[first];
  double denominator = 0.0;
  for (float logit : logits) {
    denominator += std::exp(static_cast<double>(logit - maximum));
  }
  if (!std::isfinite(denominator) || denominator <= 0.0) {
    return std::nullopt;
  }
  const double probability = 1.0 / denominator;
  const double second_probability =
      std::exp(static_cast<double>(logits[second] - maximum)) / denominator;
  return AmberNetLanguagePrediction{
      first,
      second,
      probability,
      probability - second_probability,
      static_cast<double>(logits[first] - logits[second]),
      std::string(kLanguages[first]),
      std::string(kLanguages[second])};
}

}

namespace ambernet_internal {

std::vector<float> ResamplePcm(std::span<const int16_t> input,
                               int32_t input_sample_rate) {
  if (input_sample_rate < kModelSampleRate ||
      input_sample_rate > kMaximumSampleRate) {
    return {};
  }
  return ResamplePcmImpl(input, input_sample_rate);
}

std::optional<AmberNetLanguagePrediction> SelectPrediction(
    std::span<const float> logits) {
  return SelectPredictionImpl(logits);
}

}

AmberNetLanguageRoutingPolicy::AmberNetLanguageRoutingPolicy(
    std::vector<std::string> supported_languages)
    : supported_languages_(std::move(supported_languages)) {}

AmberNetLanguageRoutingPolicy::~AmberNetLanguageRoutingPolicy() = default;

AmberNetRoutingDecision AmberNetLanguageRoutingPolicy::Observe(
    const AmberNetLanguagePrediction& prediction) {
  const bool supported =
      std::ranges::find(supported_languages_, prediction.language) !=
      supported_languages_.end();
  if (!supported || prediction.probability < kMinimumRoutingProbability ||
      prediction.probability_margin < kMinimumRoutingProbabilityMargin ||
      prediction.window_start_frame >= prediction.window_end_frame ||
      (prediction.window_end_frame - prediction.window_start_frame) %
              kWindowSeconds !=
          0) {
    ResetCandidate();
    return {AmberNetRoutingDecisionStatus::kAbstained};
  }
  if (selected_language_ == prediction.language) {
    ResetCandidate();
    return {AmberNetRoutingDecisionStatus::kUnchanged, prediction.language};
  }
  const uint64_t expected_hop =
      (prediction.window_end_frame - prediction.window_start_frame) /
      kWindowSeconds;
  const bool consecutive =
      candidate_language_ == prediction.language &&
      candidate_last_start_frame_ <=
          std::numeric_limits<uint64_t>::max() - expected_hop &&
      prediction.window_start_frame == candidate_last_start_frame_ + expected_hop;
  if (!consecutive) {
    candidate_language_ = prediction.language;
    candidate_start_frame_ = prediction.window_start_frame;
    candidate_predictions_ = 1;
  } else if (candidate_predictions_ < kRoutingPredictionsBeforeSwitch) {
    ++candidate_predictions_;
  }
  candidate_last_start_frame_ = prediction.window_start_frame;
  if (candidate_predictions_ < kRoutingPredictionsBeforeSwitch) {
    return {AmberNetRoutingDecisionStatus::kCandidate, prediction.language,
            candidate_start_frame_, candidate_predictions_};
  }
  const uint64_t replay_start_frame = candidate_start_frame_;
  selected_language_ = prediction.language;
  ResetCandidate();
  return {AmberNetRoutingDecisionStatus::kApplied, prediction.language,
          replay_start_frame, kRoutingPredictionsBeforeSwitch};
}

const std::optional<std::string>&
AmberNetLanguageRoutingPolicy::selected_language() const {
  return selected_language_;
}

void AmberNetLanguageRoutingPolicy::ResetCandidate() {
  candidate_language_.clear();
  candidate_start_frame_ = 0;
  candidate_last_start_frame_ = 0;
  candidate_predictions_ = 0;
}

class AmberNetLanguageDetector::Impl {
 public:
  static std::unique_ptr<Impl> Create(
      int32_t sample_rate,
      const char* library_path,
      const char* model_path,
      PredictionCallback prediction_callback) {
    if (sample_rate < kModelSampleRate || sample_rate > kMaximumSampleRate ||
        !IsAbsolutePath(library_path) || !IsAbsolutePath(model_path)) {
      return nullptr;
    }
    auto impl = std::unique_ptr<Impl>(
        new Impl(sample_rate, std::move(prediction_callback)));
    return impl->Initialize(library_path, model_path) ? std::move(impl)
                                                      : nullptr;
  }

  Impl(int32_t sample_rate, PredictionCallback prediction_callback)
      : sample_rate_(sample_rate),
        window_frames_(static_cast<size_t>(sample_rate) * kWindowSeconds),
        hop_frames_((static_cast<uint64_t>(sample_rate) * kHopMilliseconds) /
                    1000),
        next_window_end_frame_(window_frames_),
        prediction_callback_(std::move(prediction_callback)) {
    window_.reserve(window_frames_);
  }

  ~Impl() {
    {
      std::lock_guard lock(lock_);
      stopping_ = true;
      pending_window_.reset();
      work_available_.notify_all();
    }
    if (thread_.joinable()) {
      thread_.join();
    }
    if (api_) {
      api_->ReleaseMemoryInfo(memory_info_);
      api_->ReleaseSession(session_);
      api_->ReleaseEnv(env_);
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
    if (stopping_ ||
        total_frames_ > std::numeric_limits<uint64_t>::max() - frame_count) {
      return false;
    }
    size_t decoded_offset = 0;
    while (decoded_offset < decoded.size()) {
      const uint64_t frames_to_boundary =
          next_window_end_frame_ - total_frames_;
      const size_t append_frames = static_cast<size_t>(std::min<uint64_t>(
          decoded.size() - decoded_offset, frames_to_boundary));
      window_.insert(window_.end(), decoded.begin() + decoded_offset,
                     decoded.begin() + decoded_offset + append_frames);
      decoded_offset += append_frames;
      total_frames_ += append_frames;
      if (window_.size() > window_frames_) {
        window_.erase(window_.begin(),
                      window_.begin() + (window_.size() - window_frames_));
      }
      if (total_frames_ != next_window_end_frame_) {
        continue;
      }
      if (window_.size() == window_frames_) {
        pending_window_ = Window{window_,
                                 next_window_end_frame_ - window_frames_,
                                 next_window_end_frame_};
        work_available_.notify_one();
      }
      if (next_window_end_frame_ >
          std::numeric_limits<uint64_t>::max() - hop_frames_) {
        next_window_end_frame_ = std::numeric_limits<uint64_t>::max();
      } else {
        next_window_end_frame_ += hop_frames_;
      }
    }
    return true;
  }

 private:
  using GetApiBase = const OrtApiBase* (*)();

  struct Window {
    std::vector<int16_t> samples;
    uint64_t start_frame;
    uint64_t end_frame;
  };

  bool Check(OrtStatus* status) {
    if (!status) {
      return true;
    }
    fprintf(stderr, "AMBERNET_LID_ERROR message=%s\n",
            api_ ? api_->GetErrorMessage(status) : "unknown");
    if (api_) {
      api_->ReleaseStatus(status);
    }
    return false;
  }

  bool Initialize(const char* library_path, const char* model_path) {
    library_ = dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
    if (!library_) {
      return false;
    }
    const auto get_api_base =
        reinterpret_cast<GetApiBase>(dlsym(library_, "OrtGetApiBase"));
    if (!get_api_base) {
      return false;
    }
    const OrtApiBase* api_base = get_api_base();
    api_ = api_base ? api_base->GetApi(ORT_API_VERSION) : nullptr;
    if (!api_) {
      return false;
    }

    OrtSessionOptions* options = nullptr;
    bool initialized =
        Check(api_->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "ambernet-lid", &env_)) &&
        Check(api_->CreateSessionOptions(&options)) &&
        Check(api_->SetIntraOpNumThreads(options, 2)) &&
        Check(api_->SetInterOpNumThreads(options, 1)) &&
        Check(api_->SetSessionExecutionMode(options, ORT_SEQUENTIAL)) &&
        Check(api_->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL)) &&
        Check(api_->CreateSession(env_, model_path, options, &session_)) &&
        Check(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault,
                                        &memory_info_));
    if (options) {
      api_->ReleaseSessionOptions(options);
    }
    if (!initialized) {
      return false;
    }
    thread_ = std::thread(&Impl::ThreadMain, this);
    return true;
  }

  bool Run(const Window& window) {
    double mean_square = 0.0;
    for (int16_t sample : window.samples) {
      const double normalized = static_cast<double>(sample) / 32768.0;
      mean_square += normalized * normalized;
    }
    const double rms =
        window.samples.empty()
            ? 0.0
            : std::sqrt(mean_square / static_cast<double>(window.samples.size()));
    if (rms < kMinimumSpeechRms) {
      fprintf(stderr,
              "AMBERNET_LID window_start_frame=%" PRIu64
              " window_end_frame=%" PRIu64 " decision=abstained reason=energy"
              " rms=%.6f\n",
              window.start_frame, window.end_frame, rms);
      return true;
    }

    std::vector<float> samples =
        ambernet_internal::ResamplePcm(window.samples, sample_rate_);
    if (samples.empty() || samples.size() >
                               static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
      return false;
    }
    int64_t audio_length = static_cast<int64_t>(samples.size());
    const std::array<int64_t, 2> audio_shape = {1, audio_length};
    const std::array<int64_t, 1> length_shape = {1};
    OrtValue* audio_value = nullptr;
    OrtValue* length_value = nullptr;
    OrtValue* logits_value = nullptr;
    const char* input_names[] = {"audio", "audio_len"};
    const OrtValue* input_values[2] = {};
    const char* output_names[] = {"logits"};

    bool succeeded = Check(api_->CreateTensorWithDataAsOrtValue(
                         memory_info_, samples.data(),
                         samples.size() * sizeof(float), audio_shape.data(),
                         audio_shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                         &audio_value)) &&
                     Check(api_->CreateTensorWithDataAsOrtValue(
                         memory_info_, &audio_length, sizeof(audio_length),
                         length_shape.data(), length_shape.size(),
                         ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &length_value));
    if (succeeded) {
      input_values[0] = audio_value;
      input_values[1] = length_value;
      succeeded = Check(api_->Run(session_, nullptr, input_names, input_values,
                                  std::size(input_values), output_names,
                                  std::size(output_names), &logits_value));
    }

    OrtTensorTypeAndShapeInfo* logits_info = nullptr;
    size_t dimension_count = 0;
    std::array<int64_t, 2> dimensions = {};
    ONNXTensorElementDataType element_type =
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    void* logits_data = nullptr;
    succeeded = succeeded && logits_value &&
                Check(api_->GetTensorTypeAndShape(logits_value, &logits_info)) &&
                Check(api_->GetTensorElementType(logits_info, &element_type)) &&
                Check(api_->GetDimensionsCount(logits_info, &dimension_count)) &&
                dimension_count == dimensions.size() &&
                Check(api_->GetDimensions(logits_info, dimensions.data(),
                                          dimensions.size())) &&
                dimensions[0] == 1 &&
                dimensions[1] == static_cast<int64_t>(kLanguageCount) &&
                element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                Check(api_->GetTensorMutableData(logits_value, &logits_data)) &&
                logits_data;

    if (succeeded) {
      const auto* logits = static_cast<const float*>(logits_data);
      std::optional<AmberNetLanguagePrediction> prediction =
          ambernet_internal::SelectPrediction(
              std::span(logits, kLanguageCount));
      succeeded = prediction.has_value();
      if (prediction) {
        prediction->window_start_frame = window.start_frame;
        prediction->window_end_frame = window.end_frame;
        const bool routing_supported =
            std::ranges::find(kRoutingLanguages, prediction->language) !=
            kRoutingLanguages.end();
        const double compute_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - inference_started_)
                .count();
        fprintf(stderr,
                "AMBERNET_LID window_start_frame=%" PRIu64
                " window_end_frame=%" PRIu64
                " language=%.*s second_language=%.*s probability=%.6f"
                " probability_margin=%.6f logit_margin=%.6f"
                " routing_supported=%d compute_ms=%.3f\n",
                window.start_frame, window.end_frame,
                static_cast<int>(prediction->language.size()),
                prediction->language.data(),
                static_cast<int>(prediction->second_language.size()),
                prediction->second_language.data(), prediction->probability,
                prediction->probability_margin, prediction->logit_margin,
                routing_supported ? 1 : 0, compute_ms);
        if (prediction_callback_) {
          prediction_callback_(*prediction);
        }
      }
    }

    if (logits_info) {
      api_->ReleaseTensorTypeAndShapeInfo(logits_info);
    }
    if (logits_value) {
      api_->ReleaseValue(logits_value);
    }
    if (length_value) {
      api_->ReleaseValue(length_value);
    }
    if (audio_value) {
      api_->ReleaseValue(audio_value);
    }
    return succeeded;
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
      inference_started_ = std::chrono::steady_clock::now();
      if (!Run(window)) {
        fprintf(stderr,
                "AMBERNET_LID window_start_frame=%" PRIu64
                " window_end_frame=%" PRIu64 " language=invalid\n",
                window.start_frame, window.end_frame);
      }
    }
  }

  const int32_t sample_rate_;
  const size_t window_frames_;
  const uint64_t hop_frames_;
  uint64_t next_window_end_frame_;
  const PredictionCallback prediction_callback_;
  void* library_ = nullptr;
  const OrtApi* api_ = nullptr;
  OrtEnv* env_ = nullptr;
  OrtSession* session_ = nullptr;
  OrtMemoryInfo* memory_info_ = nullptr;
  std::mutex lock_;
  std::condition_variable work_available_;
  std::vector<int16_t> window_;
  std::optional<Window> pending_window_;
  std::thread thread_;
  std::chrono::steady_clock::time_point inference_started_;
  uint64_t total_frames_ = 0;
  bool stopping_ = false;
};

std::unique_ptr<AmberNetLanguageDetector> AmberNetLanguageDetector::Create(
    int32_t sample_rate,
    PredictionCallback prediction_callback) {
  const char* library_path = getenv("SPEECH_HARNESS_AMBERNET_LID_LIBRARY");
  const char* model_path = getenv("SPEECH_HARNESS_AMBERNET_LID_MODEL");
  std::unique_ptr<Impl> impl = Impl::Create(
      sample_rate, library_path, model_path, std::move(prediction_callback));
  return impl ? std::unique_ptr<AmberNetLanguageDetector>(
                    new AmberNetLanguageDetector(std::move(impl)))
              : nullptr;
}

AmberNetLanguageDetector::AmberNetLanguageDetector(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

AmberNetLanguageDetector::~AmberNetLanguageDetector() = default;

bool AmberNetLanguageDetector::AddAudio(const char* audio, int size) {
  return impl_->AddAudio(audio, size);
}

}
