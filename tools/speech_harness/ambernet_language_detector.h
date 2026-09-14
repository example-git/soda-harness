#ifndef TOOLS_SPEECH_HARNESS_AMBERNET_LANGUAGE_DETECTOR_H_
#define TOOLS_SPEECH_HARNESS_AMBERNET_LANGUAGE_DETECTOR_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace speech_harness {

struct AmberNetLanguagePrediction {
  size_t language_index;
  size_t second_language_index;
  double probability;
  double probability_margin;
  double logit_margin;
  std::string language;
  std::string second_language;
  uint64_t window_start_frame = 0;
  uint64_t window_end_frame = 0;
};

enum class AmberNetRoutingDecisionStatus {
  kAbstained,
  kUnchanged,
  kCandidate,
  kApplied,
};

struct AmberNetRoutingDecision {
  AmberNetRoutingDecisionStatus status;
  std::string language;
  uint64_t replay_start_frame = 0;
  size_t consecutive_predictions = 0;
};

class AmberNetLanguageRoutingPolicy {
 public:
  explicit AmberNetLanguageRoutingPolicy(
      std::vector<std::string> supported_languages);
  ~AmberNetLanguageRoutingPolicy();

  AmberNetRoutingDecision Observe(
      const AmberNetLanguagePrediction& prediction);
  const std::optional<std::string>& selected_language() const;

 private:
  void ResetCandidate();

  const std::vector<std::string> supported_languages_;
  std::optional<std::string> selected_language_;
  std::string candidate_language_;
  uint64_t candidate_start_frame_ = 0;
  uint64_t candidate_last_start_frame_ = 0;
  size_t candidate_predictions_ = 0;
};

namespace ambernet_internal {

std::vector<float> ResamplePcm(std::span<const int16_t> input,
                               int32_t input_sample_rate);
std::optional<AmberNetLanguagePrediction> SelectPrediction(
    std::span<const float> logits);

}

class AmberNetLanguageDetector {
 public:
  using PredictionCallback =
      std::function<void(const AmberNetLanguagePrediction&)>;

  static std::unique_ptr<AmberNetLanguageDetector> Create(
      int32_t sample_rate,
      PredictionCallback prediction_callback = {});

  AmberNetLanguageDetector(const AmberNetLanguageDetector&) = delete;
  AmberNetLanguageDetector& operator=(const AmberNetLanguageDetector&) = delete;
  ~AmberNetLanguageDetector();

  bool AddAudio(const char* audio, int size);

 private:
  class Impl;

  explicit AmberNetLanguageDetector(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;
};

}

#endif
