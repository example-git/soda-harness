#include "tools/speech_harness/ambernet_language_detector.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

namespace speech_harness {
namespace {

#define TEST_CHECK(condition)                                                \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::cerr << __func__ << ":" << __LINE__ << ": check failed: "       \
                << #condition << std::endl;                                  \
      return false;                                                          \
    }                                                                        \
  } while (false)

bool NativeRateConversionPreservesSamples() {
  const std::array<int16_t, 5> input = {
      std::numeric_limits<int16_t>::min(), -16384, 0, 16384,
      std::numeric_limits<int16_t>::max()};
  const std::vector<float> output =
      ambernet_internal::ResamplePcm(input, 16000);
  TEST_CHECK(output.size() == input.size());
  TEST_CHECK(output[0] == -1.0f);
  TEST_CHECK(output[1] == -0.5f);
  TEST_CHECK(output[2] == 0.0f);
  TEST_CHECK(output[3] == 0.5f);
  TEST_CHECK(std::abs(output[4] - 32767.0f / 32768.0f) < 0.000001f);
  return true;
}

bool DownsamplingAveragesCompleteSourceRanges() {
  const std::array<int16_t, 9> input = {
      3000, 6000, 9000, -3000, -6000, -9000, 12000, 0, -12000};
  const std::vector<float> output =
      ambernet_internal::ResamplePcm(input, 48000);
  TEST_CHECK(output.size() == 3);
  TEST_CHECK(std::abs(output[0] - 6000.0f / 32768.0f) < 0.000001f);
  TEST_CHECK(std::abs(output[1] + 6000.0f / 32768.0f) < 0.000001f);
  TEST_CHECK(std::abs(output[2]) < 0.000001f);
  TEST_CHECK(ambernet_internal::ResamplePcm(input, 8000).empty());
  TEST_CHECK(ambernet_internal::ResamplePcm(input, 192001).empty());
  return true;
}

bool PredictionSelectsTwoFiniteLogits() {
  std::array<float, 107> logits = {};
  logits[20] = 4.0f;
  logits[45] = 2.0f;
  const std::optional<AmberNetLanguagePrediction> prediction =
      ambernet_internal::SelectPrediction(logits);
  TEST_CHECK(prediction.has_value());
  TEST_CHECK(prediction->language_index == 20);
  TEST_CHECK(prediction->second_language_index == 45);
  TEST_CHECK(prediction->language == "en");
  TEST_CHECK(prediction->second_language == "ja");
  TEST_CHECK(prediction->probability > 0.2);
  TEST_CHECK(prediction->probability < 1.0);
  TEST_CHECK(prediction->probability_margin > 0.0);
  TEST_CHECK(prediction->logit_margin == 2.0);
  return true;
}

bool PredictionHandlesTiesDeterministically() {
  const std::array<float, 107> logits = {};
  const std::optional<AmberNetLanguagePrediction> prediction =
      ambernet_internal::SelectPrediction(logits);
  TEST_CHECK(prediction.has_value());
  TEST_CHECK(prediction->language_index == 0);
  TEST_CHECK(prediction->second_language_index == 1);
  TEST_CHECK(std::abs(prediction->probability - 1.0 / 107.0) < 0.000001);
  TEST_CHECK(prediction->probability_margin == 0.0);
  TEST_CHECK(prediction->logit_margin == 0.0);
  return true;
}

bool PredictionRejectsMalformedOutputAtomically() {
  std::array<float, 106> short_logits = {};
  TEST_CHECK(!ambernet_internal::SelectPrediction(short_logits).has_value());

  std::array<float, 107> nan_logits = {};
  nan_logits[3] = std::numeric_limits<float>::quiet_NaN();
  TEST_CHECK(!ambernet_internal::SelectPrediction(nan_logits).has_value());

  std::array<float, 107> infinite_logits = {};
  infinite_logits[4] = std::numeric_limits<float>::infinity();
  TEST_CHECK(!ambernet_internal::SelectPrediction(infinite_logits).has_value());
  return true;
}

AmberNetLanguagePrediction Prediction(std::string language,
                                      double probability,
                                      double probability_margin,
                                      uint64_t window_start_frame) {
  AmberNetLanguagePrediction prediction{};
  prediction.language = std::move(language);
  prediction.probability = probability;
  prediction.probability_margin = probability_margin;
  prediction.window_start_frame = window_start_frame;
  prediction.window_end_frame = window_start_frame + 80000;
  return prediction;
}

bool RoutingPolicyAbstainsOutsideTheApprovedDomain() {
  AmberNetLanguageRoutingPolicy policy({"en", "es", "fr", "ja", "ko"});
  AmberNetRoutingDecision decision =
      policy.Observe(Prediction("mr", 0.99, 0.98, 0));
  TEST_CHECK(decision.status == AmberNetRoutingDecisionStatus::kAbstained);
  TEST_CHECK(!policy.selected_language().has_value());

  decision = policy.Observe(Prediction("ja", 0.64, 0.60, 100));
  TEST_CHECK(decision.status == AmberNetRoutingDecisionStatus::kAbstained);
  decision = policy.Observe(Prediction("ja", 0.90, 0.44, 200));
  TEST_CHECK(decision.status == AmberNetRoutingDecisionStatus::kAbstained);
  TEST_CHECK(!policy.selected_language().has_value());
  return true;
}

bool RoutingPolicySmoothsTheFirstApprovedLanguage() {
  AmberNetLanguageRoutingPolicy policy({"en", "es", "fr", "ja", "ko"});
  AmberNetRoutingDecision decision =
      policy.Observe(Prediction("ja", 0.99, 0.98, 0));
  TEST_CHECK(decision.status == AmberNetRoutingDecisionStatus::kCandidate);
  TEST_CHECK(!policy.selected_language().has_value());
  decision = policy.Observe(Prediction("ja", 0.99, 0.98, 16000));
  TEST_CHECK(decision.status == AmberNetRoutingDecisionStatus::kApplied);
  TEST_CHECK(decision.language == "ja");
  TEST_CHECK(decision.replay_start_frame == 0);
  TEST_CHECK(decision.consecutive_predictions == 2);
  TEST_CHECK(policy.selected_language() == std::optional<std::string>("ja"));
  return true;
}

bool RoutingPolicyDoesNotBridgeMissingWindows() {
  AmberNetLanguageRoutingPolicy policy({"en", "es", "fr", "ja", "ko"});
  TEST_CHECK(policy.Observe(Prediction("en", 0.99, 0.98, 0)).status ==
             AmberNetRoutingDecisionStatus::kCandidate);
  TEST_CHECK(policy.Observe(Prediction("en", 0.99, 0.98, 16000)).status ==
             AmberNetRoutingDecisionStatus::kApplied);
  TEST_CHECK(policy.Observe(Prediction("ja", 0.99, 0.98, 32000)).status ==
             AmberNetRoutingDecisionStatus::kCandidate);
  AmberNetRoutingDecision decision =
      policy.Observe(Prediction("ja", 0.99, 0.98, 64000));
  TEST_CHECK(decision.status == AmberNetRoutingDecisionStatus::kCandidate);
  TEST_CHECK(decision.replay_start_frame == 64000);
  decision = policy.Observe(Prediction("ja", 0.99, 0.98, 80000));
  TEST_CHECK(decision.status == AmberNetRoutingDecisionStatus::kApplied);
  TEST_CHECK(decision.replay_start_frame == 64000);
  return true;
}

bool RoutingPolicyRequiresConsecutivePredictionsForTransitions() {
  AmberNetLanguageRoutingPolicy policy({"en", "es", "fr", "ja", "ko"});
  TEST_CHECK(policy.Observe(Prediction("en", 0.99, 0.98, 0)).status ==
             AmberNetRoutingDecisionStatus::kCandidate);
  TEST_CHECK(policy.Observe(Prediction("en", 0.99, 0.98, 16000)).status ==
             AmberNetRoutingDecisionStatus::kApplied);

  AmberNetRoutingDecision decision =
      policy.Observe(Prediction("ja", 0.99, 0.98, 32000));
  TEST_CHECK(decision.status == AmberNetRoutingDecisionStatus::kCandidate);
  TEST_CHECK(decision.replay_start_frame == 32000);
  TEST_CHECK(decision.consecutive_predictions == 1);
  TEST_CHECK(policy.Observe(Prediction("mr", 0.99, 0.98, 48000)).status ==
             AmberNetRoutingDecisionStatus::kAbstained);

  decision = policy.Observe(Prediction("ja", 0.99, 0.98, 64000));
  TEST_CHECK(decision.status == AmberNetRoutingDecisionStatus::kCandidate);
  decision = policy.Observe(Prediction("ja", 0.99, 0.98, 80000));
  TEST_CHECK(decision.status == AmberNetRoutingDecisionStatus::kApplied);
  TEST_CHECK(decision.replay_start_frame == 64000);
  TEST_CHECK(policy.selected_language() == std::optional<std::string>("ja"));

  decision = policy.Observe(Prediction("es", 0.90, 0.80, 96000));
  TEST_CHECK(decision.status == AmberNetRoutingDecisionStatus::kCandidate);
  decision = policy.Observe(Prediction("es", 0.90, 0.80, 112000));
  TEST_CHECK(decision.status == AmberNetRoutingDecisionStatus::kApplied);
  TEST_CHECK(policy.selected_language() == std::optional<std::string>("es"));
  TEST_CHECK(policy.Observe(Prediction("es", 0.90, 0.80, 128000)).status ==
             AmberNetRoutingDecisionStatus::kUnchanged);
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"NativeRateConversionPreservesSamples",
       &NativeRateConversionPreservesSamples},
      {"DownsamplingAveragesCompleteSourceRanges",
       &DownsamplingAveragesCompleteSourceRanges},
      {"PredictionSelectsTwoFiniteLogits", &PredictionSelectsTwoFiniteLogits},
      {"PredictionHandlesTiesDeterministically",
       &PredictionHandlesTiesDeterministically},
      {"PredictionRejectsMalformedOutputAtomically",
       &PredictionRejectsMalformedOutputAtomically},
      {"RoutingPolicyAbstainsOutsideTheApprovedDomain",
       &RoutingPolicyAbstainsOutsideTheApprovedDomain},
      {"RoutingPolicySmoothsTheFirstApprovedLanguage",
       &RoutingPolicySmoothsTheFirstApprovedLanguage},
      {"RoutingPolicyDoesNotBridgeMissingWindows",
       &RoutingPolicyDoesNotBridgeMissingWindows},
      {"RoutingPolicyRequiresConsecutivePredictionsForTransitions",
       &RoutingPolicyRequiresConsecutivePredictionsForTransitions},
  };
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      return 1;
    }
  }
  std::cout << "Passed " << std::size(tests)
            << " AmberNet detector tests." << std::endl;
  return 0;
}

}
}

int main() {
  return speech_harness::RunTests();
}
