#include "tools/speech_harness/network_web_speech_result_composer.h"

#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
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

BackendRecognitionResult Result(bool is_final,
                                std::string text,
                                std::optional<float> confidence) {
  BackendRecognitionResult result;
  result.is_final = is_final;
  result.hypotheses.push_back({std::move(text), confidence});
  return result;
}

SourceRange Range(uint64_t first_frame, uint64_t end_frame) {
  SourceRange range;
  range.source_epoch = 1;
  range.first_epoch_frame = first_frame;
  range.end_epoch_frame = end_frame;
  range.first_session_frame = first_frame;
  range.end_session_frame = end_frame;
  return range;
}

bool StablePrefixAndUnstableTailBecomeOneReplacement() {
  std::vector<BackendRecognitionResult> composed;
  TEST_CHECK(ComposeNetworkWebSpeechEventResults(
                 {Result(false, "in the best", 0.9f),
                  Result(false, " food in the world", 0.01f)},
                 1, &composed)
                 .ok());
  TEST_CHECK(composed.size() == 1);
  TEST_CHECK(!composed[0].is_final);
  TEST_CHECK(composed[0].hypotheses.size() == 1);
  TEST_CHECK(composed[0].hypotheses[0].text ==
             "in the best food in the world");
  TEST_CHECK(!composed[0].hypotheses[0].confidence.has_value());
  return true;
}

bool ChunkBoundariesPreserveVerbatimTextAndUnicode() {
  std::vector<BackendRecognitionResult> composed;
  TEST_CHECK(ComposeNetworkWebSpeechEventResults(
                 {Result(false, "  Hello  ", 0.8f),
                  Result(false, ", world ", 0.7f),
                  Result(false, "(again)", 0.6f),
                  Result(false, "你", 0.5f), Result(false, "好", 0.4f)},
                 1, &composed)
                 .ok());
  TEST_CHECK(composed.size() == 1);
  TEST_CHECK(composed[0].hypotheses[0].text ==
             "  Hello  , world (again)你好");
  return true;
}

bool FinalIsStablePartitionedBeforeComposedProvisionals() {
  BackendRecognitionResult final = Result(true, "First.", 0.95f);
  std::vector<BackendRecognitionResult> composed;
  TEST_CHECK(ComposeNetworkWebSpeechEventResults(
                 {Result(false, "new", 0.5f), std::move(final),
                  Result(false, " thought", 0.4f)},
                 1, &composed)
                 .ok());
  TEST_CHECK(composed.size() == 2);
  TEST_CHECK(composed[0].is_final);
  TEST_CHECK(composed[0].hypotheses[0].text == "First.");
  TEST_CHECK(!composed[1].is_final);
  TEST_CHECK(composed[1].hypotheses[0].text == "new thought");
  return true;
}

bool MultiChunkCompositionDoesNotInventNBestOrConfidence() {
  BackendRecognitionResult prefix;
  prefix.hypotheses = {{"their", 0.8f}, {"there", 0.7f}};
  BackendRecognitionResult tail;
  tail.hypotheses = {{" food", 0.6f}, {" mood", 0.5f}};
  std::vector<BackendRecognitionResult> composed;
  TEST_CHECK(ComposeNetworkWebSpeechEventResults(
                 {std::move(prefix), std::move(tail)}, 2, &composed)
                 .ok());
  TEST_CHECK(composed.size() == 1);
  TEST_CHECK(composed[0].hypotheses.size() == 1);
  TEST_CHECK(composed[0].hypotheses[0].text == "their food");
  TEST_CHECK(!composed[0].hypotheses[0].confidence.has_value());
  return true;
}

bool SingleProvisionalPreservesBackendNBestAndConfidence() {
  BackendRecognitionResult result;
  result.hypotheses = {{"their food", 0.8f}, {"there food", 0.7f}};
  std::vector<BackendRecognitionResult> composed;
  TEST_CHECK(ComposeNetworkWebSpeechEventResults({std::move(result)}, 2,
                                                  &composed)
                 .ok());
  TEST_CHECK(composed.size() == 1);
  TEST_CHECK(composed[0].hypotheses.size() == 2);
  TEST_CHECK(composed[0].hypotheses[0].text == "their food");
  TEST_CHECK(composed[0].hypotheses[0].confidence == 0.8f);
  TEST_CHECK(composed[0].hypotheses[1].text == "there food");
  TEST_CHECK(composed[0].hypotheses[1].confidence == 0.7f);
  return true;
}

bool TimingAndSourceAttributionRemainOrdered() {
  BackendRecognitionResult prefix = Result(false, "ordered", std::nullopt);
  prefix.audio_start_frame = 0;
  prefix.audio_end_frame = 2;
  prefix.source_ranges.push_back(Range(0, 2));
  BackendRecognitionResult tail = Result(false, "ranges", std::nullopt);
  tail.audio_start_frame = 2;
  tail.audio_end_frame = 4;
  tail.source_ranges.push_back(Range(2, 4));
  std::vector<BackendRecognitionResult> composed;
  TEST_CHECK(ComposeNetworkWebSpeechEventResults(
                 {std::move(prefix), std::move(tail)}, 1, &composed)
                 .ok());
  TEST_CHECK(composed[0].audio_start_frame == 0);
  TEST_CHECK(composed[0].audio_end_frame == 4);
  TEST_CHECK(composed[0].source_ranges.size() == 2);

  BackendRecognitionResult first = Result(false, "first", std::nullopt);
  first.audio_start_frame = 0;
  first.audio_end_frame = 2;
  first.source_ranges.push_back(Range(0, 2));
  BackendRecognitionResult overlap = Result(false, "overlap", std::nullopt);
  overlap.audio_start_frame = 1;
  overlap.audio_end_frame = 3;
  overlap.source_ranges.push_back(Range(1, 3));
  composed = {Result(true, "unchanged", 1.0f)};
  TEST_CHECK(!ComposeNetworkWebSpeechEventResults(
                  {std::move(first), std::move(overlap)}, 1, &composed)
                  .ok());
  TEST_CHECK(composed.size() == 1);
  TEST_CHECK(composed[0].hypotheses[0].text == "unchanged");
  return true;
}

bool ProtocolInvalidNetworkShapesAreRejectedAtomically() {
  std::vector<BackendRecognitionResult> composed = {
      Result(true, "unchanged", 1.0f)};
  TEST_CHECK(!ComposeNetworkWebSpeechEventResults(
                  {Result(true, "first", 1.0f),
                   Result(true, "second", 1.0f)},
                  1, &composed)
                  .ok());
  TEST_CHECK(composed.size() == 1);
  TEST_CHECK(composed[0].hypotheses[0].text == "unchanged");

  BackendRecognitionResult terminal = Result(true, "terminal", 1.0f);
  terminal.stream_terminal = true;
  terminal.endpoint_reason = BackendEndpointReason::kExplicitEndOfAudio;
  TEST_CHECK(!ComposeNetworkWebSpeechEventResults({std::move(terminal)}, 1,
                                                   &composed)
                  .ok());
  TEST_CHECK(composed.size() == 1);
  return true;
}

bool InvalidCompositionIsAtomic() {
  std::vector<BackendRecognitionResult> composed = {
      Result(true, "unchanged", 1.0f)};
  BackendRecognitionResult empty;
  TEST_CHECK(!ComposeNetworkWebSpeechEventResults(
                  {Result(false, "valid", 0.9f), std::move(empty)}, 1,
                  &composed)
                  .ok());
  TEST_CHECK(composed.size() == 1);
  TEST_CHECK(composed[0].hypotheses[0].text == "unchanged");
  TEST_CHECK(!ComposeNetworkWebSpeechEventResults({}, 1, &composed).ok());
  TEST_CHECK(!ComposeNetworkWebSpeechEventResults({}, 0, &composed).ok());
  TEST_CHECK(composed.size() == 1);
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"StablePrefixAndUnstableTailBecomeOneReplacement",
       &StablePrefixAndUnstableTailBecomeOneReplacement},
      {"ChunkBoundariesPreserveVerbatimTextAndUnicode",
       &ChunkBoundariesPreserveVerbatimTextAndUnicode},
      {"FinalIsStablePartitionedBeforeComposedProvisionals",
       &FinalIsStablePartitionedBeforeComposedProvisionals},
      {"MultiChunkCompositionDoesNotInventNBestOrConfidence",
       &MultiChunkCompositionDoesNotInventNBestOrConfidence},
      {"SingleProvisionalPreservesBackendNBestAndConfidence",
       &SingleProvisionalPreservesBackendNBestAndConfidence},
      {"TimingAndSourceAttributionRemainOrdered",
       &TimingAndSourceAttributionRemainOrdered},
      {"ProtocolInvalidNetworkShapesAreRejectedAtomically",
       &ProtocolInvalidNetworkShapesAreRejectedAtomically},
      {"InvalidCompositionIsAtomic", &InvalidCompositionIsAtomic},
  };
  int failures = 0;
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      ++failures;
    }
  }
  if (failures == 0) {
    std::cout << "Passed " << std::size(tests)
              << " network Web Speech result composer tests." << std::endl;
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace
}  // namespace speech_harness

int main() {
  return speech_harness::RunTests();
}
