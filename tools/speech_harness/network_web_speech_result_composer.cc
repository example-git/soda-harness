#include "tools/speech_harness/network_web_speech_result_composer.h"

#include <algorithm>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace speech_harness {
namespace {

TypeValidationResult Invalid(std::string diagnostic) {
  return {TypeValidationStatus::kInvalidArgument, std::move(diagnostic)};
}

}  // namespace

TypeValidationResult ComposeNetworkWebSpeechEventResults(
    std::vector<BackendRecognitionResult> event_results,
    uint32_t max_alternatives,
    std::vector<BackendRecognitionResult>* composed_results) {
  if (!composed_results) {
    return Invalid("Network Web Speech result destination is null.");
  }
  if (max_alternatives == 0) {
    return Invalid("Network Web Speech result composition requires at least "
                   "one alternative.");
  }
  if (event_results.empty()) {
    return Invalid("Network Web Speech result composition received no results.");
  }

  size_t final_count = 0;
  for (const BackendRecognitionResult& result : event_results) {
    TypeValidationResult validation = ValidateBackendRecognitionResult(result);
    if (!validation.ok()) {
      return validation;
    }
    if (result.stream_terminal) {
      return Invalid("A network Web Speech result cannot terminate the shared "
                     "recognition stream.");
    }
    if (result.is_final && ++final_count > 1) {
      return Invalid("A network Web Speech event contains more than one newly "
                     "settled final result.");
    }
  }

  // Blink stable-partitions each network event into its newly settled final
  // result followed by provisional results. Preserve that Web Speech ordering
  // even if the wire event interleaves the two classes.
  std::vector<BackendRecognitionResult> finals;
  std::vector<BackendRecognitionResult> provisional;
  finals.reserve(final_count);
  provisional.reserve(event_results.size() - final_count);
  for (BackendRecognitionResult& result : event_results) {
    if (result.hypotheses.size() > max_alternatives) {
      result.hypotheses.resize(max_alternatives);
    }
    if (result.is_final) {
      finals.push_back(std::move(result));
    } else {
      provisional.push_back(std::move(result));
    }
  }

  std::vector<BackendRecognitionResult> output;
  output.reserve(finals.size() + std::min<size_t>(provisional.size(), 1));
  for (BackendRecognitionResult& result : finals) {
    output.push_back(std::move(result));
  }
  if (provisional.empty()) {
    *composed_results = std::move(output);
    return {};
  }
  if (provisional.size() == 1) {
    output.push_back(std::move(provisional.front()));
    *composed_results = std::move(output);
    return {};
  }

  // Alternative ranks belong to their individual result chunks and have no
  // cross-chunk identity. Composing equal ranks would fabricate hypotheses, so
  // a multi-chunk provisional tail exposes only the backend's top path. The
  // protocol's transcript chunks already carry their exact boundary spacing;
  // preserve those bytes rather than inventing language-specific separators.
  BackendRecognitionResult composed;
  composed.is_final = false;
  composed.hypotheses.resize(1);
  for (const BackendRecognitionResult& chunk : provisional) {
    if (chunk.hypotheses.empty() || chunk.hypotheses.front().text.empty()) {
      return Invalid("A provisional network result chunk has no hypothesis.");
    }
    composed.hypotheses.front().text.append(chunk.hypotheses.front().text);
  }
  if (composed.hypotheses.front().text.empty()) {
    return Invalid("Composed network transcript is empty.");
  }

  const bool complete_audio_timing = std::ranges::all_of(
      provisional, [](const BackendRecognitionResult& chunk) {
        return chunk.audio_start_frame.has_value() &&
               chunk.audio_end_frame.has_value();
      });
  if (complete_audio_timing) {
    std::optional<SessionFrameIndex> prior_end;
    for (const BackendRecognitionResult& chunk : provisional) {
      if (prior_end.has_value() &&
          *chunk.audio_start_frame < *prior_end) {
        return Invalid("Network provisional result timing overlaps or "
                       "regresses across chunks.");
      }
      prior_end = chunk.audio_end_frame;
    }
    composed.audio_start_frame = provisional.front().audio_start_frame;
    composed.audio_end_frame = provisional.back().audio_end_frame;
  }

  for (BackendRecognitionResult& chunk : provisional) {
    composed.source_ranges.insert(
        composed.source_ranges.end(),
        std::make_move_iterator(chunk.source_ranges.begin()),
        std::make_move_iterator(chunk.source_ranges.end()));
  }
  TypeValidationResult composed_validation =
      ValidateBackendRecognitionResult(composed);
  if (!composed_validation.ok()) {
    return composed_validation;
  }

  output.push_back(std::move(composed));
  *composed_results = std::move(output);
  return {};
}

}  // namespace speech_harness
