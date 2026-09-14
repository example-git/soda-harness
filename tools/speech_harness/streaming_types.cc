#include "tools/speech_harness/streaming_types.h"

#include <cmath>
#include <utility>

#include "base/numerics/checked_math.h"
#include "base/strings/string_util.h"

namespace speech_harness {
namespace {

TypeValidationResult Valid() {
  return {};
}

TypeValidationResult Invalid(std::string diagnostic) {
  return {TypeValidationStatus::kInvalidArgument, std::move(diagnostic)};
}

TypeValidationResult Unsupported(std::string diagnostic) {
  return {TypeValidationStatus::kUnsupported, std::move(diagnostic)};
}

bool IsFiniteConfidence(const std::optional<float>& confidence) {
  return !confidence.has_value() ||
         (std::isfinite(*confidence) && *confidence >= 0.0f &&
          *confidence <= 1.0f);
}

bool IsAsciiAlpha(char value) {
  return (value >= 'A' && value <= 'Z') ||
         (value >= 'a' && value <= 'z');
}

bool IsAsciiDigit(char value) {
  return value >= '0' && value <= '9';
}

bool IsAsciiAlphanumeric(char value) {
  return IsAsciiAlpha(value) || IsAsciiDigit(value);
}

bool IsSubtag(std::string_view subtag,
              size_t minimum_size,
              size_t maximum_size,
              bool (*predicate)(char)) {
  if (subtag.size() < minimum_size || subtag.size() > maximum_size) {
    return false;
  }
  for (char value : subtag) {
    if (!predicate(value)) {
      return false;
    }
  }
  return true;
}

std::string LowerAscii(std::string_view value) {
  std::string lower;
  lower.reserve(value.size());
  for (char character : value) {
    lower.push_back(character >= 'A' && character <= 'Z'
                        ? static_cast<char>(character - 'A' + 'a')
                        : character);
  }
  return lower;
}

bool ContainsString(const std::vector<std::string>& values,
                    std::string_view candidate) {
  for (const std::string& value : values) {
    if (value == candidate) {
      return true;
    }
  }
  return false;
}

bool IsValidSourceRange(const SourceRange& range) {
  if (range.first_epoch_frame >= range.end_epoch_frame ||
      range.first_session_frame >= range.end_session_frame ||
      range.end_epoch_frame - range.first_epoch_frame !=
          range.end_session_frame - range.first_session_frame) {
    return false;
  }
  if (range.capture_start_ns.has_value() != range.capture_end_ns.has_value() ||
      (!range.capture_start_ns.has_value() &&
       range.capture_uncertainty_ns.has_value())) {
    return false;
  }
  return !range.capture_start_ns.has_value() ||
         *range.capture_start_ns < *range.capture_end_ns;
}

bool AreOrderedSourceRanges(const std::vector<SourceRange>& ranges) {
  std::optional<SessionFrameIndex> previous_end;
  for (const SourceRange& range : ranges) {
    if (!IsValidSourceRange(range) ||
        (previous_end.has_value() &&
         range.first_session_frame < *previous_end)) {
      return false;
    }
    previous_end = range.end_session_frame;
  }
  return true;
}

}  // namespace

TypeValidationResult ValidatePcmDescriptorStructure(
    const PcmStreamDescriptor& descriptor) {
  switch (descriptor.sample_format) {
    case PcmSampleFormat::kUnknown:
      return Invalid("PCM sample format is unknown.");
    case PcmSampleFormat::kS16Le:
      break;
    default:
      return Invalid("PCM sample format enum is invalid.");
  }
  if (descriptor.sample_rate_hz == 0 ||
      descriptor.sample_rate_hz > kMaxPcmSampleRateHz) {
    return Invalid("PCM sample rate is outside the structural safety limit.");
  }
  if (descriptor.channel_count == 0 ||
      descriptor.channel_count > kMaxPcmChannelCount) {
    return Invalid("PCM channel count is outside the structural safety limit.");
  }
  switch (descriptor.channel_layout) {
    case PcmChannelLayout::kUnknown:
      return Invalid("PCM channel layout is unknown.");
    case PcmChannelLayout::kMono:
      if (descriptor.channel_count != 1) {
        return Invalid("Mono PCM must have exactly one channel.");
      }
      break;
    case PcmChannelLayout::kStereo:
      if (descriptor.channel_count != 2) {
        return Invalid("Stereo PCM must have exactly two channels.");
      }
      break;
    default:
      return Invalid("PCM channel layout enum is invalid.");
  }
  return Valid();
}

TypeValidationResult ValidateV1PcmCapabilities(
    const PcmStreamDescriptor& descriptor) {
  TypeValidationResult structure = ValidatePcmDescriptorStructure(descriptor);
  if (!structure.ok()) {
    return structure;
  }
  if (descriptor.sample_format != PcmSampleFormat::kS16Le) {
    return Unsupported("PCM sample format is not supported by version 1.");
  }
  if (descriptor.channel_layout != PcmChannelLayout::kMono ||
      descriptor.channel_count != 1) {
    return Unsupported("Only mono PCM is supported by version 1.");
  }
  return Valid();
}

TypeValidationResult ValidateSourceEpochTiming(
    const SourceEpochTiming& timing) {
  if (!timing.capture_clock.has_value()) {
    if (timing.external_clock_id.has_value() ||
        timing.clock_correlation.has_value() ||
        timing.timestamp_jitter_tolerance_ns.has_value()) {
      return Invalid("Untimestamped source epoch has capture-clock metadata.");
    }
    return Valid();
  }
  if (!timing.timestamp_jitter_tolerance_ns.has_value()) {
    return Invalid("Timestamped source epoch has no jitter tolerance.");
  }
  switch (*timing.capture_clock) {
    case CaptureClockKind::kProcessMonotonic:
      if (timing.external_clock_id.has_value() ||
          timing.clock_correlation.has_value()) {
        return Invalid(
            "Process-monotonic source epoch has external clock metadata.");
      }
      break;
    case CaptureClockKind::kExternalMonotonic:
      if (!timing.external_clock_id.has_value() ||
          timing.external_clock_id->empty()) {
        return Invalid("External source clock has no stable identifier.");
      }
      break;
    default:
      return Invalid("Capture clock enum is invalid.");
  }
  return Valid();
}

TypeValidationResult ValidatePcmAudioFrame(
    const PcmStreamDescriptor& descriptor,
    const SourceEpochTiming& timing,
    const PcmAudioFrame& frame) {
  TypeValidationResult descriptor_result =
      ValidatePcmDescriptorStructure(descriptor);
  if (!descriptor_result.ok()) {
    return descriptor_result;
  }
  TypeValidationResult timing_result = ValidateSourceEpochTiming(timing);
  if (!timing_result.ok()) {
    return timing_result;
  }
  if (frame.frame_count == 0) {
    return Invalid("PCM submission contains zero frames.");
  }

  base::CheckedNumeric<size_t> expected_samples(frame.frame_count);
  expected_samples *= descriptor.channel_count;
  if (!expected_samples.IsValid() || !frame.samples ||
      frame.samples->size() != expected_samples.ValueOrDefault(0)) {
    return Invalid("PCM sample count does not match frame and channel counts.");
  }
  if (frame.capture_time_ns.has_value() != timing.capture_clock.has_value()) {
    return Invalid(
        "PCM capture timestamp presence does not match the source epoch.");
  }
  return Valid();
}

TypeValidationResult ValidateRecognitionContext(
    const RecognitionContext& context) {
  for (const RecognitionPhrase& phrase : context.phrases) {
    if (phrase.text.empty() || !base::IsStringUTF8(phrase.text)) {
      return Invalid("Recognition phrase must be nonempty valid UTF-8.");
    }
    if (!std::isfinite(phrase.boost) || phrase.boost < 0.0f) {
      return Invalid("Recognition phrase boost must be finite and nonnegative.");
    }
  }
  return Valid();
}

TypeValidationResult ValidateLanguageTag(std::string_view language) {
  if (language.empty() || language.size() > 255) {
    return Invalid("Language tag must contain between 1 and 255 bytes.");
  }

  std::vector<std::string_view> subtags;
  size_t start = 0;
  while (start <= language.size()) {
    const size_t separator = language.find('-', start);
    const size_t end = separator == std::string_view::npos
                           ? language.size()
                           : separator;
    if (end == start) {
      return Invalid("Language tag contains an empty subtag.");
    }
    subtags.push_back(language.substr(start, end - start));
    if (separator == std::string_view::npos) {
      break;
    }
    start = separator + 1;
  }

  const std::string lower_language = LowerAscii(language);
  constexpr std::string_view kGrandfatheredTags[] = {
      "art-lojban", "cel-gaulish", "en-gb-oed", "i-ami",      "i-bnn",
      "i-default",  "i-enochian",  "i-hak",     "i-klingon", "i-lux",
      "i-mingo",    "i-navajo",    "i-pwn",     "i-tao",     "i-tay",
      "i-tsu",      "no-bok",      "no-nyn",    "sgn-be-fr", "sgn-be-nl",
      "sgn-ch-de",  "zh-guoyu",    "zh-hakka",  "zh-min",    "zh-min-nan",
      "zh-xiang"};
  for (std::string_view grandfathered : kGrandfatheredTags) {
    if (lower_language == grandfathered) {
      return Valid();
    }
  }

  size_t index = 0;
  if (LowerAscii(subtags[0]) == "x") {
    if (subtags.size() == 1) {
      return Invalid("Private-use language tag has no private subtag.");
    }
    for (index = 1; index < subtags.size(); ++index) {
      if (!IsSubtag(subtags[index], 1, 8, &IsAsciiAlphanumeric)) {
        return Invalid("Private-use language subtag is invalid.");
      }
    }
    return Valid();
  }

  const size_t language_size = subtags[0].size();
  if (!IsSubtag(subtags[0], 2, 8, &IsAsciiAlpha)) {
    return Invalid("Primary language subtag is invalid.");
  }
  ++index;
  if (language_size >= 2 && language_size <= 3) {
    size_t extlang_count = 0;
    while (index < subtags.size() && extlang_count < 3 &&
           IsSubtag(subtags[index], 3, 3, &IsAsciiAlpha)) {
      ++index;
      ++extlang_count;
    }
  } else if (language_size == 4 ||
             (language_size >= 5 && language_size <= 8)) {
    // Four-letter reserved and five-to-eight-letter registered language
    // subtags have no extlang sequence.
  } else {
    return Invalid("Primary language subtag length is invalid.");
  }

  if (index < subtags.size() &&
      IsSubtag(subtags[index], 4, 4, &IsAsciiAlpha)) {
    ++index;
  }
  if (index < subtags.size() &&
      (IsSubtag(subtags[index], 2, 2, &IsAsciiAlpha) ||
       IsSubtag(subtags[index], 3, 3, &IsAsciiDigit))) {
    ++index;
  }

  std::vector<std::string> variants;
  while (index < subtags.size()) {
    const std::string_view subtag = subtags[index];
    const bool valid_variant =
        IsSubtag(subtag, 5, 8, &IsAsciiAlphanumeric) ||
        (subtag.size() == 4 && IsAsciiDigit(subtag[0]) &&
         IsSubtag(subtag.substr(1), 3, 3, &IsAsciiAlphanumeric));
    if (!valid_variant) {
      break;
    }
    std::string lower_variant = LowerAscii(subtag);
    if (ContainsString(variants, lower_variant)) {
      return Invalid("Language tag repeats a variant subtag.");
    }
    variants.push_back(std::move(lower_variant));
    ++index;
  }

  std::vector<std::string> extension_singletons;
  while (index < subtags.size() && subtags[index].size() == 1 &&
         IsAsciiAlphanumeric(subtags[index][0]) &&
         LowerAscii(subtags[index]) != "x") {
    std::string singleton = LowerAscii(subtags[index]);
    if (ContainsString(extension_singletons, singleton)) {
      return Invalid("Language tag repeats an extension singleton.");
    }
    extension_singletons.push_back(std::move(singleton));
    ++index;
    const size_t extension_start = index;
    while (index < subtags.size() &&
           IsSubtag(subtags[index], 2, 8, &IsAsciiAlphanumeric)) {
      ++index;
    }
    if (index == extension_start) {
      return Invalid("Language extension has no extension subtag.");
    }
  }

  if (index < subtags.size() && LowerAscii(subtags[index]) == "x") {
    ++index;
    const size_t private_start = index;
    while (index < subtags.size() &&
           IsSubtag(subtags[index], 1, 8, &IsAsciiAlphanumeric)) {
      ++index;
    }
    if (index == private_start) {
      return Invalid("Language tag private-use suffix is empty.");
    }
  }
  if (index != subtags.size()) {
    return Invalid("Language tag contains an invalid or misplaced subtag.");
  }
  return Valid();
}

bool BackendResultHasNoHypothesis(
    const BackendRecognitionResult& result) {
  return result.hypotheses.empty() || result.hypotheses.front().text.empty();
}

TypeValidationResult ValidateBackendRecognitionResult(
    const BackendRecognitionResult& result) {
  const bool no_hypothesis = BackendResultHasNoHypothesis(result);
  for (size_t index = 0; index < result.hypotheses.size(); ++index) {
    const RecognitionHypothesis& hypothesis = result.hypotheses[index];
    const bool permitted_empty_top = no_hypothesis && index == 0;
    if ((!permitted_empty_top && hypothesis.text.empty()) ||
        !base::IsStringUTF8(hypothesis.text)) {
      return Invalid(
          "Recognition hypothesis must contain valid UTF-8 and only the top "
          "no-hypothesis marker may be empty.");
    }
    if (!IsFiniteConfidence(hypothesis.confidence)) {
      return Invalid("Recognition confidence is outside [0, 1].");
    }
  }
  if (result.audio_start_frame.has_value() !=
      result.audio_end_frame.has_value()) {
    return Invalid("Recognition audio range is incomplete.");
  }
  if (result.audio_start_frame.has_value() &&
      *result.audio_start_frame >= *result.audio_end_frame) {
    return Invalid("Recognition audio range is empty or reversed.");
  }
  switch (result.endpoint_reason) {
    case BackendEndpointReason::kNone:
    case BackendEndpointReason::kExplicitEndOfAudio:
    case BackendEndpointReason::kSingleUtteranceFinal:
    case BackendEndpointReason::kSingleUtteranceNoMatch:
      break;
    default:
      return Invalid("Recognition endpoint reason enum is invalid.");
  }
  if (result.stream_terminal ==
          (result.endpoint_reason == BackendEndpointReason::kNone) ||
      (result.stream_terminal && !result.is_final)) {
    return Invalid("Terminal result and endpoint reason are inconsistent.");
  }
  if (!AreOrderedSourceRanges(result.source_ranges)) {
    return Invalid("Recognition source ranges are invalid or unordered.");
  }
  return Valid();
}

TypeValidationResult ValidateBackendResultCallback(
    const std::vector<BackendRecognitionResult>& results) {
  if (results.empty()) {
    return Invalid("Backend result callback is empty.");
  }
  bool provisional_seen = false;
  std::optional<SessionFrameIndex> prior_end;
  for (const BackendRecognitionResult& result : results) {
    TypeValidationResult validation = ValidateBackendRecognitionResult(result);
    if (!validation.ok()) {
      return validation;
    }
    if (!result.is_final) {
      if (provisional_seen) {
        return Invalid("Backend callback has multiple provisional results.");
      }
      provisional_seen = true;
    } else if (provisional_seen) {
      return Invalid("Backend callback has a final after a provisional result.");
    }
    if (result.audio_start_frame.has_value()) {
      if (prior_end.has_value() && *result.audio_start_frame < *prior_end) {
        return Invalid("Backend callback result timing overlaps or regresses.");
      }
      prior_end = result.audio_end_frame;
    }
  }
  return Valid();
}

TypeValidationResult ValidateBackendNoMatch(
    const BackendNoMatchEvent& no_match) {
  switch (no_match.reason) {
    case BackendNoMatchReason::kNoHypothesis:
    case BackendNoMatchReason::kBackendNoMatch:
      break;
    default:
      return Invalid("No-match reason enum is invalid.");
  }
  if (no_match.audio_start_frame.has_value() !=
      no_match.audio_end_frame.has_value()) {
    return Invalid("No-match audio range is incomplete.");
  }
  if (no_match.audio_start_frame.has_value() &&
      *no_match.audio_start_frame >= *no_match.audio_end_frame) {
    return Invalid("No-match audio range is empty or reversed.");
  }
  if (!AreOrderedSourceRanges(no_match.source_ranges)) {
    return Invalid("No-match source ranges are invalid or unordered.");
  }
  return Valid();
}

TypeValidationResult ValidateBackendLanguageUpdate(
    const BackendLanguageUpdate& update) {
  TypeValidationResult language_validation =
      ValidateLanguageTag(update.language);
  if (!language_validation.ok()) {
    return language_validation;
  }
  if (!IsFiniteConfidence(update.confidence)) {
    return Invalid("Language confidence is outside [0, 1].");
  }
  if (update.confidence_level.has_value()) {
    switch (*update.confidence_level) {
      case LanguageConfidenceLevel::kUnknown:
      case LanguageConfidenceLevel::kLow:
      case LanguageConfidenceLevel::kMedium:
      case LanguageConfidenceLevel::kHigh:
        break;
      default:
        return Invalid("Language confidence-level enum is invalid.");
    }
  }
  switch (update.application_status) {
    case LanguageApplicationStatus::kNotRequested:
    case LanguageApplicationStatus::kApplied:
    case LanguageApplicationStatus::kRejected:
    case LanguageApplicationStatus::kUnavailable:
      break;
    default:
      return Invalid("Language application-status enum is invalid.");
  }
  return Valid();
}

}  // namespace speech_harness
