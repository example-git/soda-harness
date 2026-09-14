#include "tools/speech_harness/streaming_event.h"

#include <algorithm>
#include <limits>
#include <type_traits>

#include "base/strings/string_util.h"

namespace speech_harness {
namespace {

bool CheckedAdd(size_t amount, size_t* total) {
  if (amount > std::numeric_limits<size_t>::max() - *total) {
    return false;
  }
  *total += amount;
  return true;
}

template <typename T>
bool CheckedVectorStorage(size_t count, size_t* total) {
  if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
    return false;
  }
  return CheckedAdd(count * sizeof(T), total);
}

size_t CountUnicodeScalars(std::string_view text) {
  return static_cast<size_t>(std::count_if(
      text.begin(), text.end(), [](unsigned char byte) {
        return (byte & 0xc0u) != 0x80u;
      }));
}

TypeValidationResult InvalidEvent(std::string diagnostic) {
  return {TypeValidationStatus::kInvalidArgument, std::move(diagnostic)};
}

}  // namespace

TypeValidationResult ValidateQueueLimits(const QueueLimits& limits) {
  if (limits.max_events == 0 || limits.max_bytes == 0) {
    return {TypeValidationStatus::kInvalidArgument,
            "Queue limits must have positive finite event and byte bounds."};
  }
  return {};
}

TypeValidationResult ValidateRawTextSurfaceOptions(
    const RawTextSurfaceOptions& options) {
  if (options.surface_id == 0) {
    return {TypeValidationStatus::kInvalidArgument,
            "Raw text surface identifier must be nonzero."};
  }
  if (options.max_alternatives == 0) {
    return {TypeValidationStatus::kInvalidArgument,
            "Raw text surface must request at least one alternative."};
  }
  if (options.terminal_error_reserve_bytes == 0 ||
      options.terminal_completion_reserve_bytes == 0) {
    return {TypeValidationStatus::kInvalidArgument,
            "Raw text surface terminal reservations must be positive."};
  }
  return ValidateQueueLimits(options.output_queue);
}

TypeValidationResult ValidateTranslatedCaptionRevision(
    const TranslatedCaptionRevision& revision,
    size_t max_utf8_bytes,
    size_t max_unicode_scalars) {
  if (max_utf8_bytes == 0 || max_unicode_scalars == 0) {
    return InvalidEvent(
        "Translated caption validation limits must be positive.");
  }
  if (revision.translated_segment_id == 0 ||
      revision.translation_generation == 0 ||
      revision.source_caption_event_id == 0 ||
      revision.source_caption_segment_id == 0 ||
      revision.source_caption_revision == 0 ||
      revision.translated_revision == 0) {
    return InvalidEvent(
        "Translated caption identifiers, generations, and revisions must be "
        "nonzero.");
  }
  if (!ValidateLanguageTag(revision.source_language).ok() ||
      !ValidateLanguageTag(revision.target_language).ok()) {
    return InvalidEvent(
        "Translated caption source and target languages must be valid tags.");
  }
  if (revision.text.empty() || !base::IsStringUTF8(revision.text) ||
      revision.text.size() > max_utf8_bytes ||
      CountUnicodeScalars(revision.text) > max_unicode_scalars) {
    return InvalidEvent(
        "Translated caption text must be nonempty bounded valid UTF-8.");
  }
  switch (revision.status) {
    case TranslationStatus::kTranslated:
      break;
    case TranslationStatus::kSourceTextFallback:
      if (!revision.is_final) {
        return InvalidEvent(
            "Source-text fallback is valid only for a final caption revision.");
      }
      break;
    default:
      return InvalidEvent("Translated caption status is invalid.");
  }
  if (revision.audio_start_frame.has_value() !=
      revision.audio_end_frame.has_value()) {
    return InvalidEvent("Translated caption audio timing is incomplete.");
  }
  if (revision.audio_start_frame.has_value() &&
      *revision.audio_start_frame >= *revision.audio_end_frame) {
    return InvalidEvent("Translated caption audio timing is empty or reversed.");
  }
  return {};
}

CanonicalEventKind CanonicalKindForPayload(
    const CanonicalEventPayload& payload) {
  if (std::holds_alternative<SourceEvent>(payload)) {
    return CanonicalEventKind::kSource;
  }
  if (std::holds_alternative<LifecycleEvent>(payload)) {
    return CanonicalEventKind::kLifecycle;
  }
  if (std::holds_alternative<RecognitionUpdate>(payload)) {
    return CanonicalEventKind::kRecognitionUpdate;
  }
  if (std::holds_alternative<CaptionRevision>(payload)) {
    return CanonicalEventKind::kCaptionRevision;
  }
  if (std::holds_alternative<TranslatedCaptionRevision>(payload)) {
    return CanonicalEventKind::kTranslatedCaptionRevision;
  }
  if (std::holds_alternative<LanguageUpdate>(payload)) {
    return CanonicalEventKind::kLanguageUpdate;
  }
  if (std::holds_alternative<ContextUpdateEvent>(payload)) {
    return CanonicalEventKind::kContextUpdate;
  }
  if (std::holds_alternative<NoMatch>(payload)) {
    return CanonicalEventKind::kNoMatch;
  }
  if (std::holds_alternative<SegmentBoundary>(payload)) {
    return CanonicalEventKind::kSegmentBoundary;
  }
  if (std::holds_alternative<StreamingError>(payload)) {
    return CanonicalEventKind::kError;
  }
  return CanonicalEventKind::kCompletion;
}

namespace {

std::optional<size_t> EstimateCanonicalEventBytesImpl(
    const CanonicalEvent& event,
    size_t causal_depth) {
  constexpr size_t kMaximumCausalDepth = 2;
  if (causal_depth > kMaximumCausalDepth) {
    return std::nullopt;
  }
  size_t total = sizeof(CanonicalEvent);
  if (!CheckedVectorStorage<SourceRange>(
          event.envelope.source_ranges.capacity(), &total)) {
    return std::nullopt;
  }

  const bool valid = std::visit(
      [&total](const auto& payload) {
        using Payload = std::decay_t<decltype(payload)>;
        if constexpr (std::is_same_v<Payload, SourceEvent>) {
          if (!CheckedAdd(payload.reason.capacity(), &total)) {
            return false;
          }
        } else if constexpr (std::is_same_v<Payload, RecognitionUpdate>) {
          if (!CheckedVectorStorage<RecognitionHypothesis>(
                  payload.hypotheses.capacity(), &total)) {
            return false;
          }
          for (const RecognitionHypothesis& hypothesis : payload.hypotheses) {
            if (!CheckedAdd(hypothesis.text.capacity(), &total)) {
              return false;
            }
          }
        } else if constexpr (std::is_same_v<Payload, CaptionRevision>) {
          if (!CheckedAdd(payload.text.capacity(), &total) ||
              (payload.language.has_value() &&
               !CheckedAdd(payload.language->capacity(), &total))) {
            return false;
          }
        } else if constexpr (
            std::is_same_v<Payload, TranslatedCaptionRevision>) {
          if (!CheckedAdd(payload.source_language.capacity(), &total) ||
              !CheckedAdd(payload.target_language.capacity(), &total) ||
              !CheckedAdd(payload.text.capacity(), &total)) {
            return false;
          }
        } else if constexpr (std::is_same_v<Payload, LanguageUpdate>) {
          if (!CheckedAdd(payload.language.capacity(), &total)) {
            return false;
          }
        } else if constexpr (std::is_same_v<Payload, ContextUpdateEvent>) {
          if (!CheckedAdd(payload.diagnostic.capacity(), &total)) {
            return false;
          }
        } else if constexpr (std::is_same_v<Payload, StreamingError>) {
          if (!CheckedAdd(payload.diagnostic.capacity(), &total) ||
              !CheckedVectorStorage<SourceRange>(payload.source_ranges.capacity(),
                                                 &total)) {
            return false;
          }
          if (payload.translation_request.has_value() &&
              (!CheckedAdd(payload.translation_request->source_language.capacity(),
                           &total) ||
               !CheckedAdd(payload.translation_request->target_language.capacity(),
                           &total))) {
            return false;
          }
        } else if constexpr (std::is_same_v<Payload, CompletionEvent>) {
          if (!CheckedVectorStorage<SourceRange>(
                  payload.accepted_source_ranges.capacity(), &total) ||
              !CheckedVectorStorage<SourceRange>(
                  payload.discarded_source_ranges.capacity(), &total)) {
            return false;
          }
        }
        return true;
      },
      event.payload);
  if (!valid) {
    return std::nullopt;
  }
  if (event.causal_parent) {
    std::optional<size_t> parent_bytes = EstimateCanonicalEventBytesImpl(
        *event.causal_parent, causal_depth + 1);
    if (!parent_bytes.has_value() || !CheckedAdd(*parent_bytes, &total)) {
      return std::nullopt;
    }
  }
  return total;
}

}  // namespace

std::optional<size_t> EstimateCanonicalEventBytes(
    const CanonicalEvent& event) {
  return EstimateCanonicalEventBytesImpl(event, 0);
}

}  // namespace speech_harness
