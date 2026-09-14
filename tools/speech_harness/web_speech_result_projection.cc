#include "tools/speech_harness/web_speech_result_projection.h"

#include <algorithm>
#include <optional>
#include <utility>

#include "base/numerics/checked_math.h"

namespace speech_harness {
namespace {

constexpr size_t kSharedAllocationOverhead = 4 * sizeof(void*);

TypeValidationResult ValidateLimits(const WebSpeechProjectionLimits& limits) {
  if (limits.max_results == 0 || limits.max_retained_bytes == 0) {
    return {TypeValidationStatus::kInvalidArgument,
            "Web Speech projection limits must be positive."};
  }
  base::CheckedNumeric<size_t> minimum(limits.max_results);
  minimum *= sizeof(std::shared_ptr<const WebSpeechProjectedResult>);
  minimum += sizeof(WebSpeechProjectedResult) + kSharedAllocationOverhead;
  if (!minimum.IsValid() ||
      minimum.ValueOrDie() > limits.max_retained_bytes) {
    return {TypeValidationStatus::kInvalidArgument,
            "Web Speech result capacity exceeds its retained-byte bound."};
  }
  return {};
}

std::optional<size_t> EstimateLogicalResultBytes(
    const RecognitionUpdate& update,
    const CanonicalEventEnvelope& envelope) {
  base::CheckedNumeric<size_t> bytes(sizeof(WebSpeechProjectedResult));
  bytes += kSharedAllocationOverhead;
  base::CheckedNumeric<size_t> hypothesis_bytes(update.hypotheses.size());
  hypothesis_bytes *= sizeof(RecognitionHypothesis);
  bytes += hypothesis_bytes;
  for (const RecognitionHypothesis& hypothesis : update.hypotheses) {
    bytes += hypothesis.text.size();
    bytes += 1;
  }
  base::CheckedNumeric<size_t> source_bytes(envelope.source_ranges.size());
  source_bytes *= sizeof(SourceRange);
  bytes += source_bytes;
  if (!bytes.IsValid()) {
    return std::nullopt;
  }
  return bytes.ValueOrDie();
}

std::optional<size_t> EstimateResultBytes(
    const WebSpeechProjectedResult& result) {
  base::CheckedNumeric<size_t> bytes(sizeof(WebSpeechProjectedResult));
  bytes += kSharedAllocationOverhead;
  base::CheckedNumeric<size_t> hypothesis_bytes(result.hypotheses.capacity());
  hypothesis_bytes *= sizeof(RecognitionHypothesis);
  bytes += hypothesis_bytes;
  for (const RecognitionHypothesis& hypothesis : result.hypotheses) {
    bytes += hypothesis.text.capacity();
    bytes += 1;
  }
  base::CheckedNumeric<size_t> source_bytes(result.source_ranges.capacity());
  source_bytes *= sizeof(SourceRange);
  bytes += source_bytes;
  if (!bytes.IsValid()) {
    return std::nullopt;
  }
  return bytes.ValueOrDie();
}

std::optional<size_t> EstimateSnapshotBytes(size_t result_capacity) {
  base::CheckedNumeric<size_t> bytes(sizeof(WebSpeechResultListEvent));
  bytes += kSharedAllocationOverhead;
  base::CheckedNumeric<size_t> result_bytes(result_capacity);
  result_bytes *= sizeof(std::shared_ptr<const WebSpeechProjectedResult>);
  bytes += result_bytes;
  if (!bytes.IsValid()) {
    return std::nullopt;
  }
  return bytes.ValueOrDie();
}

WebSpeechProjectionUpdate Invalid(std::string diagnostic) {
  return {WebSpeechProjectionStatus::kInvalid, nullptr, std::move(diagnostic)};
}

WebSpeechProjectionUpdate Overflow(std::string diagnostic) {
  return {WebSpeechProjectionStatus::kOverflow, nullptr,
          std::move(diagnostic)};
}

}  // namespace

WebSpeechResultProjection::WebSpeechResultProjection(
    WebSpeechProjectionLimits limits)
    : limits_(limits), configuration_validation_(ValidateLimits(limits)) {
  if (!configuration_validation_.ok()) {
    return;
  }
  results_.reserve(limits_.max_results);
  base::CheckedNumeric<size_t> result_storage(results_.capacity());
  result_storage *= sizeof(std::shared_ptr<const WebSpeechProjectedResult>);
  if (!result_storage.IsValid() ||
      result_storage.ValueOrDie() > limits_.max_retained_bytes) {
    configuration_validation_ = {
        TypeValidationStatus::kInvalidArgument,
        "Allocated Web Speech result capacity exceeds its byte bound."};
    return;
  }
  retained_bytes_ = result_storage.ValueOrDie();
}

WebSpeechResultProjection::~WebSpeechResultProjection() = default;

WebSpeechProjectionUpdate WebSpeechResultProjection::Apply(
    const CanonicalEvent& event) {
  if (!configuration_validation_.ok()) {
    return Invalid(configuration_validation_.diagnostic);
  }

  if (const auto* boundary = std::get_if<SegmentBoundary>(&event.payload)) {
    if (event.envelope.kind != CanonicalEventKind::kSegmentBoundary ||
        boundary->segment_id == 0 || boundary->last_revision == 0) {
      return Invalid("Canonical segment boundary has invalid metadata.");
    }
    if (!results_.empty() && !results_.back()->is_final) {
      const std::shared_ptr<const WebSpeechProjectedResult>& provisional =
          results_.back();
      if (provisional->segment_id != boundary->segment_id ||
          provisional->revision > boundary->last_revision) {
        return Invalid(
            "Segment boundary does not match the projected provisional tail.");
      }
      const std::optional<size_t> provisional_bytes =
          EstimateResultBytes(*provisional);
      if (!provisional_bytes.has_value() ||
          *provisional_bytes > retained_bytes_) {
        return Overflow("Projected provisional byte accounting underflowed.");
      }
      retained_bytes_ -= *provisional_bytes;
      results_.pop_back();
    }
    return {WebSpeechProjectionStatus::kBoundaryApplied, nullptr, {}};
  }

  const auto* update = std::get_if<RecognitionUpdate>(&event.payload);
  if (!update) {
    return {WebSpeechProjectionStatus::kIgnored, nullptr, {}};
  }
  if (event.envelope.kind != CanonicalEventKind::kRecognitionUpdate ||
      event.envelope.event_id == 0 || update->segment_id == 0 ||
      update->revision == 0) {
    return Invalid("Canonical recognition update has invalid projection metadata.");
  }
  if (update->hypotheses.empty() || update->hypotheses.front().text.empty()) {
    return Invalid("Canonical recognition update has no text hypothesis.");
  }

  const bool has_provisional =
      !results_.empty() && !results_.back()->is_final;
  size_t result_index = results_.size();
  size_t replaced_bytes = 0;
  if (has_provisional) {
    const WebSpeechProjectedResult& provisional = *results_.back();
    if (update->segment_id != provisional.segment_id ||
        update->revision <= provisional.revision) {
      return Invalid(
          "Web Speech projection cannot revise a different or older segment.");
    }
    result_index = results_.size() - 1;
    const std::optional<size_t> existing_bytes =
        EstimateResultBytes(provisional);
    if (!existing_bytes.has_value()) {
      return Overflow("Retained Web Speech byte accounting overflowed.");
    }
    replaced_bytes = *existing_bytes;
  } else {
    if (std::any_of(results_.begin(), results_.end(),
                    [update](const auto& retained) {
                      return retained->segment_id == update->segment_id;
                    })) {
      return Invalid("Web Speech projection cannot change a prior final result.");
    }
    if (results_.size() >= limits_.max_results) {
      return Overflow("Web Speech projection reached its result-count bound.");
    }
  }

  const std::optional<size_t> logical_result_bytes =
      EstimateLogicalResultBytes(*update, event.envelope);
  const std::optional<size_t> logical_snapshot_bytes =
      EstimateSnapshotBytes(results_.size() + (has_provisional ? 0 : 1));
  base::CheckedNumeric<size_t> transient_bytes(retained_bytes_);
  if (!logical_result_bytes.has_value() ||
      !logical_snapshot_bytes.has_value()) {
    return Overflow("Web Speech input byte accounting overflowed.");
  }
  transient_bytes += *logical_result_bytes;
  transient_bytes += *logical_snapshot_bytes;
  if (!transient_bytes.IsValid() ||
      transient_bytes.ValueOrDie() > limits_.max_retained_bytes) {
    return Overflow("Web Speech projection reached its transient-byte bound.");
  }

  auto projected = std::make_shared<WebSpeechProjectedResult>();
  projected->session_id = event.envelope.session_id;
  projected->surface_id = event.envelope.surface_id;
  projected->segment_id = update->segment_id;
  projected->revision = update->revision;
  projected->is_final = update->is_final;
  projected->hypotheses = update->hypotheses;
  projected->audio_start_frame = update->audio_start_frame;
  projected->audio_end_frame = update->audio_end_frame;
  projected->attribution_status = event.envelope.attribution_status;
  projected->source_ranges = event.envelope.source_ranges;
  projected->source_event_id = event.envelope.event_id;
  projected->source_session_sequence = event.envelope.session_sequence;
  projected->source_surface_sequence = event.envelope.surface_sequence;
  projected->source_event_created_at_ns = event.envelope.event_created_at_ns;
  projected->trace_graph_id = event.envelope.trace_graph_id;
  projected->backend_callback_trace_node_id =
      update->backend_callback_trace_node_id;
  const std::optional<size_t> projected_bytes =
      EstimateResultBytes(*projected);
  if (!projected_bytes.has_value()) {
    return Overflow("Web Speech projected-result byte accounting overflowed.");
  }

  const std::optional<size_t> snapshot_limit =
      EstimateSnapshotBytes(results_.size() + (has_provisional ? 0 : 1));
  base::CheckedNumeric<size_t> actual_transient(retained_bytes_);
  actual_transient += *projected_bytes;
  if (!snapshot_limit.has_value()) {
    return Overflow("Web Speech snapshot byte accounting overflowed.");
  }
  actual_transient += *snapshot_limit;
  if (!actual_transient.IsValid() ||
      actual_transient.ValueOrDie() > limits_.max_retained_bytes) {
    return Overflow("Web Speech allocation exceeded its transient-byte bound.");
  }

  auto result_event = std::make_shared<WebSpeechResultListEvent>();
  result_event->session_id = event.envelope.session_id;
  result_event->surface_id = event.envelope.surface_id;
  result_event->result_index = result_index;
  result_event->source_event_id = event.envelope.event_id;
  result_event->source_session_sequence = event.envelope.session_sequence;
  result_event->source_surface_sequence = event.envelope.surface_sequence;
  result_event->source_event_created_at_ns = event.envelope.event_created_at_ns;
  result_event->trace_graph_id = event.envelope.trace_graph_id;
  result_event->results = results_;
  if (has_provisional) {
    result_event->results.back() = projected;
  } else {
    result_event->results.push_back(projected);
  }
  const std::optional<size_t> actual_snapshot =
      EstimateSnapshotBytes(result_event->results.capacity());
  base::CheckedNumeric<size_t> retained_after(retained_bytes_);
  retained_after -= replaced_bytes;
  retained_after += *projected_bytes;
  base::CheckedNumeric<size_t> final_transient(retained_after);
  if (!actual_snapshot.has_value()) {
    return Overflow("Web Speech snapshot allocation accounting overflowed.");
  }
  final_transient += *actual_snapshot;
  if (!retained_after.IsValid() || !final_transient.IsValid() ||
      final_transient.ValueOrDie() > limits_.max_retained_bytes) {
    return Overflow("Web Speech snapshot allocation exceeded its byte bound.");
  }

  if (has_provisional) {
    results_.back() = projected;
  } else {
    results_.push_back(projected);
  }
  retained_bytes_ = retained_after.ValueOrDie();
  return {WebSpeechProjectionStatus::kUpdated, std::move(result_event), {}};
}

}  // namespace speech_harness
