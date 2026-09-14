#ifndef TOOLS_SPEECH_HARNESS_WEB_SPEECH_RESULT_PROJECTION_H_
#define TOOLS_SPEECH_HARNESS_WEB_SPEECH_RESULT_PROJECTION_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "tools/speech_harness/streaming_event.h"

namespace speech_harness {

struct WebSpeechProjectionLimits {
  size_t max_results = 0;
  size_t max_retained_bytes = 0;
};

struct WebSpeechProjectedResult {
  SessionId session_id = 0;
  SurfaceId surface_id = 0;
  SegmentId segment_id = 0;
  uint64_t revision = 0;
  bool is_final = false;
  std::vector<RecognitionHypothesis> hypotheses;
  std::optional<SessionFrameIndex> audio_start_frame;
  std::optional<SessionFrameIndex> audio_end_frame;
  AttributionStatus attribution_status = AttributionStatus::kUnavailable;
  std::vector<SourceRange> source_ranges;
  EventId source_event_id = 0;
  uint64_t source_session_sequence = 0;
  uint64_t source_surface_sequence = 0;
  int64_t source_event_created_at_ns = 0;
  TraceGraphId trace_graph_id = 0;
  TraceNodeId backend_callback_trace_node_id = 0;
};

struct WebSpeechResultListEvent {
  SessionId session_id = 0;
  SurfaceId surface_id = 0;
  size_t result_index = 0;
  EventId source_event_id = 0;
  uint64_t source_session_sequence = 0;
  uint64_t source_surface_sequence = 0;
  int64_t source_event_created_at_ns = 0;
  TraceGraphId trace_graph_id = 0;
  std::vector<std::shared_ptr<const WebSpeechProjectedResult>> results;
};

enum class WebSpeechProjectionStatus {
  kUpdated,
  kBoundaryApplied,
  kIgnored,
  kInvalid,
  kOverflow,
};

struct WebSpeechProjectionUpdate {
  WebSpeechProjectionStatus status = WebSpeechProjectionStatus::kIgnored;
  std::shared_ptr<const WebSpeechResultListEvent> result_event;
  std::string diagnostic;
};

// Maintains the Web Speech result-list replacement model over the incremental
// canonical raw-recognition stream. Returned events own immutable snapshots:
// later revisions cannot mutate a previously emitted result list.
class WebSpeechResultProjection {
 public:
  explicit WebSpeechResultProjection(WebSpeechProjectionLimits limits);
  ~WebSpeechResultProjection();

  WebSpeechResultProjection(const WebSpeechResultProjection&) = delete;
  WebSpeechResultProjection& operator=(const WebSpeechResultProjection&) =
      delete;

  TypeValidationResult configuration_validation() const {
    return configuration_validation_;
  }

  WebSpeechProjectionUpdate Apply(const CanonicalEvent& event);

  const std::vector<std::shared_ptr<const WebSpeechProjectedResult>>& results()
      const {
    return results_;
  }
  size_t retained_bytes() const { return retained_bytes_; }

 private:
  const WebSpeechProjectionLimits limits_;
  TypeValidationResult configuration_validation_;
  std::vector<std::shared_ptr<const WebSpeechProjectedResult>> results_;
  size_t retained_bytes_ = 0;
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_WEB_SPEECH_RESULT_PROJECTION_H_
