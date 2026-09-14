#ifndef TOOLS_SPEECH_HARNESS_LIVE_CAPTION_STABILIZER_H_
#define TOOLS_SPEECH_HARNESS_LIVE_CAPTION_STABILIZER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tools/speech_harness/streaming_event.h"

namespace speech_harness {

// Display-only formatting. These transformations must never run on the raw
// Web Speech surface or on source text before translation.
struct CaptionDisplayFormatOptions {
  bool normalize_spacing = false;
  bool capitalize_sentences = false;
  bool append_period_to_final = false;
};

bool IsEnglishCaptionLanguage(std::string_view language);
TypeValidationResult FormatCaptionDisplayText(
    std::string_view text,
    bool is_final,
    const CaptionDisplayFormatOptions& options,
    size_t max_utf8_bytes,
    size_t max_unicode_scalars,
    std::string* formatted_text);

struct LiveCaptionStabilizerOptions {
  uint32_t min_token_frequency = 2;
  size_t max_utf8_bytes = 16 * 1024;
  size_t max_unicode_scalars = 4096;
  CaptionDisplayFormatOptions display_format;
};

struct CaptionTextSurfaceOptions {
  SurfaceId surface_id = 0;
  bool continuous = true;
  bool requires_independent_stop_and_drain = false;
  LiveCaptionStabilizerOptions stabilizer;
  QueueLimits output_queue;
  size_t terminal_error_reserve_bytes = 16 * 1024;
  size_t terminal_completion_reserve_bytes = 16 * 1024;
};

TypeValidationResult ValidateLiveCaptionStabilizerOptions(
    const LiveCaptionStabilizerOptions& options);
TypeValidationResult ValidateCaptionTextSurfaceOptions(
    const CaptionTextSurfaceOptions& options);

enum class LiveCaptionStabilizerStatus {
  kEmitted,
  kUnchanged,
  kBoundaryApplied,
  kIgnored,
  kInvalid,
  kSegmentLimit,
};

struct LiveCaptionStabilizerUpdate {
  LiveCaptionStabilizerStatus status = LiveCaptionStabilizerStatus::kIgnored;
  std::optional<CaptionRevision> revision;
  std::optional<SegmentBoundary> boundary;
  std::optional<StreamingError> error;
  std::string diagnostic;
};

// A bounded, segment-local greedy stabilizer. It tracks one candidate per token
// position instead of an unbounded histogram of every historical spelling.
// This preserves Live Caption-style repeated-token stabilization while keeping
// storage bounded by the configured active UTF-8/scalar limits. The stabilizer
// returns payload drafts only; the coordinator owns every canonical ID,
// sequence, timestamp, trace edge, queue charge, and terminal journal record.
class LiveCaptionStabilizer {
 public:
  explicit LiveCaptionStabilizer(LiveCaptionStabilizerOptions options);
  ~LiveCaptionStabilizer();

  LiveCaptionStabilizer(const LiveCaptionStabilizer&) = delete;
  LiveCaptionStabilizer& operator=(const LiveCaptionStabilizer&) = delete;

  TypeValidationResult configuration_validation() const {
    return configuration_validation_;
  }

  LiveCaptionStabilizerUpdate Apply(const CanonicalEvent& event);
  bool failed() const { return failed_; }
  std::optional<SegmentId> active_segment_id() const {
    return active_segment_id_;
  }

 private:
  struct TokenCandidate {
    std::string text;
    uint32_t frequency = 0;
  };

  void ResetActiveSegment();

  const LiveCaptionStabilizerOptions options_;
  TypeValidationResult configuration_validation_;
  std::vector<TokenCandidate> token_candidates_;
  std::string stable_text_;
  std::string last_emitted_text_;
  std::optional<std::string> language_;
  std::optional<SegmentId> active_segment_id_;
  uint64_t last_source_revision_ = 0;
  uint64_t next_caption_revision_ = 1;
  size_t max_stable_token_count_ = 0;
  bool failed_ = false;
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_LIVE_CAPTION_STABILIZER_H_
