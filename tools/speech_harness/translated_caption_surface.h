#ifndef TOOLS_SPEECH_HARNESS_TRANSLATED_CAPTION_SURFACE_H_
#define TOOLS_SPEECH_HARNESS_TRANSLATED_CAPTION_SURFACE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "base/functional/callback.h"
#include "base/memory/scoped_refptr.h"
#include "base/time/time.h"
#include "tools/speech_harness/live_caption_stabilizer.h"
#include "tools/speech_harness/streaming_event.h"
#include "tools/speech_harness/translator.h"

namespace base {
class SequencedTaskRunner;
}

namespace speech_harness {

enum class TranslationFailurePolicy {
  kContinue,
  kSourceTextFallback,
  kCompleteSurface,
};

struct TranslatedCaptionSurfaceOptions {
  SurfaceId surface_id = 0;
  bool continuous = true;
  bool requires_independent_stop_and_drain = false;
  bool initially_enabled = true;
  // The source stabilizer runs before translation and must not perform display
  // formatting. English target formatting is applied only to successful
  // translated output, after translation; exact source fallback stays intact.
  LiveCaptionStabilizerOptions stabilizer;
  CaptionDisplayFormatOptions target_display_format;

  std::string source_language;
  std::string target_language;
  TranslationFailurePolicy failure_policy =
      TranslationFailurePolicy::kContinue;
  base::TimeDelta request_timeout = base::Seconds(5);
  uint32_t max_retries = 0;
  base::TimeDelta retry_backoff;
  size_t max_active_final_requests = 2;
  size_t max_queued_final_requests = 8;
  size_t max_reorder_records = 16;
  size_t max_retained_text_bytes = 256 * 1024;
  size_t max_output_utf8_bytes = 16 * 1024;
  size_t max_output_unicode_scalars = 4096;

  QueueLimits output_queue;
  size_t terminal_error_reserve_bytes = 16 * 1024;
  size_t terminal_completion_reserve_bytes = 16 * 1024;
};

TypeValidationResult ValidateTranslatedCaptionSurfaceOptions(
    const TranslatedCaptionSurfaceOptions& options);

enum class TranslatedCaptionInputStatus {
  kAccepted,
  kSuppressed,
  kFailed,
  kClosed,
};

struct TranslationSurfaceEmission {
  CanonicalEventPayload payload;
  std::vector<SourceRange> source_ranges;
  TraceGraphId trace_graph_id = 0;
  std::shared_ptr<const CanonicalEvent> source_event;
};

struct TranslationSurfaceFailure {
  ErrorCode code = ErrorCode::kTranslatorFailed;
  CompletionActor initiating_actor = CompletionActor::kTranslator;
  std::optional<TimeoutKind> timeout_kind;
  std::optional<TranslationRequestKey> request;
  std::string diagnostic;
  std::vector<SourceRange> source_ranges;
  TraceGraphId trace_graph_id = 0;
  std::shared_ptr<const CanonicalEvent> source_event;
};

struct TranslationDrainResult {
  bool failed = false;
  bool final_translation_abandoned = false;
  std::optional<SegmentBoundary> terminal_boundary;
  std::optional<TimeoutKind> timeout_kind;
  CompletionActor initiating_actor = CompletionActor::kTranslator;
  std::optional<ErrorCode> error_code;
  std::optional<TranslationRequestKey> request;
  std::string diagnostic;
  std::vector<SourceRange> source_ranges;
  TraceGraphId trace_graph_id = 0;
  std::shared_ptr<const CanonicalEvent> source_event;
};

using TranslationSurfaceEmissionCallback =
    base::RepeatingCallback<void(TranslationSurfaceEmission)>;
using TranslationSurfaceFailureCallback =
    base::RepeatingCallback<void(TranslationSurfaceFailure)>;
using TranslationSurfaceDrainedCallback =
    base::RepeatingCallback<void(TranslationDrainResult)>;

// Owner-sequenced downstream caption translator. It accepts canonical caption
// drafts, owns finite replaceable-interim/final request state, rejects stale
// callbacks, and reports translated payload drafts back to the coordinator.
// It receives no PCM and has no authority over recognition lifetime.
class TranslatedCaptionSurface {
 public:
  TranslatedCaptionSurface(
      TranslatedCaptionSurfaceOptions options,
      std::unique_ptr<Translator> translator,
      scoped_refptr<base::SequencedTaskRunner> owner_task_runner,
      TranslationSurfaceEmissionCallback emission_callback,
      TranslationSurfaceFailureCallback failure_callback,
      TranslationSurfaceDrainedCallback drained_callback);
  TranslatedCaptionSurface(const TranslatedCaptionSurface&) = delete;
  TranslatedCaptionSurface& operator=(const TranslatedCaptionSurface&) = delete;
  ~TranslatedCaptionSurface();

  TypeValidationResult configuration_validation() const;
  TranslatedCaptionInputStatus OnCaptionEvent(
      std::shared_ptr<const CanonicalEvent> event);
  TranslatedCaptionInputStatus OnCaptionBoundary(
      std::shared_ptr<const CanonicalEvent> event);
  TypeValidationResult ObserveSourceLanguage(
      std::string language,
      std::shared_ptr<const CanonicalEvent> barrier_event = nullptr);
  TypeValidationResult UpdateTargetLanguage(std::string language);
  TypeValidationResult SetEnabled(bool enabled);
  bool enabled() const;

  // Stops accepting source revisions. Abort discards all translation work;
  // drain preserves accepted finals and notifies after their finite deadlines.
  // Returns true when no asynchronous final work remains.
  bool BeginUpstreamCompletion(bool abort);
  TranslationDrainResult drain_result() const;

  void Close();
  bool closed() const;
  size_t pending_final_request_count() const;
  bool has_pending_interim_request() const;
  size_t callback_mailbox_high_water_events() const;
  size_t callback_mailbox_high_water_bytes() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_TRANSLATED_CAPTION_SURFACE_H_
