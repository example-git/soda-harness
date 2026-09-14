#ifndef TOOLS_SPEECH_HARNESS_STREAMING_EVENT_H_
#define TOOLS_SPEECH_HARNESS_STREAMING_EVENT_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "tools/speech_harness/streaming_types.h"

namespace speech_harness {

struct QueueLimits {
  size_t max_events = 0;
  size_t max_bytes = 0;
};

struct RawTextSurfaceOptions {
  SurfaceId surface_id = 0;
  bool interim_results = true;
  uint32_t max_alternatives = 1;
  bool continuous = true;
  bool requires_independent_stop_and_drain = false;
  QueueLimits output_queue;
  size_t terminal_error_reserve_bytes = 16 * 1024;
  size_t terminal_completion_reserve_bytes = 16 * 1024;
};

enum class AttributionStatus {
  kComplete,
  kPartial,
  kUnavailable,
};

enum class SessionCoordinatorState {
  kCreated,
  kStarting,
  kAcceptingAudio,
  kDraining,
  kAborting,
  kCompleting,
  kCompleted,
};

enum class EventScope {
  kSurface,
  kSession,
};

enum class SourceEofPolicy {
  kStopAndDrain,
  kAwaitReconnect,
  kAbort,
};

enum class ReconnectTimeoutAction {
  kStopAndDrain,
  kAbort,
};

enum class SourceEventKind {
  kAttached,
  kEnded,
  kReconnectWaiting,
  kReconnected,
  kDiscontinuity,
};

struct SourceEvent {
  SourceEventKind kind = SourceEventKind::kAttached;
  SourceEpochId source_epoch = 0;
  SessionFrameIndex session_frame_boundary = 0;
  SourceEofPolicy eof_policy = SourceEofPolicy::kStopAndDrain;
  std::optional<SourceErrorPolicy> source_error_policy;
  std::optional<ExternalSourceRange> externally_discarded_range;
  bool clean = true;
  std::string reason;
};

enum class LifecycleEventKind {
  kStarted,
  kStopRequested,
  kDraining,
  kAbortRequested,
  kBackendStopped,
  kFailed,
};

struct LifecycleEvent {
  LifecycleEventKind kind = LifecycleEventKind::kStarted;
  EventScope scope = EventScope::kSession;
  SessionCoordinatorState previous_state = SessionCoordinatorState::kCreated;
  SessionCoordinatorState current_state = SessionCoordinatorState::kCreated;
  std::optional<SessionFrameIndex> cutoff_session_frame;
};

struct RecognitionUpdate {
  SegmentId segment_id = 0;
  uint64_t revision = 0;
  bool is_final = false;
  std::vector<RecognitionHypothesis> hypotheses;
  std::optional<SessionFrameIndex> audio_start_frame;
  std::optional<SessionFrameIndex> audio_end_frame;
  TraceNodeId backend_callback_trace_node_id = 0;
};

// Full replacement for one bounded caption segment. The canonical envelope
// owns the caption event ID, session/surface sequences, creation time, trace
// graph, attribution status, and source ranges.
struct CaptionRevision {
  SegmentId caption_segment_id = 0;
  uint64_t revision = 0;
  std::string text;
  std::optional<uint64_t> stabilized_prefix_token_count;
  bool is_final = false;

  EventId source_recognition_event_id = 0;
  SegmentId source_recognition_segment_id = 0;
  uint64_t source_recognition_revision = 0;
  uint64_t source_recognition_session_sequence = 0;
  uint64_t source_recognition_surface_sequence = 0;
  int64_t source_recognition_event_created_at_ns = 0;
  TraceNodeId backend_callback_trace_node_id = 0;
  std::optional<SessionFrameIndex> audio_start_frame;
  std::optional<SessionFrameIndex> audio_end_frame;
  std::optional<std::string> language;
};

enum class TranslationStatus {
  kTranslated,
  kSourceTextFallback,
};

// Full replacement for one translated caption segment. The canonical envelope
// carries public ordering, attribution, creation time, and trace identity.
struct TranslatedCaptionRevision {
  SegmentId translated_segment_id = 0;
  TranslationGeneration translation_generation = 0;
  EventId source_caption_event_id = 0;
  SegmentId source_caption_segment_id = 0;
  uint64_t source_caption_revision = 0;
  Sha256Digest source_text_sha256{};
  uint64_t translated_revision = 0;
  std::string source_language;
  std::string target_language;
  std::string text;
  bool is_final = false;
  TranslationStatus status = TranslationStatus::kTranslated;
  std::optional<SessionFrameIndex> audio_start_frame;
  std::optional<SessionFrameIndex> audio_end_frame;
};

struct LanguageUpdate {
  std::string language;
  std::optional<float> confidence;
  std::optional<LanguageConfidenceLevel> confidence_level;
  LanguageApplicationStatus application_status =
      LanguageApplicationStatus::kNotRequested;
  std::optional<SessionFrameIndex> applies_from_frame;
  std::optional<SegmentId> applies_from_segment;
  TraceNodeId backend_callback_trace_node_id = 0;
};

struct ContextUpdateEvent {
  ContextUpdateId update_id = 0;
  ContextUpdateStatus status = ContextUpdateStatus::kUnavailable;
  std::string diagnostic;
  TraceNodeId backend_callback_trace_node_id = 0;
};

struct NoMatch {
  BackendNoMatchReason reason = BackendNoMatchReason::kNoHypothesis;
  std::optional<SessionFrameIndex> audio_start_frame;
  std::optional<SessionFrameIndex> audio_end_frame;
  TraceNodeId backend_callback_trace_node_id = 0;
};

enum class SegmentBoundaryReason {
  kSourceDiscontinuity,
  kBackendRestart,
  kLanguageGenerationChange,
  kSurfacePolicy,
  kSuperseded,
  kEndOfAudio,
};

struct SegmentBoundary {
  SegmentId segment_id = 0;
  uint64_t last_revision = 0;
  SegmentBoundaryReason reason = SegmentBoundaryReason::kSourceDiscontinuity;
  SessionFrameIndex next_session_frame = 0;
};

enum class CompletionReason {
  kDrained,
  kDetached,
  kAborted,
  kNoSpeech,
  kNoMatch,
  kBackendStopped,
  kTimeout,
  kErrorTerminated,
  kOwnerDisconnected,
  kSuperseded,
};

enum class TimeoutKind {
  kReconnect,
  kBackendStall,
  kFinalization,
  kTranslation,
  kTerminalOutput,
};

enum class CompletionSuccessClass {
  kSucceeded,
  kNoResult,
  kCancelled,
  kFailed,
};

enum class CompletionActor {
  kSessionOwner,
  kSourcePolicy,
  kSurfaceOwner,
  kBackend,
  kCoordinatorPolicy,
  kStabilizer,
  kTranslator,
  kTimeoutPolicy,
  kOutputSink,
  kInternalDestruction,
};

struct CompletionEvent {
  EventScope scope = EventScope::kSurface;
  CompletionReason reason = CompletionReason::kErrorTerminated;
  std::optional<EventId> terminal_error_event_id;
  std::optional<TimeoutKind> timeout_kind;
  CompletionSuccessClass success_class = CompletionSuccessClass::kFailed;
  CompletionActor initiating_actor = CompletionActor::kCoordinatorPolicy;
  std::optional<SessionFrameIndex> cutoff_session_frame;
  std::optional<SourceErrorPolicy> source_error_policy;
  std::vector<SourceRange> accepted_source_ranges;
  bool all_accepted_audio_submitted = false;
  bool final_result_observed = false;
  bool final_translation_abandoned = false;
  bool normal_output_abandoned = false;
  bool terminal_output_abandoned = false;
  std::optional<ErrorCode> abandonment_reason;
  std::optional<SegmentId> last_recognition_segment_id;
  uint64_t last_sequence = 0;
  std::vector<SourceRange> discarded_source_ranges;
};

enum class CanonicalEventKind {
  kSource,
  kLifecycle,
  kRecognitionUpdate,
  kCaptionRevision,
  kTranslatedCaptionRevision,
  kLanguageUpdate,
  kContextUpdate,
  kNoMatch,
  kSegmentBoundary,
  kError,
  kCompletion,
};

using CanonicalEventPayload = std::variant<
    SourceEvent, LifecycleEvent, RecognitionUpdate, CaptionRevision,
    TranslatedCaptionRevision, LanguageUpdate, ContextUpdateEvent, NoMatch,
    SegmentBoundary, StreamingError, CompletionEvent>;

struct CanonicalEventEnvelope {
  EventId event_id = 0;
  SessionId session_id = 0;
  SurfaceId surface_id = 0;
  uint64_t session_sequence = 0;
  uint64_t surface_sequence = 0;
  AttributionStatus attribution_status = AttributionStatus::kUnavailable;
  std::vector<SourceRange> source_ranges;
  int64_t event_created_at_ns = 0;
  CanonicalEventKind kind = CanonicalEventKind::kLifecycle;
  TraceGraphId trace_graph_id = 0;
};

struct CanonicalEvent {
  CanonicalEventEnvelope envelope;
  CanonicalEventPayload payload;
  // Internal bounded ownership for the immediately preceding causal source.
  // Caption events retain their raw recognition parent; translated events
  // retain their caption parent (which in turn retains raw recognition). The
  // parent uses a session-scoped envelope with surface_sequence == 0, so
  // transformed output sequences remain contiguous without dangling IDs.
  std::shared_ptr<const CanonicalEvent> causal_parent;
};

enum class TerminalDeliveryStatus {
  kGenerated,
  kQueued,
  kWriteStarted,
  kDelivered,
  kDeliveryImpossible,
};

struct TerminalJournalRecord {
  std::shared_ptr<const CanonicalEvent> event;
  TerminalDeliveryStatus delivery_status = TerminalDeliveryStatus::kGenerated;
};

enum class SessionCommandStatus {
  kAccepted,
  kPending,
  kCompleted,
  kInvalidState,
  kUnsupported,
  kIncompatibleSharedStream,
};

struct SessionCommandResult {
  SessionCommandStatus status = SessionCommandStatus::kInvalidState;
  std::optional<SessionFrameIndex> cutoff_session_frame;
  std::string diagnostic;
};

TypeValidationResult ValidateQueueLimits(const QueueLimits& limits);
TypeValidationResult ValidateRawTextSurfaceOptions(
    const RawTextSurfaceOptions& options);
TypeValidationResult ValidateTranslatedCaptionRevision(
    const TranslatedCaptionRevision& revision,
    size_t max_utf8_bytes,
    size_t max_unicode_scalars);
CanonicalEventKind CanonicalKindForPayload(const CanonicalEventPayload& payload);
std::optional<size_t> EstimateCanonicalEventBytes(
    const CanonicalEvent& event);

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_STREAMING_EVENT_H_
