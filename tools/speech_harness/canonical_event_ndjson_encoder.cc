#include "tools/speech_harness/canonical_event_ndjson_encoder.h"

#include <cmath>
#include <string_view>
#include <type_traits>
#include <utility>

#include "base/json/json_writer.h"
#include "base/strings/string_number_conversions.h"
#include "base/strings/string_util.h"
#include "base/values.h"

namespace speech_harness {
namespace {

TypeValidationResult Invalid(std::string diagnostic) {
  return {TypeValidationStatus::kInvalidArgument, std::move(diagnostic)};
}

std::string Decimal(uint64_t value) {
  return base::NumberToString(value);
}

std::string Decimal(int64_t value) {
  return base::NumberToString(value);
}

std::string Identifier(std::string_view prefix, uint64_t value) {
  return std::string(prefix) + "-" + Decimal(value);
}

std::string DigestHex(const Sha256Digest& digest) {
  constexpr char kHex[] = "0123456789abcdef";
  std::string encoded;
  encoded.reserve(digest.size() * 2);
  for (uint8_t byte : digest) {
    encoded.push_back(kHex[byte >> 4]);
    encoded.push_back(kHex[byte & 0x0f]);
  }
  return encoded;
}

std::string_view CanonicalKindName(CanonicalEventKind kind) {
  switch (kind) {
    case CanonicalEventKind::kSource:
      return "source";
    case CanonicalEventKind::kLifecycle:
      return "lifecycle";
    case CanonicalEventKind::kRecognitionUpdate:
      return "recognition_update";
    case CanonicalEventKind::kCaptionRevision:
      return "caption_revision";
    case CanonicalEventKind::kTranslatedCaptionRevision:
      return "translated_caption_revision";
    case CanonicalEventKind::kLanguageUpdate:
      return "language_update";
    case CanonicalEventKind::kContextUpdate:
      return "context_update";
    case CanonicalEventKind::kNoMatch:
      return "no_match";
    case CanonicalEventKind::kSegmentBoundary:
      return "segment_boundary";
    case CanonicalEventKind::kError:
      return "error";
    case CanonicalEventKind::kCompletion:
      return "completion";
  }
}

std::string_view AttributionName(AttributionStatus status) {
  switch (status) {
    case AttributionStatus::kComplete:
      return "complete";
    case AttributionStatus::kPartial:
      return "partial";
    case AttributionStatus::kUnavailable:
      return "unavailable";
  }
}

std::string_view ScopeName(EventScope scope) {
  switch (scope) {
    case EventScope::kSurface:
      return "surface";
    case EventScope::kSession:
      return "session";
  }
}

std::string_view SourceEventKindName(SourceEventKind kind) {
  switch (kind) {
    case SourceEventKind::kAttached:
      return "attached";
    case SourceEventKind::kEnded:
      return "ended";
    case SourceEventKind::kReconnectWaiting:
      return "reconnect_waiting";
    case SourceEventKind::kReconnected:
      return "reconnected";
    case SourceEventKind::kDiscontinuity:
      return "discontinuity";
  }
}

std::string_view EofPolicyName(SourceEofPolicy policy) {
  switch (policy) {
    case SourceEofPolicy::kStopAndDrain:
      return "stop_and_drain";
    case SourceEofPolicy::kAwaitReconnect:
      return "await_reconnect";
    case SourceEofPolicy::kAbort:
      return "abort";
  }
}

std::string_view SourceErrorPolicyName(SourceErrorPolicy policy) {
  switch (policy) {
    case SourceErrorPolicy::kAbortSession:
      return "abort_session";
    case SourceErrorPolicy::kDrainThenAwaitReconnect:
      return "drain_then_await_reconnect";
    case SourceErrorPolicy::kEndEpochImmediately:
      return "end_epoch_immediately";
  }
}

std::string_view LifecycleKindName(LifecycleEventKind kind) {
  switch (kind) {
    case LifecycleEventKind::kStarted:
      return "started";
    case LifecycleEventKind::kStopRequested:
      return "stop_requested";
    case LifecycleEventKind::kDraining:
      return "draining";
    case LifecycleEventKind::kAbortRequested:
      return "abort_requested";
    case LifecycleEventKind::kBackendStopped:
      return "backend_stopped";
    case LifecycleEventKind::kFailed:
      return "failed";
  }
}

std::string_view SessionStateName(SessionCoordinatorState state) {
  switch (state) {
    case SessionCoordinatorState::kCreated:
      return "created";
    case SessionCoordinatorState::kStarting:
      return "starting";
    case SessionCoordinatorState::kAcceptingAudio:
      return "accepting_audio";
    case SessionCoordinatorState::kDraining:
      return "draining";
    case SessionCoordinatorState::kAborting:
      return "aborting";
    case SessionCoordinatorState::kCompleting:
      return "completing";
    case SessionCoordinatorState::kCompleted:
      return "completed";
  }
}

std::string_view TranslationStatusName(TranslationStatus status) {
  switch (status) {
    case TranslationStatus::kTranslated:
      return "translated";
    case TranslationStatus::kSourceTextFallback:
      return "source_text_fallback";
  }
}

std::string_view LanguageStatusName(LanguageApplicationStatus status) {
  switch (status) {
    case LanguageApplicationStatus::kNotRequested:
      return "not_requested";
    case LanguageApplicationStatus::kApplied:
      return "applied";
    case LanguageApplicationStatus::kRejected:
      return "rejected";
    case LanguageApplicationStatus::kUnavailable:
      return "unavailable";
  }
}

std::string_view LanguageConfidenceLevelName(LanguageConfidenceLevel level) {
  switch (level) {
    case LanguageConfidenceLevel::kUnknown:
      return "unknown";
    case LanguageConfidenceLevel::kLow:
      return "low";
    case LanguageConfidenceLevel::kMedium:
      return "medium";
    case LanguageConfidenceLevel::kHigh:
      return "high";
  }
}

std::string_view ContextStatusName(ContextUpdateStatus status) {
  switch (status) {
    case ContextUpdateStatus::kApplied:
      return "applied";
    case ContextUpdateStatus::kSubmitted:
      return "submitted";
    case ContextUpdateStatus::kRejected:
      return "rejected";
    case ContextUpdateStatus::kUnavailable:
      return "unavailable";
  }
}

std::string_view NoMatchReasonName(BackendNoMatchReason reason) {
  switch (reason) {
    case BackendNoMatchReason::kNoHypothesis:
      return "no_hypothesis";
    case BackendNoMatchReason::kBackendNoMatch:
      return "backend_no_match";
  }
}

std::string_view BoundaryReasonName(SegmentBoundaryReason reason) {
  switch (reason) {
    case SegmentBoundaryReason::kSourceDiscontinuity:
      return "source_discontinuity";
    case SegmentBoundaryReason::kBackendRestart:
      return "backend_restart";
    case SegmentBoundaryReason::kLanguageGenerationChange:
      return "language_generation_change";
    case SegmentBoundaryReason::kSurfacePolicy:
      return "surface_policy";
    case SegmentBoundaryReason::kSuperseded:
      return "superseded";
    case SegmentBoundaryReason::kEndOfAudio:
      return "end_of_audio";
  }
}

std::string_view CompletionReasonName(CompletionReason reason) {
  switch (reason) {
    case CompletionReason::kDrained:
      return "drained";
    case CompletionReason::kDetached:
      return "detached";
    case CompletionReason::kAborted:
      return "aborted";
    case CompletionReason::kNoSpeech:
      return "no_speech";
    case CompletionReason::kNoMatch:
      return "no_match";
    case CompletionReason::kBackendStopped:
      return "backend_stopped";
    case CompletionReason::kTimeout:
      return "timeout";
    case CompletionReason::kErrorTerminated:
      return "error_terminated";
    case CompletionReason::kOwnerDisconnected:
      return "owner_disconnected";
    case CompletionReason::kSuperseded:
      return "superseded";
  }
}

std::string_view TimeoutKindName(TimeoutKind kind) {
  switch (kind) {
    case TimeoutKind::kReconnect:
      return "reconnect";
    case TimeoutKind::kBackendStall:
      return "backend_stall";
    case TimeoutKind::kFinalization:
      return "finalization";
    case TimeoutKind::kTranslation:
      return "translation";
    case TimeoutKind::kTerminalOutput:
      return "terminal_output";
  }
}

std::string_view SuccessClassName(CompletionSuccessClass success) {
  switch (success) {
    case CompletionSuccessClass::kSucceeded:
      return "succeeded";
    case CompletionSuccessClass::kNoResult:
      return "no_result";
    case CompletionSuccessClass::kCancelled:
      return "cancelled";
    case CompletionSuccessClass::kFailed:
      return "failed";
  }
}

std::string_view CompletionActorName(CompletionActor actor) {
  switch (actor) {
    case CompletionActor::kSessionOwner:
      return "session_owner";
    case CompletionActor::kSourcePolicy:
      return "source_policy";
    case CompletionActor::kSurfaceOwner:
      return "surface_owner";
    case CompletionActor::kBackend:
      return "backend";
    case CompletionActor::kCoordinatorPolicy:
      return "coordinator_policy";
    case CompletionActor::kStabilizer:
      return "stabilizer";
    case CompletionActor::kTranslator:
      return "translator";
    case CompletionActor::kTimeoutPolicy:
      return "timeout_policy";
    case CompletionActor::kOutputSink:
      return "output_sink";
    case CompletionActor::kInternalDestruction:
      return "internal_destruction";
  }
}

std::string_view ErrorScopeName(ErrorScope scope) {
  switch (scope) {
    case ErrorScope::kSource:
      return "source";
    case ErrorScope::kRecognition:
      return "recognition";
    case ErrorScope::kBackend:
      return "backend";
    case ErrorScope::kCaption:
      return "caption";
    case ErrorScope::kTranslation:
      return "translation";
    case ErrorScope::kOutput:
      return "output";
    case ErrorScope::kSession:
      return "session";
  }
}

std::string_view ErrorCodeName(ErrorCode code) {
  switch (code) {
    case ErrorCode::kNoSpeech:
      return "no_speech";
    case ErrorCode::kAborted:
      return "aborted";
    case ErrorCode::kAudioCapture:
      return "audio_capture";
    case ErrorCode::kNetwork:
      return "network";
    case ErrorCode::kNotAllowed:
      return "not_allowed";
    case ErrorCode::kServiceNotAllowed:
      return "service_not_allowed";
    case ErrorCode::kBadGrammar:
      return "bad_grammar";
    case ErrorCode::kLanguageNotSupported:
      return "language_not_supported";
    case ErrorCode::kPhrasesNotSupported:
      return "phrases_not_supported";
    case ErrorCode::kInvalidArgument:
      return "invalid_argument";
    case ErrorCode::kCapabilityUnsupported:
      return "capability_unsupported";
    case ErrorCode::kContextUpdateRejected:
      return "context_update_rejected";
    case ErrorCode::kMalformedPcm:
      return "malformed_pcm";
    case ErrorCode::kSourceDescriptorMismatch:
      return "source_descriptor_mismatch";
    case ErrorCode::kSourceIoFailed:
      return "source_io_failed";
    case ErrorCode::kSourceDisconnected:
      return "source_disconnected";
    case ErrorCode::kSourceAdapterStartupFailed:
      return "source_adapter_startup_failed";
    case ErrorCode::kReconnectTimeout:
      return "reconnect_timeout";
    case ErrorCode::kBackpressureOverflow:
      return "backpressure_overflow";
    case ErrorCode::kBackendStartupFailed:
      return "backend_startup_failed";
    case ErrorCode::kBackendDisconnected:
      return "backend_disconnected";
    case ErrorCode::kBackendStallTimeout:
      return "backend_stall_timeout";
    case ErrorCode::kBackendCallbackOverflow:
      return "backend_callback_overflow";
    case ErrorCode::kBackendResultProtocolError:
      return "backend_result_protocol_error";
    case ErrorCode::kUnexpectedBackendStop:
      return "unexpected_backend_stop";
    case ErrorCode::kBackendTextEncoding:
      return "backend_text_encoding";
    case ErrorCode::kFinalizationTimeout:
      return "finalization_timeout";
    case ErrorCode::kCaptionSegmentLimit:
      return "caption_segment_limit";
    case ErrorCode::kTranslationQueueOverflow:
      return "translation_queue_overflow";
    case ErrorCode::kTranslatorFailed:
      return "translator_failed";
    case ErrorCode::kTranslatorTextEncoding:
      return "translator_text_encoding";
    case ErrorCode::kOutputStartupFailed:
      return "output_startup_failed";
    case ErrorCode::kOutputOverflow:
      return "output_overflow";
    case ErrorCode::kOutputDisconnected:
      return "output_disconnected";
    case ErrorCode::kOutputWriteFailed:
      return "output_write_failed";
    case ErrorCode::kOutputDeadline:
      return "output_deadline";
  }
}

bool AppendSourceRanges(const std::vector<SourceRange>& ranges,
                        base::ListValue* encoded) {
  for (const SourceRange& range : ranges) {
    if (range.source_epoch == 0 ||
        range.first_epoch_frame >= range.end_epoch_frame ||
        range.first_session_frame >= range.end_session_frame ||
        range.capture_start_ns.has_value() != range.capture_end_ns.has_value() ||
        (range.capture_uncertainty_ns.has_value() &&
         !range.capture_start_ns.has_value())) {
      return false;
    }
    base::DictValue item;
    item.Set("source_epoch", Decimal(range.source_epoch));
    item.Set("epoch_start_frame", Decimal(range.first_epoch_frame));
    item.Set("epoch_end_frame", Decimal(range.end_epoch_frame));
    item.Set("session_start_frame", Decimal(range.first_session_frame));
    item.Set("session_end_frame", Decimal(range.end_session_frame));
    if (range.capture_start_ns.has_value()) {
      item.Set("capture_start_ns", Decimal(*range.capture_start_ns));
      item.Set("capture_end_ns", Decimal(*range.capture_end_ns));
    }
    if (range.capture_uncertainty_ns.has_value()) {
      item.Set("capture_uncertainty_ns",
               Decimal(*range.capture_uncertainty_ns));
    }
    encoded->Append(std::move(item));
  }
  return true;
}

base::DictValue TranslationRequestValue(const TranslationRequestKey& request) {
  base::DictValue value;
  value.Set("surface_id", Identifier("surface", request.surface_id));
  value.Set("translated_segment_id",
            Identifier("segment", request.translated_segment_id));
  value.Set("translation_generation",
            Decimal(request.translation_generation));
  value.Set("source_language_generation",
            Decimal(request.source_language_generation));
  value.Set("target_language_generation",
            Decimal(request.target_language_generation));
  value.Set("source_caption_event_id",
            Identifier("event", request.source_caption_event_id));
  value.Set("source_caption_segment_id",
            Identifier("segment", request.source_caption_segment_id));
  value.Set("source_caption_revision",
            Decimal(request.source_caption_revision));
  value.Set("source_text_sha256", DigestHex(request.source_text_sha256));
  value.Set("source_language", request.source_language);
  value.Set("target_language", request.target_language);
  return value;
}

TypeValidationResult EncodePayload(const CanonicalEvent& event,
                                   base::DictValue* payload) {
  return std::visit(
      [&](const auto& value) -> TypeValidationResult {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, SourceEvent>) {
          payload->Set("event_kind", SourceEventKindName(value.kind));
          payload->Set("source_epoch", Decimal(value.source_epoch));
          payload->Set("session_frame_boundary",
                       Decimal(value.session_frame_boundary));
          payload->Set("eof_policy", EofPolicyName(value.eof_policy));
          payload->Set("status", value.clean ? "clean" : "error");
          payload->Set("reason", value.reason);
          if (value.source_error_policy.has_value()) {
            payload->Set("source_error_policy",
                         SourceErrorPolicyName(*value.source_error_policy));
          }
          if (value.externally_discarded_range.has_value()) {
            const ExternalSourceRange& range =
                *value.externally_discarded_range;
            base::DictValue discarded;
            discarded.Set("source_epoch", Decimal(range.source_epoch));
            discarded.Set("epoch_start_frame",
                          Decimal(range.first_epoch_frame));
            discarded.Set("epoch_end_frame", Decimal(range.end_epoch_frame));
            if (range.capture_start_ns.has_value()) {
              discarded.Set("capture_start_ns",
                            Decimal(*range.capture_start_ns));
              discarded.Set("capture_end_ns", Decimal(*range.capture_end_ns));
            }
            payload->Set("externally_discarded_range", std::move(discarded));
          }
        } else if constexpr (std::is_same_v<T, LifecycleEvent>) {
          payload->Set("event_kind", LifecycleKindName(value.kind));
          payload->Set("scope", ScopeName(value.scope));
          payload->Set("previous_state",
                       SessionStateName(value.previous_state));
          payload->Set("current_state", SessionStateName(value.current_state));
          if (value.cutoff_session_frame.has_value()) {
            payload->Set("cutoff_session_frame",
                         Decimal(*value.cutoff_session_frame));
          }
        } else if constexpr (std::is_same_v<T, RecognitionUpdate>) {
          if (value.hypotheses.empty() ||
              value.audio_start_frame.has_value() !=
                  value.audio_end_frame.has_value()) {
            return Invalid("Recognition update shape is invalid.");
          }
          payload->Set("segment_id", Identifier("segment", value.segment_id));
          payload->Set("revision", Decimal(value.revision));
          payload->Set("is_final", value.is_final);
          base::ListValue hypotheses;
          for (const RecognitionHypothesis& hypothesis : value.hypotheses) {
            if (!base::IsStringUTF8(hypothesis.text) ||
                (hypothesis.confidence.has_value() &&
                 (!std::isfinite(*hypothesis.confidence) ||
                  *hypothesis.confidence < 0.0f ||
                  *hypothesis.confidence > 1.0f))) {
              return Invalid("Recognition hypothesis is not wire-safe.");
            }
            base::DictValue encoded;
            encoded.Set("text", hypothesis.text);
            if (hypothesis.confidence.has_value()) {
              encoded.Set("confidence",
                          static_cast<double>(*hypothesis.confidence));
            }
            hypotheses.Append(std::move(encoded));
          }
          payload->Set("hypotheses", std::move(hypotheses));
          payload->Set("backend_callback_trace_node_id",
                       Identifier("trace-node",
                                  value.backend_callback_trace_node_id));
          if (value.audio_start_frame.has_value()) {
            payload->Set("audio_session_start_frame",
                         Decimal(*value.audio_start_frame));
            payload->Set("audio_session_end_frame",
                         Decimal(*value.audio_end_frame));
          }
        } else if constexpr (std::is_same_v<T, CaptionRevision>) {
          if (value.audio_start_frame.has_value() !=
              value.audio_end_frame.has_value()) {
            return Invalid("Caption timing must be paired.");
          }
          payload->Set("caption_segment_id",
                       Identifier("segment", value.caption_segment_id));
          payload->Set("revision", Decimal(value.revision));
          payload->Set("text", value.text);
          payload->Set("is_final", value.is_final);
          payload->Set("source_recognition_event_id",
                       Identifier("event", value.source_recognition_event_id));
          payload->Set("source_recognition_segment_id",
                       Identifier("segment",
                                  value.source_recognition_segment_id));
          payload->Set("source_recognition_revision",
                       Decimal(value.source_recognition_revision));
          payload->Set("source_recognition_session_sequence",
                       Decimal(value.source_recognition_session_sequence));
          payload->Set("source_recognition_surface_sequence",
                       Decimal(value.source_recognition_surface_sequence));
          payload->Set("source_recognition_event_created_at_ns",
                       Decimal(value.source_recognition_event_created_at_ns));
          payload->Set("backend_callback_trace_node_id",
                       Identifier("trace-node",
                                  value.backend_callback_trace_node_id));
          if (value.stabilized_prefix_token_count.has_value()) {
            payload->Set("stabilized_prefix_token_count",
                         Decimal(*value.stabilized_prefix_token_count));
          }
          if (value.audio_start_frame.has_value()) {
            payload->Set("audio_session_start_frame",
                         Decimal(*value.audio_start_frame));
            payload->Set("audio_session_end_frame",
                         Decimal(*value.audio_end_frame));
          }
          if (value.language.has_value()) {
            payload->Set("language", *value.language);
          }
        } else if constexpr (std::is_same_v<T, TranslatedCaptionRevision>) {
          if (value.audio_start_frame.has_value() !=
              value.audio_end_frame.has_value()) {
            return Invalid("Translated caption timing must be paired.");
          }
          payload->Set("translated_segment_id",
                       Identifier("segment", value.translated_segment_id));
          payload->Set("translation_generation",
                       Decimal(value.translation_generation));
          payload->Set("source_caption_event_id",
                       Identifier("event", value.source_caption_event_id));
          payload->Set("source_caption_segment_id",
                       Identifier("segment", value.source_caption_segment_id));
          payload->Set("source_caption_revision",
                       Decimal(value.source_caption_revision));
          payload->Set("source_text_sha256",
                       DigestHex(value.source_text_sha256));
          payload->Set("translated_revision",
                       Decimal(value.translated_revision));
          payload->Set("source_language", value.source_language);
          payload->Set("target_language", value.target_language);
          payload->Set("text", value.text);
          payload->Set("is_final", value.is_final);
          payload->Set("status", TranslationStatusName(value.status));
          if (value.audio_start_frame.has_value()) {
            payload->Set("audio_session_start_frame",
                         Decimal(*value.audio_start_frame));
            payload->Set("audio_session_end_frame",
                         Decimal(*value.audio_end_frame));
          }
        } else if constexpr (std::is_same_v<T, LanguageUpdate>) {
          payload->Set("language", value.language);
          payload->Set("application_status",
                       LanguageStatusName(value.application_status));
          if (value.confidence.has_value()) {
            if (!std::isfinite(*value.confidence) || *value.confidence < 0.0f ||
                *value.confidence > 1.0f) {
              return Invalid("Language confidence is not finite in [0, 1].");
            }
            payload->Set("confidence", static_cast<double>(*value.confidence));
          }
          if (value.confidence_level.has_value()) {
            payload->Set(
                "confidence_level",
                LanguageConfidenceLevelName(*value.confidence_level));
          }
          if (value.applies_from_frame.has_value()) {
            payload->Set("applies_from_session_frame",
                         Decimal(*value.applies_from_frame));
          }
          if (value.applies_from_segment.has_value()) {
            payload->Set("applies_from_segment_id",
                         Identifier("segment", *value.applies_from_segment));
          }
          payload->Set("backend_callback_trace_node_id",
                       Identifier("trace-node",
                                  value.backend_callback_trace_node_id));
        } else if constexpr (std::is_same_v<T, ContextUpdateEvent>) {
          payload->Set("update_id", Identifier("context", value.update_id));
          payload->Set("status", ContextStatusName(value.status));
          payload->Set("message", value.diagnostic);
          payload->Set("backend_callback_trace_node_id",
                       Identifier("trace-node",
                                  value.backend_callback_trace_node_id));
        } else if constexpr (std::is_same_v<T, NoMatch>) {
          if (value.audio_start_frame.has_value() !=
              value.audio_end_frame.has_value()) {
            return Invalid("No-match timing must be paired.");
          }
          payload->Set("reason", NoMatchReasonName(value.reason));
          payload->Set("backend_callback_trace_node_id",
                       Identifier("trace-node",
                                  value.backend_callback_trace_node_id));
          if (value.audio_start_frame.has_value()) {
            payload->Set("audio_session_start_frame",
                         Decimal(*value.audio_start_frame));
            payload->Set("audio_session_end_frame",
                         Decimal(*value.audio_end_frame));
          }
        } else if constexpr (std::is_same_v<T, SegmentBoundary>) {
          payload->Set("segment_id", Identifier("segment", value.segment_id));
          payload->Set("last_revision", Decimal(value.last_revision));
          payload->Set("reason", BoundaryReasonName(value.reason));
          payload->Set("next_session_frame",
                       Decimal(value.next_session_frame));
        } else if constexpr (std::is_same_v<T, StreamingError>) {
          payload->Set("scope", ErrorScopeName(value.scope));
          payload->Set("code", ErrorCodeName(value.code));
          payload->Set("message", value.diagnostic);
          payload->Set("terminates_surface", value.terminates_surface);
          payload->Set("terminates_session", value.terminates_session);
          if (event.envelope.surface_id != 0) {
            payload->Set("affected_surface_id",
                         Identifier("surface", event.envelope.surface_id));
          }
          if (value.source_error_policy.has_value()) {
            payload->Set("source_error_policy",
                         SourceErrorPolicyName(*value.source_error_policy));
          }
          if (value.translation_request.has_value()) {
            payload->Set("translation_request",
                         TranslationRequestValue(*value.translation_request));
          }
          base::ListValue ranges;
          if (!AppendSourceRanges(value.source_ranges, &ranges)) {
            return Invalid("Error source range is invalid.");
          }
          payload->Set("error_source_ranges", std::move(ranges));
        } else if constexpr (std::is_same_v<T, CompletionEvent>) {
          payload->Set("scope", ScopeName(value.scope));
          payload->Set("reason", CompletionReasonName(value.reason));
          payload->Set("success_class", SuccessClassName(value.success_class));
          payload->Set("initiating_actor",
                       CompletionActorName(value.initiating_actor));
          if (value.terminal_error_event_id.has_value()) {
            payload->Set("terminal_error_event_id",
                         Identifier("event", *value.terminal_error_event_id));
          }
          if (value.timeout_kind.has_value()) {
            payload->Set("timeout_kind", TimeoutKindName(*value.timeout_kind));
          }
          if (value.cutoff_session_frame.has_value()) {
            payload->Set("cutoff_session_frame",
                         Decimal(*value.cutoff_session_frame));
          }
          if (value.source_error_policy.has_value()) {
            payload->Set("source_error_policy",
                         SourceErrorPolicyName(*value.source_error_policy));
          }
          base::ListValue accepted;
          if (!AppendSourceRanges(value.accepted_source_ranges, &accepted)) {
            return Invalid("Completion accepted source range is invalid.");
          }
          payload->Set("accepted_ranges", std::move(accepted));
          payload->Set("all_accepted_audio_submitted",
                       value.all_accepted_audio_submitted);
          payload->Set("final_recognition_observed",
                       value.final_result_observed);
          payload->Set("final_translation_abandoned",
                       value.final_translation_abandoned);
          payload->Set("normal_output_abandoned",
                       value.normal_output_abandoned);
          payload->Set("terminal_output_abandoned",
                       value.terminal_output_abandoned);
          if (value.abandonment_reason.has_value()) {
            payload->Set("abandonment_reason",
                         ErrorCodeName(*value.abandonment_reason));
          }
          if (value.last_recognition_segment_id.has_value()) {
            payload->Set("last_recognition_segment_id",
                         Identifier("segment",
                                    *value.last_recognition_segment_id));
          }
          payload->Set("last_sequence", Decimal(value.last_sequence));
          base::ListValue discarded;
          if (!AppendSourceRanges(value.discarded_source_ranges, &discarded)) {
            return Invalid("Completion discarded source range is invalid.");
          }
          payload->Set("discarded_ranges", std::move(discarded));
        }
        return {};
      },
      event.payload);
}

}  // namespace

TypeValidationResult EncodeCanonicalEventNdjson(const CanonicalEvent& event,
                                                std::string* record) {
  if (!record) {
    return Invalid("NDJSON output pointer is null.");
  }
  record->clear();
  if (event.envelope.event_id == 0 || event.envelope.session_id == 0 ||
      event.envelope.session_sequence == 0 ||
      event.envelope.trace_graph_id == 0) {
    return Invalid("Canonical envelope identifiers and sequence must be nonzero.");
  }
  if ((event.envelope.surface_id == 0) !=
      (event.envelope.surface_sequence == 0)) {
    return Invalid("Surface identifier and sequence presence disagree.");
  }
  if (CanonicalKindForPayload(event.payload) != event.envelope.kind) {
    return Invalid("Canonical kind does not match its payload.");
  }
  if ((event.envelope.attribution_status == AttributionStatus::kUnavailable) !=
      event.envelope.source_ranges.empty()) {
    return Invalid(
        "Source ranges must be empty exactly when attribution is unavailable.");
  }

  base::DictValue root;
  root.Set("schema_version", 1);
  root.Set("kind", CanonicalKindName(event.envelope.kind));
  root.Set("event_id", Identifier("event", event.envelope.event_id));
  root.Set("session_id", Identifier("session", event.envelope.session_id));
  if (event.envelope.surface_id != 0) {
    root.Set("surface_id",
             Identifier("surface", event.envelope.surface_id));
  }
  root.Set("session_sequence", Decimal(event.envelope.session_sequence));
  if (event.envelope.surface_id != 0) {
    root.Set("surface_sequence", Decimal(event.envelope.surface_sequence));
  }
  base::ListValue ranges;
  if (!AppendSourceRanges(event.envelope.source_ranges, &ranges)) {
    return Invalid("Canonical envelope source range is invalid.");
  }
  root.Set("source_ranges", std::move(ranges));
  root.Set("attribution_status",
           AttributionName(event.envelope.attribution_status));
  root.Set("event_created_at_ns",
           Decimal(event.envelope.event_created_at_ns));
  root.Set("trace_graph_id",
           Identifier("trace", event.envelope.trace_graph_id));

  base::DictValue payload;
  TypeValidationResult payload_result = EncodePayload(event, &payload);
  if (!payload_result.ok()) {
    return payload_result;
  }
  root.Set("payload", std::move(payload));
  if (!base::JSONWriter::Write(root, record)) {
    record->clear();
    return Invalid("Canonical event contains invalid UTF-8 or JSON data.");
  }
  record->push_back('\n');
  return {};
}

}  // namespace speech_harness
