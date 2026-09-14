#ifndef TOOLS_SPEECH_HARNESS_STREAMING_TYPES_H_
#define TOOLS_SPEECH_HARNESS_STREAMING_TYPES_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace speech_harness {

using SessionId = uint64_t;
using SurfaceId = uint64_t;
using EventId = uint64_t;
using SegmentId = uint64_t;
using TraceGraphId = uint64_t;
using TraceNodeId = uint64_t;
using SourceEpochId = uint64_t;
using SessionFrameIndex = uint64_t;
using BackendStreamId = uint64_t;
using ContextUpdateId = uint64_t;
using TranslationRequestId = uint64_t;
using TranslationGeneration = uint64_t;
using LanguageGeneration = uint64_t;
using Sha256Digest = std::array<uint8_t, 32>;

struct TranslationRequestToken {
  TranslationRequestId request_id = 0;
  uint32_t attempt = 0;

  bool operator==(const TranslationRequestToken&) const = default;
};

// Stable semantic identity for one caption revision submitted downstream for
// translation. The digest records provenance; cache hits still compare the
// exact retained source bytes rather than trusting the digest alone.
struct TranslationRequestKey {
  SurfaceId surface_id = 0;
  SegmentId translated_segment_id = 0;
  TranslationGeneration translation_generation = 0;
  LanguageGeneration source_language_generation = 0;
  LanguageGeneration target_language_generation = 0;
  EventId source_caption_event_id = 0;
  SegmentId source_caption_segment_id = 0;
  uint64_t source_caption_revision = 0;
  Sha256Digest source_text_sha256{};
  std::string source_language;
  std::string target_language;

  bool operator==(const TranslationRequestKey&) const = default;
};

struct BackendStreamToken {
  BackendStreamId stream_id = 0;
  uint64_t generation = 0;

  bool operator==(const BackendStreamToken&) const = default;
};

inline constexpr uint32_t kMaxPcmSampleRateHz = 768000;
inline constexpr uint32_t kMaxPcmChannelCount = 32;

enum class PcmSampleFormat {
  kUnknown,
  kS16Le,
};

enum class PcmChannelLayout {
  kUnknown,
  kMono,
  kStereo,
};

struct PcmStreamDescriptor {
  PcmSampleFormat sample_format = PcmSampleFormat::kUnknown;
  uint32_t sample_rate_hz = 0;
  uint32_t channel_count = 0;
  PcmChannelLayout channel_layout = PcmChannelLayout::kUnknown;

  bool operator==(const PcmStreamDescriptor&) const = default;
};

enum class CaptureClockKind {
  kProcessMonotonic,
  kExternalMonotonic,
};

struct ClockCorrelation {
  int64_t producer_time_ns = 0;
  int64_t process_time_ns = 0;
  uint64_t max_uncertainty_ns = 0;
};

struct SourceEpochTiming {
  std::optional<CaptureClockKind> capture_clock;
  std::optional<std::string> external_clock_id;
  std::optional<ClockCorrelation> clock_correlation;
  std::optional<uint64_t> timestamp_jitter_tolerance_ns;
};

struct PcmAudioFrame {
  SourceEpochId source_epoch = 0;
  uint64_t first_frame_index = 0;
  uint64_t frame_count = 0;
  // Immutable interleaved storage supports all-or-nothing ingress ownership and
  // later zero-copy fanout. An accepted ingress call clears the caller's
  // shared_ptr; backpressure and errors leave it untouched.
  std::shared_ptr<const std::vector<int16_t>> samples;
  std::optional<int64_t> capture_time_ns;
};

struct SourceRange {
  SourceEpochId source_epoch = 0;
  uint64_t first_epoch_frame = 0;
  uint64_t end_epoch_frame = 0;
  SessionFrameIndex first_session_frame = 0;
  SessionFrameIndex end_session_frame = 0;
  std::optional<int64_t> capture_start_ns;
  std::optional<int64_t> capture_end_ns;
  std::optional<uint64_t> capture_uncertainty_ns;
};

// A source range that was rejected before ingress acceptance and therefore has
// no session-frame attribution. It is observable source loss, not accepted or
// discarded session audio.
struct ExternalSourceRange {
  SourceEpochId source_epoch = 0;
  uint64_t first_epoch_frame = 0;
  uint64_t end_epoch_frame = 0;
  std::optional<int64_t> capture_start_ns;
  std::optional<int64_t> capture_end_ns;
};

enum class TypeValidationStatus {
  kValid,
  kInvalidArgument,
  kUnsupported,
};

struct TypeValidationResult {
  TypeValidationStatus status = TypeValidationStatus::kValid;
  std::string diagnostic;

  bool ok() const { return status == TypeValidationStatus::kValid; }
};

TypeValidationResult ValidatePcmDescriptorStructure(
    const PcmStreamDescriptor& descriptor);
TypeValidationResult ValidateV1PcmCapabilities(
    const PcmStreamDescriptor& descriptor);
TypeValidationResult ValidateSourceEpochTiming(
    const SourceEpochTiming& timing);
TypeValidationResult ValidatePcmAudioFrame(
    const PcmStreamDescriptor& descriptor,
    const SourceEpochTiming& timing,
    const PcmAudioFrame& frame);

enum class RecognitionQuality {
  kCommand,
  kDictation,
  kConversation,
};

enum class OnDevicePreference {
  kNoPreference,
  kPreferOnDevice,
  kRequireOnDevice,
};

struct RecognitionPhrase {
  std::string text;
  float boost = 1.0f;
};

struct RecognitionContext {
  std::vector<RecognitionPhrase> phrases;
};

struct RecognitionContextUpdate {
  ContextUpdateId update_id = 0;
  RecognitionContext context;
  bool fail_closed = true;
};

TypeValidationResult ValidateRecognitionContext(
    const RecognitionContext& context);
TypeValidationResult ValidateLanguageTag(std::string_view language);

enum class ContextUpdateStatus {
  kApplied,
  // The backend accepted the update, but its ABI provides no model-level
  // acknowledgement. Ordering barriers may resume without claiming success.
  kSubmitted,
  kRejected,
  kUnavailable,
};

struct ContextUpdateResult {
  ContextUpdateId update_id = 0;
  ContextUpdateStatus status = ContextUpdateStatus::kUnavailable;
  std::string diagnostic;
};

struct RecognitionBackendOptions {
  PcmStreamDescriptor pcm;
  std::string primary_language;
  bool continuous = true;
  bool interim_results = true;
  uint32_t max_alternatives = 1;
  RecognitionQuality quality = RecognitionQuality::kCommand;
  bool enable_formatting = true;
  bool mask_offensive_words = false;
  OnDevicePreference on_device = OnDevicePreference::kNoPreference;
  bool allow_cloud_fallback = true;
  RecognitionContext initial_context;
};

struct RecognitionHypothesis {
  std::string text;
  std::optional<float> confidence;
};

enum class BackendEndpointReason {
  kNone,
  kExplicitEndOfAudio,
  kSingleUtteranceFinal,
  kSingleUtteranceNoMatch,
};

struct BackendRecognitionResult {
  std::vector<RecognitionHypothesis> hypotheses;
  bool is_final = false;
  bool stream_terminal = false;
  BackendEndpointReason endpoint_reason = BackendEndpointReason::kNone;
  std::optional<SessionFrameIndex> audio_start_frame;
  std::optional<SessionFrameIndex> audio_end_frame;
  std::vector<SourceRange> source_ranges;
};

enum class LanguageApplicationStatus {
  kNotRequested,
  kApplied,
  kRejected,
  kUnavailable,
};

enum class BackendNoMatchReason {
  kNoHypothesis,
  kBackendNoMatch,
};

struct BackendNoMatchEvent {
  BackendNoMatchReason reason = BackendNoMatchReason::kNoHypothesis;
  std::optional<SessionFrameIndex> audio_start_frame;
  std::optional<SessionFrameIndex> audio_end_frame;
  std::vector<SourceRange> source_ranges;
};

enum class LanguageConfidenceLevel {
  kUnknown,
  kLow,
  kMedium,
  kHigh,
};

struct BackendLanguageUpdate {
  std::string language;
  // Numeric confidence is reserved for backends that report a calibrated
  // probability. SODA's categorical value is preserved separately.
  std::optional<float> confidence;
  std::optional<LanguageConfidenceLevel> confidence_level;
  LanguageApplicationStatus application_status =
      LanguageApplicationStatus::kNotRequested;
  std::optional<SessionFrameIndex> applies_from_frame;
};

bool BackendResultHasNoHypothesis(
    const BackendRecognitionResult& result);
TypeValidationResult ValidateBackendRecognitionResult(
    const BackendRecognitionResult& result);
TypeValidationResult ValidateBackendResultCallback(
    const std::vector<BackendRecognitionResult>& results);
TypeValidationResult ValidateBackendNoMatch(
    const BackendNoMatchEvent& no_match);
TypeValidationResult ValidateBackendLanguageUpdate(
    const BackendLanguageUpdate& update);

enum class SourceErrorPolicy {
  kAbortSession,
  kDrainThenAwaitReconnect,
  kEndEpochImmediately,
};

enum class ErrorScope {
  kSource,
  kRecognition,
  kBackend,
  kCaption,
  kTranslation,
  kOutput,
  kSession,
};

enum class ErrorCode {
  kNoSpeech,
  kAborted,
  kAudioCapture,
  kNetwork,
  kNotAllowed,
  kServiceNotAllowed,
  kBadGrammar,
  kLanguageNotSupported,
  kPhrasesNotSupported,
  kInvalidArgument,
  kCapabilityUnsupported,
  kContextUpdateRejected,
  kMalformedPcm,
  kSourceDescriptorMismatch,
  kSourceIoFailed,
  kSourceDisconnected,
  kSourceAdapterStartupFailed,
  kReconnectTimeout,
  kBackpressureOverflow,
  kBackendStartupFailed,
  kBackendDisconnected,
  kBackendStallTimeout,
  kBackendCallbackOverflow,
  kBackendResultProtocolError,
  kUnexpectedBackendStop,
  kBackendTextEncoding,
  kFinalizationTimeout,
  kCaptionSegmentLimit,
  kTranslationQueueOverflow,
  kTranslatorFailed,
  kTranslatorTextEncoding,
  kOutputStartupFailed,
  kOutputOverflow,
  kOutputDisconnected,
  kOutputWriteFailed,
  kOutputDeadline,
};

struct BackendError {
  ErrorCode code = ErrorCode::kBackendResultProtocolError;
  std::string diagnostic;
};

struct StreamingError {
  ErrorScope scope = ErrorScope::kSession;
  ErrorCode code = ErrorCode::kInvalidArgument;
  std::string diagnostic;
  bool terminates_surface = false;
  bool terminates_session = false;
  std::optional<SourceErrorPolicy> source_error_policy;
  std::optional<TranslationRequestKey> translation_request;
  std::vector<SourceRange> source_ranges;
};

enum class BackendStopReason {
  kEndOfAudio,
  kStreamTerminal,
  kAborted,
  kError,
  kDisconnected,
};

struct BackendStopEvent {
  BackendStopReason reason = BackendStopReason::kError;
  BackendEndpointReason endpoint_reason = BackendEndpointReason::kNone;
};

enum class AudioSubmitStatus {
  kAccepted,
  kBackpressured,
  kClosed,
  kInvalid,
  kProtocolError,
};

struct AudioSubmitResult {
  AudioSubmitStatus status = AudioSubmitStatus::kInvalid;
  uint64_t required_frames = 0;
  uint64_t writable_frames = 0;
  std::string diagnostic;
};

enum class BackendCommandStatus {
  kAccepted,
  kClosed,
  kUnsupported,
  kProtocolError,
};

struct BackendCommandResult {
  BackendCommandStatus status = BackendCommandStatus::kProtocolError;
  std::string diagnostic;
};

enum class EndOfAudioStatus {
  kAccepted,
  kClosed,
  kProtocolError,
};

struct EndOfAudioResult {
  EndOfAudioStatus status = EndOfAudioStatus::kProtocolError;
  std::string diagnostic;
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_STREAMING_TYPES_H_
