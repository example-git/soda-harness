#include "tools/speech_harness/canonical_event_ndjson_encoder.h"

#include <array>
#include <iostream>
#include <limits>
#include <string>
#include <variant>
#include <vector>

#include "base/json/json_reader.h"

namespace speech_harness {
namespace {

#define TEST_CHECK(condition)                                                \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::cerr << __func__ << ":" << __LINE__ << ": check failed: "       \
                << #condition << std::endl;                                  \
      return false;                                                          \
    }                                                                        \
  } while (false)

CanonicalEvent MakeEvent(CanonicalEventPayload payload,
                         EventId event_id,
                         SurfaceId surface_id = 7) {
  CanonicalEvent event;
  event.envelope.event_id = event_id;
  event.envelope.session_id = 1;
  event.envelope.surface_id = surface_id;
  event.envelope.session_sequence = event_id;
  event.envelope.surface_sequence = surface_id == 0 ? 0 : event_id;
  event.envelope.attribution_status = AttributionStatus::kUnavailable;
  event.envelope.event_created_at_ns = 9000 + static_cast<int64_t>(event_id);
  event.envelope.kind = CanonicalKindForPayload(payload);
  event.envelope.trace_graph_id = event_id;
  event.payload = std::move(payload);
  return event;
}

bool EveryCurrentEventKindIsFramedAndParseable() {
  SourceEvent source;
  source.kind = SourceEventKind::kAttached;
  source.source_epoch = 1;
  source.reason = "source_attached";

  LifecycleEvent lifecycle;
  lifecycle.kind = LifecycleEventKind::kStarted;
  lifecycle.current_state = SessionCoordinatorState::kAcceptingAudio;

  RecognitionUpdate recognition;
  recognition.segment_id = 2;
  recognition.revision = 3;
  recognition.hypotheses.push_back({"hello\t\n\"world\" café", 0.75f});
  recognition.backend_callback_trace_node_id = 4;

  CaptionRevision caption;
  caption.caption_segment_id = 3;
  caption.revision = 2;
  caption.text = "hello world";
  caption.source_recognition_event_id = 3;
  caption.source_recognition_segment_id = 2;
  caption.source_recognition_revision = 3;
  caption.source_recognition_session_sequence = 3;
  caption.source_recognition_surface_sequence = 3;
  caption.source_recognition_event_created_at_ns = 9003;
  caption.backend_callback_trace_node_id = 4;

  TranslatedCaptionRevision translated;
  translated.translated_segment_id = 4;
  translated.translation_generation = 2;
  translated.source_caption_event_id = 4;
  translated.source_caption_segment_id = 3;
  translated.source_caption_revision = 2;
  translated.source_text_sha256.fill(0xab);
  translated.translated_revision = 1;
  translated.source_language = "en-US";
  translated.target_language = "es";
  translated.text = "hola mundo";

  LanguageUpdate language;
  language.language = "en-US";
  language.confidence = 0.8f;
  language.confidence_level = LanguageConfidenceLevel::kHigh;
  language.application_status = LanguageApplicationStatus::kApplied;

  ContextUpdateEvent context;
  context.update_id = 1;
  context.status = ContextUpdateStatus::kApplied;
  context.diagnostic = "applied";

  NoMatch no_match;
  no_match.reason = BackendNoMatchReason::kBackendNoMatch;

  SegmentBoundary boundary;
  boundary.segment_id = 4;
  boundary.last_revision = 2;
  boundary.reason = SegmentBoundaryReason::kLanguageGenerationChange;
  boundary.next_session_frame = 10;

  StreamingError error;
  error.scope = ErrorScope::kTranslation;
  error.code = ErrorCode::kTranslatorFailed;
  error.diagnostic = "provider failed";
  error.terminates_surface = true;

  CompletionEvent completion;
  completion.scope = EventScope::kSurface;
  completion.reason = CompletionReason::kErrorTerminated;
  completion.success_class = CompletionSuccessClass::kFailed;
  completion.initiating_actor = CompletionActor::kTranslator;
  completion.terminal_error_event_id = 10;
  completion.last_sequence = 11;

  std::vector<CanonicalEventPayload> payloads;
  payloads.emplace_back(std::move(source));
  payloads.emplace_back(std::move(lifecycle));
  payloads.emplace_back(std::move(recognition));
  payloads.emplace_back(std::move(caption));
  payloads.emplace_back(std::move(translated));
  payloads.emplace_back(std::move(language));
  payloads.emplace_back(std::move(context));
  payloads.emplace_back(std::move(no_match));
  payloads.emplace_back(std::move(boundary));
  payloads.emplace_back(std::move(error));
  payloads.emplace_back(std::move(completion));

  const std::array<const char*, 11> expected_kinds = {
      "source",          "lifecycle",      "recognition_update",
      "caption_revision", "translated_caption_revision",
      "language_update", "context_update", "no_match",
      "segment_boundary", "error",          "completion",
  };
  EventId event_id = 1;
  size_t kind_index = 0;
  for (CanonicalEventPayload& payload : payloads) {
    CanonicalEvent event = MakeEvent(std::move(payload), event_id++);
    std::string record;
    TEST_CHECK(EncodeCanonicalEventNdjson(event, &record).ok());
    TEST_CHECK(!record.empty() && record.back() == '\n');
    TEST_CHECK(record.find('\n') == record.size() - 1);
    std::optional<base::Value> parsed = base::JSONReader::Read(record, 0);
    TEST_CHECK(parsed.has_value() && parsed->is_dict());
    const base::DictValue& root = parsed->GetDict();
    TEST_CHECK(root.FindInt("schema_version") == 1);
    const std::string& expected_kind = expected_kinds[kind_index++];
    TEST_CHECK(*root.FindString("kind") == expected_kind);
    TEST_CHECK(*root.FindString("session_id") == "session-1");
    TEST_CHECK(root.FindString("event_id") != nullptr);
    TEST_CHECK(root.FindString("session_sequence") != nullptr);
    TEST_CHECK(root.FindString("surface_id") != nullptr);
    TEST_CHECK(root.FindString("surface_sequence") != nullptr);
    TEST_CHECK(root.FindList("source_ranges") != nullptr);
    TEST_CHECK(root.FindString("attribution_status") != nullptr);
    TEST_CHECK(root.FindString("event_created_at_ns") != nullptr);
    TEST_CHECK(root.FindString("trace_graph_id") != nullptr);
    const base::DictValue* encoded_payload = root.FindDict("payload");
    TEST_CHECK(encoded_payload != nullptr && !encoded_payload->empty());
    if (expected_kind == "language_update") {
      TEST_CHECK(*encoded_payload->FindString("confidence_level") == "high");
    }
  }
  return true;
}

bool PreservesIdentifiersRangesCausalityAndEscaping() {
  RecognitionUpdate recognition;
  recognition.segment_id = std::numeric_limits<uint64_t>::max();
  recognition.revision = std::numeric_limits<uint64_t>::max();
  recognition.hypotheses.push_back({"line1\nline2\t\"quoted\"", 1.0f});
  recognition.audio_start_frame = 100;
  recognition.audio_end_frame = 120;
  recognition.backend_callback_trace_node_id = 9;
  CanonicalEvent event = MakeEvent(
      std::move(recognition), std::numeric_limits<uint64_t>::max(), 5);
  event.envelope.session_sequence = std::numeric_limits<uint64_t>::max();
  event.envelope.surface_sequence = std::numeric_limits<uint64_t>::max();
  event.envelope.attribution_status = AttributionStatus::kComplete;
  event.envelope.source_ranges = {
      {1, 0, 10, 100, 110, 1000, 2000, 5},
      {2, 4, 14, 110, 120, std::nullopt, std::nullopt, std::nullopt},
  };

  std::string record;
  TEST_CHECK(EncodeCanonicalEventNdjson(event, &record).ok());
  TEST_CHECK(record.find("18446744073709551615") != std::string::npos);
  TEST_CHECK(record.find("line1\\nline2\\t\\\"quoted\\\"") !=
             std::string::npos);
  std::optional<base::Value> parsed = base::JSONReader::Read(record, 0);
  TEST_CHECK(parsed.has_value());
  const base::DictValue& root = parsed->GetDict();
  TEST_CHECK(*root.FindString("event_id") ==
             "event-18446744073709551615");
  TEST_CHECK(root.FindList("source_ranges")->size() == 2);
  TEST_CHECK(root.FindDict("payload") != nullptr);
  return true;
}

bool SourceGoldenFixtureAndOptionalsAreExact() {
  SourceEvent source;
  source.kind = SourceEventKind::kAttached;
  source.source_epoch = 1;
  source.reason = "source_attached";
  CanonicalEvent event = MakeEvent(std::move(source), 1);

  std::string record;
  TEST_CHECK(EncodeCanonicalEventNdjson(event, &record).ok());
  const std::string expected =
      "{\"attribution_status\":\"unavailable\","
      "\"event_created_at_ns\":\"9001\",\"event_id\":\"event-1\","
      "\"kind\":\"source\",\"payload\":{\"eof_policy\":"
      "\"stop_and_drain\",\"event_kind\":\"attached\",\"reason\":"
      "\"source_attached\",\"session_frame_boundary\":\"0\","
      "\"source_epoch\":\"1\",\"status\":\"clean\"},"
      "\"schema_version\":1,\"session_id\":\"session-1\","
      "\"session_sequence\":\"1\",\"source_ranges\":[],"
      "\"surface_id\":\"surface-7\",\"surface_sequence\":\"1\","
      "\"trace_graph_id\":\"trace-1\"}\n";
  TEST_CHECK(record == expected);

  std::optional<base::Value> parsed = base::JSONReader::Read(record, 0);
  TEST_CHECK(parsed.has_value());
  const base::DictValue& payload = *parsed->GetDict().FindDict("payload");
  TEST_CHECK(payload.Find("source_error_policy") == nullptr);
  TEST_CHECK(payload.Find("externally_discarded_range") == nullptr);
  return true;
}

bool MaximumTerminalEnvelopePreservesTypedAttribution() {
  CompletionEvent completion;
  completion.scope = EventScope::kSurface;
  completion.reason = CompletionReason::kTimeout;
  completion.terminal_error_event_id = std::numeric_limits<uint64_t>::max();
  completion.timeout_kind = TimeoutKind::kTranslation;
  completion.success_class = CompletionSuccessClass::kFailed;
  completion.initiating_actor = CompletionActor::kTranslator;
  completion.cutoff_session_frame = std::numeric_limits<uint64_t>::max();
  completion.source_error_policy = SourceErrorPolicy::kAbortSession;
  completion.accepted_source_ranges = {
      {1, 0, 10, 20, 30, 1000, 2000, 5},
      {2, 0, 20, 30, 50, std::nullopt, std::nullopt, std::nullopt},
  };
  completion.final_result_observed = true;
  completion.final_translation_abandoned = true;
  completion.normal_output_abandoned = true;
  completion.terminal_output_abandoned = true;
  completion.abandonment_reason = ErrorCode::kOutputDeadline;
  completion.last_recognition_segment_id =
      std::numeric_limits<uint64_t>::max();
  completion.last_sequence = std::numeric_limits<uint64_t>::max();
  completion.discarded_source_ranges = {
      {3, 0, 1, 50, 51, std::nullopt, std::nullopt, std::nullopt},
  };
  CanonicalEvent event = MakeEvent(
      std::move(completion), std::numeric_limits<uint64_t>::max(), 7);
  event.envelope.session_sequence = std::numeric_limits<uint64_t>::max();
  event.envelope.surface_sequence = std::numeric_limits<uint64_t>::max();

  std::string record;
  TEST_CHECK(EncodeCanonicalEventNdjson(event, &record).ok());
  std::optional<base::Value> parsed = base::JSONReader::Read(record, 0);
  TEST_CHECK(parsed.has_value());
  const base::DictValue& payload = *parsed->GetDict().FindDict("payload");
  TEST_CHECK(*payload.FindString("terminal_error_event_id") ==
             "event-18446744073709551615");
  TEST_CHECK(*payload.FindString("timeout_kind") == "translation");
  TEST_CHECK(*payload.FindString("source_error_policy") == "abort_session");
  TEST_CHECK(*payload.FindString("abandonment_reason") == "output_deadline");
  TEST_CHECK(*payload.FindString("last_recognition_segment_id") ==
             "segment-18446744073709551615");
  TEST_CHECK(payload.FindList("accepted_ranges")->size() == 2);
  TEST_CHECK(payload.FindList("discarded_ranges")->size() == 1);
  return true;
}

bool RejectsKindUtf8ConfidenceAndRangeViolations() {
  RecognitionUpdate recognition;
  recognition.segment_id = 1;
  recognition.revision = 1;
  recognition.hypotheses.push_back({"ok", 0.5f});
  CanonicalEvent event = MakeEvent(std::move(recognition), 1);
  std::string record;

  event.envelope.kind = CanonicalEventKind::kCompletion;
  TEST_CHECK(!EncodeCanonicalEventNdjson(event, &record).ok());
  event.envelope.kind = CanonicalEventKind::kRecognitionUpdate;
  std::get<RecognitionUpdate>(event.payload).hypotheses[0].text =
      std::string(1, static_cast<char>(0xff));
  TEST_CHECK(!EncodeCanonicalEventNdjson(event, &record).ok());
  std::get<RecognitionUpdate>(event.payload).hypotheses[0].text = "ok";
  std::get<RecognitionUpdate>(event.payload).hypotheses[0].confidence =
      std::numeric_limits<float>::infinity();
  TEST_CHECK(!EncodeCanonicalEventNdjson(event, &record).ok());
  std::get<RecognitionUpdate>(event.payload).hypotheses[0].confidence = 0.5f;
  event.envelope.attribution_status = AttributionStatus::kComplete;
  TEST_CHECK(!EncodeCanonicalEventNdjson(event, &record).ok());
  event.envelope.source_ranges = {{1, 5, 5, 0, 1}};
  TEST_CHECK(!EncodeCanonicalEventNdjson(event, &record).ok());
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  const char* name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"EveryCurrentEventKindIsFramedAndParseable",
       &EveryCurrentEventKindIsFramedAndParseable},
      {"PreservesIdentifiersRangesCausalityAndEscaping",
       &PreservesIdentifiersRangesCausalityAndEscaping},
      {"SourceGoldenFixtureAndOptionalsAreExact",
       &SourceGoldenFixtureAndOptionalsAreExact},
      {"MaximumTerminalEnvelopePreservesTypedAttribution",
       &MaximumTerminalEnvelopePreservesTypedAttribution},
      {"RejectsKindUtf8ConfidenceAndRangeViolations",
       &RejectsKindUtf8ConfidenceAndRangeViolations},
  };
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      return 1;
    }
  }
  std::cout << "Passed " << std::size(tests)
            << " canonical NDJSON encoder tests." << std::endl;
  return 0;
}

}  // namespace
}  // namespace speech_harness

int main() {
  return speech_harness::RunTests();
}
