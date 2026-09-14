#include "tools/speech_harness/web_speech_result_projection.h"

#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

CanonicalEvent RecognitionEvent(EventId event_id,
                                SegmentId segment_id,
                                uint64_t revision,
                                bool is_final,
                                std::string text,
                                SessionFrameIndex first_frame,
                                SessionFrameIndex end_frame) {
  CanonicalEvent event;
  event.envelope.event_id = event_id;
  event.envelope.session_id = 1;
  event.envelope.surface_id = 7;
  event.envelope.session_sequence = event_id;
  event.envelope.surface_sequence = event_id;
  event.envelope.attribution_status = AttributionStatus::kComplete;
  event.envelope.event_created_at_ns = 1000 + static_cast<int64_t>(event_id);
  event.envelope.trace_graph_id = 90 + event_id;
  event.envelope.source_ranges.push_back(
      {1, first_frame, end_frame, first_frame, end_frame, std::nullopt,
       std::nullopt, std::nullopt});
  event.envelope.kind = CanonicalEventKind::kRecognitionUpdate;
  RecognitionUpdate update;
  update.segment_id = segment_id;
  update.revision = revision;
  update.is_final = is_final;
  update.hypotheses.push_back({std::move(text), 0.75f});
  update.hypotheses.push_back({"alternate", std::nullopt});
  update.audio_start_frame = first_frame;
  update.audio_end_frame = end_frame;
  update.backend_callback_trace_node_id = 700 + event_id;
  event.payload = std::move(update);
  return event;
}

CanonicalEvent BoundaryEvent(EventId event_id,
                             SegmentId segment_id,
                             uint64_t last_revision,
                             SessionFrameIndex next_frame) {
  CanonicalEvent event;
  event.envelope.event_id = event_id;
  event.envelope.kind = CanonicalEventKind::kSegmentBoundary;
  SegmentBoundary boundary;
  boundary.segment_id = segment_id;
  boundary.last_revision = last_revision;
  boundary.next_session_frame = next_frame;
  event.payload = boundary;
  return event;
}

bool RetainsFinalsAndReplacesOnlyTheProvisionalTail() {
  WebSpeechResultProjection projection({8, 64 * 1024});
  TEST_CHECK(projection.configuration_validation().ok());

  CanonicalEvent first = RecognitionEvent(1, 1, 1, false, "hel", 0, 4);
  WebSpeechProjectionUpdate applied = projection.Apply(first);
  TEST_CHECK(applied.status == WebSpeechProjectionStatus::kUpdated);
  TEST_CHECK(applied.result_event->session_id == 1);
  TEST_CHECK(applied.result_event->surface_id == 7);
  TEST_CHECK(applied.result_event->result_index == 0);
  TEST_CHECK(applied.result_event->source_event_id == 1);
  TEST_CHECK(applied.result_event->source_event_created_at_ns == 1001);
  TEST_CHECK(applied.result_event->trace_graph_id == 91);
  const std::shared_ptr<const WebSpeechResultListEvent> first_snapshot =
      applied.result_event;
  TEST_CHECK(projection.results().size() == 1);
  TEST_CHECK(projection.results()[0]->session_id == 1);
  TEST_CHECK(projection.results()[0]->surface_id == 7);
  TEST_CHECK(projection.results()[0]->hypotheses.size() == 2);
  TEST_CHECK(projection.results()[0]->hypotheses[0].confidence == 0.75f);
  TEST_CHECK(projection.results()[0]->audio_start_frame == 0);
  TEST_CHECK(projection.results()[0]->audio_end_frame == 4);
  TEST_CHECK(projection.results()[0]->source_ranges.size() == 1);

  applied = projection.Apply(
      RecognitionEvent(2, 1, 2, false, "hello", 0, 5));
  TEST_CHECK(applied.status == WebSpeechProjectionStatus::kUpdated);
  TEST_CHECK(applied.result_event->result_index == 0);
  TEST_CHECK(projection.results().size() == 1);
  TEST_CHECK(projection.results()[0]->hypotheses[0].text == "hello");
  TEST_CHECK(first_snapshot->results[0]->hypotheses[0].text == "hel");
  TEST_CHECK(first_snapshot->results[0]->backend_callback_trace_node_id == 701);

  applied = projection.Apply(
      RecognitionEvent(3, 1, 3, true, "hello", 0, 5));
  TEST_CHECK(applied.status == WebSpeechProjectionStatus::kUpdated);
  TEST_CHECK(applied.result_event->result_index == 0);
  TEST_CHECK(projection.results()[0]->is_final);

  applied = projection.Apply(
      RecognitionEvent(4, 2, 1, true, "world", 5, 9));
  TEST_CHECK(applied.status == WebSpeechProjectionStatus::kUpdated);
  TEST_CHECK(applied.result_event->result_index == 1);
  TEST_CHECK(projection.results().size() == 2);
  TEST_CHECK(projection.results()[0]->hypotheses[0].text == "hello");
  TEST_CHECK(projection.results()[1]->hypotheses[0].text == "world");

  applied = projection.Apply(
      RecognitionEvent(5, 3, 1, false, "again", 9, 12));
  TEST_CHECK(applied.status == WebSpeechProjectionStatus::kUpdated);
  TEST_CHECK(applied.result_event->result_index == 2);
  TEST_CHECK(projection.results().size() == 3);
  TEST_CHECK(!projection.results()[2]->is_final);
  return true;
}

bool SourceDiscontinuityDropsOnlyTheCurrentProvisionalTail() {
  WebSpeechResultProjection projection({4, 32 * 1024});
  WebSpeechProjectionUpdate first = projection.Apply(
      RecognitionEvent(1, 1, 1, false, "before", 0, 4));
  TEST_CHECK(first.status == WebSpeechProjectionStatus::kUpdated);
  const std::shared_ptr<const WebSpeechResultListEvent> snapshot =
      first.result_event;

  WebSpeechProjectionUpdate boundary =
      projection.Apply(BoundaryEvent(2, 1, 1, 4));
  TEST_CHECK(boundary.status ==
             WebSpeechProjectionStatus::kBoundaryApplied);
  TEST_CHECK(!boundary.result_event);
  TEST_CHECK(projection.results().empty());

  WebSpeechProjectionUpdate after = projection.Apply(
      RecognitionEvent(3, 2, 1, false, "after", 4, 8));
  TEST_CHECK(after.status == WebSpeechProjectionStatus::kUpdated);
  TEST_CHECK(after.result_event->result_index == 0);
  TEST_CHECK(projection.results().size() == 1);
  TEST_CHECK(projection.results()[0]->hypotheses[0].text == "after");
  TEST_CHECK(snapshot->results[0]->hypotheses[0].text == "before");
  return true;
}

bool AcceptsUniqueNonMonotonicSegmentIds() {
  WebSpeechResultProjection projection({2, 16 * 1024});
  TEST_CHECK(projection.Apply(
                 RecognitionEvent(1, 10, 1, true, "ten", 0, 1))
                 .status == WebSpeechProjectionStatus::kUpdated);
  WebSpeechProjectionUpdate applied = projection.Apply(
      RecognitionEvent(2, 3, 1, true, "three", 1, 2));
  TEST_CHECK(applied.status == WebSpeechProjectionStatus::kUpdated);
  TEST_CHECK(applied.result_event->result_index == 1);
  TEST_CHECK(projection.results().size() == 2);
  return true;
}

bool AcceptsFinalAfterSuppressedInterimRevisions() {
  WebSpeechResultProjection projection({2, 16 * 1024});
  WebSpeechProjectionUpdate applied = projection.Apply(
      RecognitionEvent(1, 1, 7, true, "final only", 0, 8));
  TEST_CHECK(applied.status == WebSpeechProjectionStatus::kUpdated);
  TEST_CHECK(applied.result_event->result_index == 0);
  TEST_CHECK(projection.results().size() == 1);
  TEST_CHECK(projection.results()[0]->revision == 7);
  TEST_CHECK(projection.results()[0]->is_final);
  return true;
}

bool InvalidRevisionOrFinalMutationIsAtomic() {
  WebSpeechResultProjection projection({4, 32 * 1024});
  TEST_CHECK(projection.Apply(
                 RecognitionEvent(1, 1, 1, false, "partial", 0, 2))
                 .status == WebSpeechProjectionStatus::kUpdated);
  const size_t retained_before = projection.retained_bytes();
  WebSpeechProjectionUpdate rejected = projection.Apply(
      RecognitionEvent(2, 1, 1, false, "duplicate", 0, 2));
  TEST_CHECK(rejected.status == WebSpeechProjectionStatus::kInvalid);
  TEST_CHECK(projection.results().size() == 1);
  TEST_CHECK(projection.results()[0]->hypotheses[0].text == "partial");
  TEST_CHECK(projection.retained_bytes() == retained_before);

  TEST_CHECK(projection.Apply(
                 RecognitionEvent(3, 1, 2, true, "sealed", 0, 2))
                 .status == WebSpeechProjectionStatus::kUpdated);
  rejected = projection.Apply(
      RecognitionEvent(4, 1, 3, true, "changed", 0, 2));
  TEST_CHECK(rejected.status == WebSpeechProjectionStatus::kInvalid);
  TEST_CHECK(projection.results().size() == 1);
  TEST_CHECK(projection.results()[0]->hypotheses[0].text == "sealed");

  CanonicalEvent language;
  language.envelope.event_id = 5;
  language.envelope.kind = CanonicalEventKind::kLanguageUpdate;
  LanguageUpdate language_update;
  language_update.language = "en-US";
  language.payload = std::move(language_update);
  TEST_CHECK(projection.Apply(language).status ==
             WebSpeechProjectionStatus::kIgnored);
  return true;
}

bool CountAndByteBoundsFailWithoutChangingResults() {
  WebSpeechResultProjection count_projection({2, 32 * 1024});
  TEST_CHECK(count_projection.Apply(
                 RecognitionEvent(1, 1, 1, true, "one", 0, 1))
                 .status == WebSpeechProjectionStatus::kUpdated);
  TEST_CHECK(count_projection.Apply(
                 RecognitionEvent(2, 2, 1, true, "two", 1, 2))
                 .status == WebSpeechProjectionStatus::kUpdated);
  const size_t retained_before = count_projection.retained_bytes();
  TEST_CHECK(count_projection.Apply(
                 RecognitionEvent(3, 3, 1, true, "three", 2, 3))
                 .status == WebSpeechProjectionStatus::kOverflow);
  TEST_CHECK(count_projection.results().size() == 2);
  TEST_CHECK(count_projection.retained_bytes() == retained_before);

  WebSpeechResultProjection byte_projection(
      {1, sizeof(WebSpeechProjectedResult) + 128});
  TEST_CHECK(byte_projection.configuration_validation().ok());
  TEST_CHECK(byte_projection.Apply(RecognitionEvent(
                 1, 1, 1, true, std::string(256, 'x'), 0, 1))
                 .status == WebSpeechProjectionStatus::kOverflow);
  TEST_CHECK(byte_projection.results().empty());

  WebSpeechResultProjection invalid({0, 1024});
  TEST_CHECK(!invalid.configuration_validation().ok());
  TEST_CHECK(invalid.Apply(RecognitionEvent(1, 1, 1, true, "x", 0, 1))
                 .status == WebSpeechProjectionStatus::kInvalid);
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"RetainsFinalsAndReplacesOnlyTheProvisionalTail",
       &RetainsFinalsAndReplacesOnlyTheProvisionalTail},
      {"SourceDiscontinuityDropsOnlyTheCurrentProvisionalTail",
       &SourceDiscontinuityDropsOnlyTheCurrentProvisionalTail},
      {"AcceptsUniqueNonMonotonicSegmentIds",
       &AcceptsUniqueNonMonotonicSegmentIds},
      {"AcceptsFinalAfterSuppressedInterimRevisions",
       &AcceptsFinalAfterSuppressedInterimRevisions},
      {"InvalidRevisionOrFinalMutationIsAtomic",
       &InvalidRevisionOrFinalMutationIsAtomic},
      {"CountAndByteBoundsFailWithoutChangingResults",
       &CountAndByteBoundsFailWithoutChangingResults},
  };
  int failures = 0;
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      ++failures;
    }
  }
  if (failures == 0) {
    std::cout << "Passed " << std::size(tests)
              << " Web Speech result projection tests." << std::endl;
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace
}  // namespace speech_harness

int main() {
  return speech_harness::RunTests();
}
