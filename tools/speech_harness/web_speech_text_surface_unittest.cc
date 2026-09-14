#include "tools/speech_harness/web_speech_text_surface.h"

#include <iostream>
#include <iterator>
#include <memory>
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

class RecordingClient final : public WebSpeechTextSurfaceClient {
 public:
  SinkDeliveryResult OnWebSpeechResult(
      std::shared_ptr<const WebSpeechResultListEvent> event) override {
    results.push_back(std::move(event));
    return result_delivery;
  }

  SinkDeliveryResult OnCanonicalControlEvent(
      std::shared_ptr<const CanonicalEvent> event) override {
    controls.push_back(std::move(event));
    return control_delivery;
  }

  SinkDeliveryResult result_delivery = SinkDeliveryResult::kDelivered;
  SinkDeliveryResult control_delivery = SinkDeliveryResult::kDelivered;
  std::vector<std::shared_ptr<const WebSpeechResultListEvent>> results;
  std::vector<std::shared_ptr<const CanonicalEvent>> controls;
};

std::shared_ptr<const CanonicalEvent> RecognitionEvent(EventId event_id,
                                                       SegmentId segment_id,
                                                       uint64_t revision,
                                                       bool is_final,
                                                       std::string text) {
  auto event = std::make_shared<CanonicalEvent>();
  event->envelope.event_id = event_id;
  event->envelope.session_id = 1;
  event->envelope.surface_id = 2;
  event->envelope.session_sequence = event_id;
  event->envelope.surface_sequence = event_id;
  event->envelope.event_created_at_ns = 100 + event_id;
  event->envelope.kind = CanonicalEventKind::kRecognitionUpdate;
  RecognitionUpdate update;
  update.segment_id = segment_id;
  update.revision = revision;
  update.is_final = is_final;
  update.hypotheses.push_back({std::move(text), 0.8f});
  update.hypotheses.push_back({"alternative", std::nullopt});
  update.audio_start_frame = 0;
  update.audio_end_frame = event_id;
  event->payload = std::move(update);
  return event;
}

std::shared_ptr<const CanonicalEvent> BoundaryEvent(EventId event_id,
                                                    SegmentId segment_id,
                                                    uint64_t revision) {
  auto event = std::make_shared<CanonicalEvent>();
  event->envelope.event_id = event_id;
  event->envelope.kind = CanonicalEventKind::kSegmentBoundary;
  SegmentBoundary boundary;
  boundary.segment_id = segment_id;
  boundary.last_revision = revision;
  boundary.next_session_frame = event_id;
  event->payload = boundary;
  return event;
}

template <typename Payload>
std::shared_ptr<const CanonicalEvent> ControlEvent(EventId event_id,
                                                   CanonicalEventKind kind,
                                                   Payload payload) {
  auto event = std::make_shared<CanonicalEvent>();
  event->envelope.event_id = event_id;
  event->envelope.kind = kind;
  event->payload = std::move(payload);
  return event;
}

bool ProjectsResultsAndKeepsPreviouslyDeliveredSnapshotsImmutable() {
  auto client = std::make_shared<RecordingClient>();
  WebSpeechTextSurface surface({4, 32 * 1024}, client);
  TEST_CHECK(surface.configuration_validation().ok());

  TEST_CHECK(surface.OnCanonicalEvent(
                 RecognitionEvent(1, 1, 1, false, "hel")) ==
             SinkDeliveryResult::kDelivered);
  TEST_CHECK(surface.OnCanonicalEvent(
                 RecognitionEvent(2, 1, 2, false, "hello")) ==
             SinkDeliveryResult::kDelivered);
  TEST_CHECK(client->results.size() == 2);
  TEST_CHECK(client->results[0]->result_index == 0);
  TEST_CHECK(client->results[0]->results[0]->hypotheses[0].text == "hel");
  TEST_CHECK(client->results[1]->results[0]->hypotheses[0].text == "hello");
  TEST_CHECK(client->controls.empty());
  return true;
}

bool ForwardsLanguageNoMatchErrorAndCompletionUnchanged() {
  auto client = std::make_shared<RecordingClient>();
  WebSpeechTextSurface surface({4, 32 * 1024}, client);

  LanguageUpdate language;
  language.language = "en-US";
  language.confidence = 0.9f;
  const auto language_event = ControlEvent(
      1, CanonicalEventKind::kLanguageUpdate, std::move(language));
  NoMatch no_match;
  const auto no_match_event =
      ControlEvent(2, CanonicalEventKind::kNoMatch, std::move(no_match));
  StreamingError error;
  error.code = ErrorCode::kNetwork;
  const auto error_event =
      ControlEvent(3, CanonicalEventKind::kError, std::move(error));
  CompletionEvent completion;
  completion.scope = EventScope::kSession;
  const auto completion_event =
      ControlEvent(4, CanonicalEventKind::kCompletion, std::move(completion));

  TEST_CHECK(surface.OnCanonicalEvent(language_event) ==
             SinkDeliveryResult::kDelivered);
  TEST_CHECK(surface.OnCanonicalEvent(no_match_event) ==
             SinkDeliveryResult::kDelivered);
  TEST_CHECK(surface.OnCanonicalEvent(error_event) ==
             SinkDeliveryResult::kDelivered);
  TEST_CHECK(surface.OnCanonicalEvent(completion_event) ==
             SinkDeliveryResult::kDelivered);
  TEST_CHECK(client->controls.size() == 4);
  TEST_CHECK(client->controls[0] == language_event);
  TEST_CHECK(client->controls[1] == no_match_event);
  TEST_CHECK(client->controls[2] == error_event);
  TEST_CHECK(client->controls[3] == completion_event);
  return true;
}

bool BoundaryClearsProvisionalStateAndRemainsObservable() {
  auto client = std::make_shared<RecordingClient>();
  WebSpeechTextSurface surface({4, 32 * 1024}, client);
  TEST_CHECK(surface.OnCanonicalEvent(
                 RecognitionEvent(1, 1, 1, false, "before")) ==
             SinkDeliveryResult::kDelivered);
  const auto boundary = BoundaryEvent(2, 1, 1);
  TEST_CHECK(surface.OnCanonicalEvent(boundary) ==
             SinkDeliveryResult::kDelivered);
  TEST_CHECK(client->controls.size() == 1);
  TEST_CHECK(client->controls[0] == boundary);
  TEST_CHECK(surface.projection_for_testing().results().empty());
  TEST_CHECK(surface.OnCanonicalEvent(
                 RecognitionEvent(3, 2, 1, false, "after")) ==
             SinkDeliveryResult::kDelivered);
  TEST_CHECK(client->results.back()->result_index == 0);
  return true;
}

bool ProjectionFailureAndClientFailureReachTheDispatcher() {
  auto client = std::make_shared<RecordingClient>();
  WebSpeechTextSurface bounded({1, sizeof(WebSpeechProjectedResult) + 128},
                               client);
  TEST_CHECK(bounded.configuration_validation().ok());
  TEST_CHECK(bounded.OnCanonicalEvent(
                 RecognitionEvent(1, 1, 1, true, std::string(512, 'x'))) ==
             SinkDeliveryResult::kFailed);
  TEST_CHECK(client->results.empty());

  WebSpeechTextSurface forwarding({2, 16 * 1024}, client);
  client->control_delivery = SinkDeliveryResult::kDisconnected;
  LifecycleEvent lifecycle;
  TEST_CHECK(forwarding.OnCanonicalEvent(ControlEvent(
                 2, CanonicalEventKind::kLifecycle, std::move(lifecycle))) ==
             SinkDeliveryResult::kDisconnected);
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"ProjectsResultsAndKeepsPreviouslyDeliveredSnapshotsImmutable",
       &ProjectsResultsAndKeepsPreviouslyDeliveredSnapshotsImmutable},
      {"ForwardsLanguageNoMatchErrorAndCompletionUnchanged",
       &ForwardsLanguageNoMatchErrorAndCompletionUnchanged},
      {"BoundaryClearsProvisionalStateAndRemainsObservable",
       &BoundaryClearsProvisionalStateAndRemainsObservable},
      {"ProjectionFailureAndClientFailureReachTheDispatcher",
       &ProjectionFailureAndClientFailureReachTheDispatcher},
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
              << " Web Speech text surface tests." << std::endl;
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace
}  // namespace speech_harness

int main() {
  return speech_harness::RunTests();
}
