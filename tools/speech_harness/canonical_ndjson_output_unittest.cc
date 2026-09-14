#include "tools/speech_harness/canonical_ndjson_output.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "base/posix/eintr_wrapper.h"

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

struct Pipe {
  int read_descriptor = -1;
  int write_descriptor = -1;

  ~Pipe() {
    if (read_descriptor >= 0) {
      HANDLE_EINTR(close(read_descriptor));
    }
    if (write_descriptor >= 0) {
      HANDLE_EINTR(close(write_descriptor));
    }
  }
};

bool CreatePipe(Pipe* pipe) {
  int descriptors[2] = {-1, -1};
  if (pipe2(descriptors, O_CLOEXEC | O_NONBLOCK) != 0) {
    return false;
  }
  pipe->read_descriptor = descriptors[0];
  pipe->write_descriptor = descriptors[1];
  return true;
}

CanonicalEvent MakeLifecycle(EventId event_id, SurfaceId surface_id) {
  LifecycleEvent lifecycle;
  lifecycle.kind = LifecycleEventKind::kStarted;
  lifecycle.current_state = SessionCoordinatorState::kAcceptingAudio;
  CanonicalEvent event;
  event.envelope.event_id = event_id;
  event.envelope.session_id = 1;
  event.envelope.surface_id = surface_id;
  event.envelope.session_sequence = event_id;
  event.envelope.surface_sequence = surface_id == 0 ? 0 : event_id;
  event.envelope.attribution_status = AttributionStatus::kUnavailable;
  event.envelope.event_created_at_ns = 1;
  event.envelope.kind = CanonicalEventKind::kLifecycle;
  event.envelope.trace_graph_id = event_id;
  event.payload = lifecycle;
  return event;
}

CanonicalEvent MakeRecognition(EventId event_id,
                               SurfaceId surface_id,
                               std::string text) {
  RecognitionUpdate update;
  update.segment_id = event_id;
  update.revision = 1;
  update.hypotheses.push_back({std::move(text), std::nullopt});
  update.backend_callback_trace_node_id = event_id;
  CanonicalEvent event;
  event.envelope.event_id = event_id;
  event.envelope.session_id = 1;
  event.envelope.surface_id = surface_id;
  event.envelope.session_sequence = event_id;
  event.envelope.surface_sequence = event_id;
  event.envelope.attribution_status = AttributionStatus::kUnavailable;
  event.envelope.event_created_at_ns = 1;
  event.envelope.kind = CanonicalEventKind::kRecognitionUpdate;
  event.envelope.trace_graph_id = event_id;
  event.payload = std::move(update);
  return event;
}

CanonicalNdjsonOutputResult Write(CanonicalNdjsonOutput* output,
                                  const CanonicalEvent& event,
                                  SurfaceId subscription_id,
                                  base::TimeDelta deadline = base::Seconds(1)) {
  return output->WriteEvent(event, subscription_id,
                            base::TimeTicks::Now() + deadline);
}

std::string ReadAvailable(int descriptor) {
  std::string result;
  std::array<char, 4096> bytes{};
  for (;;) {
    const ssize_t count =
        HANDLE_EINTR(read(descriptor, bytes.data(), bytes.size()));
    if (count > 0) {
      result.append(bytes.data(), static_cast<size_t>(count));
      continue;
    }
    break;
  }
  return result;
}

bool DeduplicatesSessionFanoutButPreservesSurfaceEvents() {
  Pipe pipe;
  TEST_CHECK(CreatePipe(&pipe));
  CanonicalNdjsonOutput output(pipe.write_descriptor, 64 * 1024, 8, {7, 8});
  CanonicalEvent session = MakeLifecycle(1, 0);
  TEST_CHECK(Write(&output, session, 7).ok());
  TEST_CHECK(Write(&output, session, 8).ok());
  TEST_CHECK(Write(&output, session, 7).ok());
  TEST_CHECK(Write(&output, MakeLifecycle(2, 7), 7).ok());
  TEST_CHECK(Write(&output, MakeLifecycle(3, 8), 8).ok());

  const std::string bytes = ReadAvailable(pipe.read_descriptor);
  TEST_CHECK(std::ranges::count(bytes, '\n') == 3);
  TEST_CHECK(bytes.find("\"event_id\":\"event-1\"") != std::string::npos);
  TEST_CHECK(bytes.find("\"surface_id\":\"surface-7\"") !=
             std::string::npos);
  TEST_CHECK(bytes.find("\"surface_id\":\"surface-8\"") !=
             std::string::npos);
  return true;
}

bool DeduplicationStateRetiresAfterAcknowledgement() {
  Pipe pipe;
  TEST_CHECK(CreatePipe(&pipe));
  CanonicalNdjsonOutput output(pipe.write_descriptor, 64 * 1024, 1, {7, 8});
  CanonicalEvent first = MakeLifecycle(1, 0);
  CanonicalEvent second = MakeLifecycle(2, 0);
  TEST_CHECK(Write(&output, first, 7).ok());
  TEST_CHECK(Write(&output, second, 7).status ==
             CanonicalNdjsonOutputStatus::kFailed);
  TEST_CHECK(!output.closed());
  TEST_CHECK(Write(&output, first, 8).ok());
  TEST_CHECK(Write(&output, second, 7).ok());
  TEST_CHECK(Write(&output, second, 8).ok());
  TEST_CHECK(!output.closed());
  return true;
}

bool LongSessionDoesNotExhaustRetiredDeduplicationState() {
  const int descriptor =
      HANDLE_EINTR(open("/dev/null", O_WRONLY | O_CLOEXEC | O_NONBLOCK));
  TEST_CHECK(descriptor >= 0);
  CanonicalNdjsonOutput output(descriptor, 64 * 1024, 1, {7, 8});
  for (EventId event_id = 1; event_id <= 1000; ++event_id) {
    const CanonicalEvent event = MakeLifecycle(event_id, 0);
    TEST_CHECK(Write(&output, event, 7).ok());
    TEST_CHECK(Write(&output, event, 8).ok());
  }
  TEST_CHECK(!output.closed());
  TEST_CHECK(HANDLE_EINTR(close(descriptor)) == 0);
  return true;
}

bool RemovingSubscriptionRetiresItsPendingAcknowledgements() {
  Pipe pipe;
  TEST_CHECK(CreatePipe(&pipe));
  CanonicalNdjsonOutput output(pipe.write_descriptor, 64 * 1024, 1, {7, 8});
  TEST_CHECK(Write(&output, MakeLifecycle(1, 0), 7).ok());
  output.RemoveSubscription(8);
  TEST_CHECK(Write(&output, MakeLifecycle(2, 0), 7).ok());
  TEST_CHECK(Write(&output, MakeLifecycle(3, 8), 8).status ==
             CanonicalNdjsonOutputStatus::kClosed);
  return true;
}

bool RejectsBlockingDescriptorBeforeDelivery() {
  int descriptors[2] = {-1, -1};
  TEST_CHECK(pipe(descriptors) == 0);
  CanonicalNdjsonOutput output(descriptors[1], 64 * 1024, 8, {7});
  TEST_CHECK(output.closed());
  TEST_CHECK(Write(&output, MakeLifecycle(1, 7), 7).status ==
             CanonicalNdjsonOutputStatus::kFailed);
  TEST_CHECK(HANDLE_EINTR(close(descriptors[0])) == 0);
  TEST_CHECK(HANDLE_EINTR(close(descriptors[1])) == 0);
  return true;
}

bool OversizedEventIsRejectedBeforeEncodingWithoutClosingPeers() {
  Pipe pipe;
  TEST_CHECK(CreatePipe(&pipe));
  CanonicalNdjsonOutput output(pipe.write_descriptor, 1024, 8, {7, 8});
  TEST_CHECK(Write(&output, MakeRecognition(1, 7, std::string(4096, 'x')), 7)
                 .status == CanonicalNdjsonOutputStatus::kFailed);
  TEST_CHECK(!output.closed());
  TEST_CHECK(Write(&output, MakeLifecycle(2, 8), 8).ok());
  return true;
}

bool EncodingFailureDoesNotCloseHealthyPhysicalOutput() {
  Pipe pipe;
  TEST_CHECK(CreatePipe(&pipe));
  CanonicalNdjsonOutput output(pipe.write_descriptor, 64 * 1024, 8, {7, 8});
  CanonicalEvent invalid = MakeLifecycle(1, 7);
  invalid.envelope.kind = CanonicalEventKind::kCompletion;
  TEST_CHECK(Write(&output, invalid, 7).status ==
             CanonicalNdjsonOutputStatus::kFailed);
  TEST_CHECK(!output.closed());
  TEST_CHECK(Write(&output, MakeLifecycle(2, 8), 8).ok());
  return true;
}

bool BackpressureDeadlinePropagatesToEverySubscription() {
  Pipe pipe;
  TEST_CHECK(CreatePipe(&pipe));
  std::array<char, 4096> fill{};
  while (HANDLE_EINTR(write(pipe.write_descriptor, fill.data(), fill.size())) >
         0) {
  }
  TEST_CHECK(errno == EAGAIN || errno == EWOULDBLOCK);
  CanonicalNdjsonOutput output(pipe.write_descriptor, 64 * 1024, 8, {7, 8});
  TEST_CHECK(Write(&output, MakeLifecycle(1, 0), 7,
                   base::Milliseconds(10))
                 .status == CanonicalNdjsonOutputStatus::kDeadline);
  TEST_CHECK(Write(&output, MakeLifecycle(1, 0), 8).status ==
             CanonicalNdjsonOutputStatus::kDeadline);
  return true;
}

bool DisconnectionPropagatesToEverySubscription() {
  Pipe pipe;
  TEST_CHECK(CreatePipe(&pipe));
  HANDLE_EINTR(close(pipe.read_descriptor));
  pipe.read_descriptor = -1;
  CanonicalNdjsonOutput output(pipe.write_descriptor, 64 * 1024, 8, {7, 8});
  TEST_CHECK(Write(&output, MakeLifecycle(1, 0), 7).status ==
             CanonicalNdjsonOutputStatus::kDisconnected);
  TEST_CHECK(Write(&output, MakeLifecycle(1, 0), 8).status ==
             CanonicalNdjsonOutputStatus::kDisconnected);
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  const char* name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"DeduplicatesSessionFanoutButPreservesSurfaceEvents",
       &DeduplicatesSessionFanoutButPreservesSurfaceEvents},
      {"DeduplicationStateRetiresAfterAcknowledgement",
       &DeduplicationStateRetiresAfterAcknowledgement},
      {"LongSessionDoesNotExhaustRetiredDeduplicationState",
       &LongSessionDoesNotExhaustRetiredDeduplicationState},
      {"RemovingSubscriptionRetiresItsPendingAcknowledgements",
       &RemovingSubscriptionRetiresItsPendingAcknowledgements},
      {"RejectsBlockingDescriptorBeforeDelivery",
       &RejectsBlockingDescriptorBeforeDelivery},
      {"OversizedEventIsRejectedBeforeEncodingWithoutClosingPeers",
       &OversizedEventIsRejectedBeforeEncodingWithoutClosingPeers},
      {"EncodingFailureDoesNotCloseHealthyPhysicalOutput",
       &EncodingFailureDoesNotCloseHealthyPhysicalOutput},
      {"BackpressureDeadlinePropagatesToEverySubscription",
       &BackpressureDeadlinePropagatesToEverySubscription},
      {"DisconnectionPropagatesToEverySubscription",
       &DisconnectionPropagatesToEverySubscription},
  };
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      return 1;
    }
  }
  std::cout << "Passed " << std::size(tests)
            << " canonical NDJSON output tests." << std::endl;
  return 0;
}

}  // namespace
}  // namespace speech_harness

int main() {
  std::signal(SIGPIPE, SIG_IGN);
  return speech_harness::RunTests();
}
