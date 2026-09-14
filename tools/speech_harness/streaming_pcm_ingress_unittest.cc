#include "tools/speech_harness/pcm_byte_stream_decoder.h"
#include "tools/speech_harness/pcm_ingress.h"

#include <cstdint>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/location.h"
#include "base/run_loop.h"
#include "base/task/sequenced_task_runner.h"
#include "base/task/single_thread_task_executor.h"
#include "base/time/time.h"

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

PcmStreamDescriptor MonoDescriptor(uint32_t sample_rate_hz = 16000) {
  return {PcmSampleFormat::kS16Le, sample_rate_hz, 1,
          PcmChannelLayout::kMono};
}

BackendCapabilities Capabilities(uint64_t max_submission_frames,
                                 uint64_t audio_capacity_frames,
                                 uint64_t initial_writable_frames,
                                 bool supports_source_boundaries = false) {
  BackendCapabilities capabilities;
  capabilities.max_submission_frames = max_submission_frames;
  capabilities.audio_capacity_frames = audio_capacity_frames;
  capabilities.initial_writable_frames = initial_writable_frames;
  capabilities.supports_source_boundaries = supports_source_boundaries;
  return capabilities;
}

PcmAudioFrame MakeFrame(uint64_t first_frame,
                        uint64_t frame_count,
                        std::optional<int64_t> capture_time_ns = std::nullopt,
                        SourceEpochId source_epoch = 1) {
  PcmAudioFrame frame;
  frame.source_epoch = source_epoch;
  frame.first_frame_index = first_frame;
  frame.frame_count = frame_count;
  frame.capture_time_ns = capture_time_ns;
  auto samples =
      std::make_shared<std::vector<int16_t>>(static_cast<size_t>(frame_count));
  for (uint64_t index = 0; index < frame_count; ++index) {
    (*samples)[index] = static_cast<int16_t>(first_frame + index);
  }
  frame.samples = std::move(samples);
  return frame;
}

IngressAcceptResult AcceptTemporary(PcmIngress* ingress, PcmAudioFrame frame) {
  return ingress->Accept(&frame);
}

void RunFor(base::TimeDelta duration) {
  base::RunLoop run_loop;
  base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
      FROM_HERE, run_loop.QuitClosure(), duration);
  run_loop.Run();
  base::RunLoop().RunUntilIdle();
}

struct SubmittedAudio {
  SourceEpochId source_epoch = 0;
  uint64_t first_epoch_frame = 0;
  uint64_t frame_count = 0;
  SessionFrameIndex first_session_frame = 0;
  std::optional<int64_t> capture_time_ns;
  int64_t ingress_accepted_at_ns = 0;
  std::vector<int16_t> samples;
};

class FakeBackend final : public RecognitionBackend {
 public:
  BackendStartResult Start(
      const RecognitionBackendOptions&,
      BackendStreamToken,
      std::weak_ptr<RecognitionBackendClient>) override {
    return {BackendStartStatus::kPending, {}};
  }

  AudioSubmitResult SubmitAudio(const BackendAudioFrame& frame) override {
    if (on_submit) {
      on_submit();
    }
    if (next_submit_result.has_value()) {
      AudioSubmitResult result = std::move(*next_submit_result);
      next_submit_result.reset();
      if (result.status != AudioSubmitStatus::kAccepted) {
        return result;
      }
    }
    if (!frame.samples || frame.first_sample > frame.samples->size() ||
        frame.frame_count > frame.samples->size() - frame.first_sample) {
      return {AudioSubmitStatus::kProtocolError, 0, 0,
              "Fake backend received an invalid audio view."};
    }

    SubmittedAudio record;
    record.source_epoch = frame.source_epoch;
    record.first_epoch_frame = frame.first_epoch_frame;
    record.frame_count = frame.frame_count;
    record.first_session_frame = frame.first_session_frame;
    record.capture_time_ns = frame.capture_time_ns;
    record.ingress_accepted_at_ns = frame.ingress_accepted_at_ns;
    record.samples.assign(frame.samples->begin() + frame.first_sample,
                          frame.samples->begin() + frame.first_sample +
                              frame.frame_count);
    submitted.push_back(std::move(record));
    if (retain_submitted_audio) {
      retained_audio.push_back(frame.samples);
    }
    return {AudioSubmitStatus::kAccepted, 0, 0, {}};
  }

  BackendCommandResult UpdateContext(RecognitionContextUpdate) override {
    return {BackendCommandStatus::kAccepted, {}};
  }

  BackendCommandResult SourceBoundaryBarrier(
      SourceBoundary boundary) override {
    boundaries.push_back(boundary);
    return source_boundary_result;
  }

  EndOfAudioResult EndOfAudio() override {
    ++end_of_audio_count;
    return end_of_audio_result;
  }

  void Abort() override { ++abort_count; }

  void ReleaseSubmittedAudio() { retained_audio.clear(); }

  std::vector<SubmittedAudio> submitted;
  std::vector<std::shared_ptr<const std::vector<int16_t>>> retained_audio;
  std::vector<SourceBoundary> boundaries;
  std::optional<AudioSubmitResult> next_submit_result;
  std::function<void()> on_submit;
  BackendCommandResult source_boundary_result = {
      BackendCommandStatus::kAccepted, {}};
  EndOfAudioResult end_of_audio_result = {EndOfAudioStatus::kAccepted, {}};
  bool retain_submitted_audio = false;
  int end_of_audio_count = 0;
  int abort_count = 0;
};

class FakeIngressObserver final : public PcmIngressObserver {
 public:
  void OnIngressWritable(uint64_t writable_frames) override {
    writable_notifications.push_back(writable_frames);
  }

  void OnIngressBackendError(BackendError error) override {
    errors.push_back(std::move(error));
  }

  void OnIngressSourceBoundaryAccepted(SourceBoundary boundary) override {
    accepted_boundaries.push_back(std::move(boundary));
  }

  void OnIngressEndOfAudioAccepted(int64_t) override {
    ++end_of_audio_accepted_count;
  }

  std::vector<uint64_t> writable_notifications;
  std::vector<BackendError> errors;
  std::vector<SourceBoundary> accepted_boundaries;
  int end_of_audio_accepted_count = 0;
};

bool ReassemblesOneByteChunksAsLittleEndian() {
  PcmByteStreamDecoder decoder(MonoDescriptor());
  const std::vector<uint8_t> bytes = {0x01, 0x00, 0xff, 0xff,
                                      0x00, 0x80, 0xff, 0x7f};
  std::vector<int16_t> samples;
  for (uint8_t byte : bytes) {
    const PcmDecodeResult result =
        decoder.Decode(std::span<const uint8_t>(&byte, 1), 1);
    TEST_CHECK(result.bytes_consumed == 1);
    samples.insert(samples.end(), result.samples.begin(), result.samples.end());
  }

  TEST_CHECK(samples == (std::vector<int16_t>{1, -1, -32768, 32767}));
  TEST_CHECK(decoder.Finish().ok());
  return true;
}

bool PreservesUnconsumedBytesAtOutputLimit() {
  PcmByteStreamDecoder decoder(MonoDescriptor());
  const std::vector<uint8_t> bytes = {1, 0, 2, 0, 3, 0, 4, 0};

  const PcmDecodeResult first = decoder.Decode(bytes, 2);
  TEST_CHECK(first.status == PcmDecodeStatus::kDecoded);
  TEST_CHECK(first.bytes_consumed == 4);
  TEST_CHECK(first.samples == (std::vector<int16_t>{1, 2}));
  TEST_CHECK(decoder.partial_byte_count() == 0);

  const PcmDecodeResult second =
      decoder.Decode(std::span(bytes).subspan(first.bytes_consumed), 2);
  TEST_CHECK(second.bytes_consumed == 4);
  TEST_CHECK(second.samples == (std::vector<int16_t>{3, 4}));
  TEST_CHECK(decoder.Finish().ok());
  return true;
}

bool RejectsPartialFrameAtEof() {
  PcmByteStreamDecoder decoder(MonoDescriptor());
  const uint8_t byte = 0x80;
  TEST_CHECK(decoder.Decode(std::span<const uint8_t>(&byte, 1), 1).status ==
             PcmDecodeStatus::kNeedMoreData);
  TEST_CHECK(!decoder.Finish().ok());
  return true;
}

bool RejectsInvalidIngressConfiguration() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress zero_capacity(MonoDescriptor(), 4, base::Seconds(5),
                           Capabilities(2, 0, 0), &backend, &observer);
  TEST_CHECK(!zero_capacity.configuration_validation().ok());

  PcmIngress infinite_timeout(MonoDescriptor(), 4, base::TimeDelta::Max(),
                              Capabilities(2, 2, 2), &backend, &observer);
  TEST_CHECK(!infinite_timeout.configuration_validation().ok());

  PcmStreamDescriptor invalid_descriptor = MonoDescriptor();
  invalid_descriptor.sample_format = static_cast<PcmSampleFormat>(999);
  PcmIngress invalid_pcm(invalid_descriptor, 4, base::Seconds(5),
                         Capabilities(2, 2, 2), &backend, &observer);
  TEST_CHECK(!invalid_pcm.configuration_validation().ok());
  return true;
}

bool OversizedPcmAllocationCannotBypassTheQueueBudget() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Seconds(5),
                     Capabilities(4, 4, 4), &backend, &observer);
  TEST_CHECK(ingress.configuration_validation().ok());
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);

  PcmAudioFrame oversized;
  oversized.source_epoch = 1;
  oversized.first_frame_index = 0;
  oversized.frame_count = 2;
  auto oversized_samples = std::make_shared<std::vector<int16_t>>();
  oversized_samples->reserve(8);
  oversized_samples->push_back(0);
  oversized_samples->push_back(1);
  oversized.samples = std::move(oversized_samples);
  TEST_CHECK(oversized.samples->capacity() >= 8);
  TEST_CHECK(ingress.Accept(&oversized).status == AudioSubmitStatus::kInvalid);
  TEST_CHECK(oversized.samples);
  TEST_CHECK(ingress.next_session_frame() == 0);
  TEST_CHECK(ingress.buffered_frames() == 0);

  PcmAudioFrame exact = MakeFrame(0, 2);
  TEST_CHECK(ingress.Accept(&exact).status == AudioSubmitStatus::kAccepted);
  TEST_CHECK(!exact.samples);
  TEST_CHECK(ingress.next_session_frame() == 2);
  TEST_CHECK(backend.submitted.size() == 1);
  TEST_CHECK(backend.submitted[0].frame_count == 2);
  return true;
}

bool BackpressureDoesNotAdvanceAndWritableIsPosted() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Seconds(5),
                     Capabilities(2, 4, 0), &backend, &observer);
  TEST_CHECK(ingress.configuration_validation().ok());
  TEST_CHECK(ingress.Accept(nullptr).status == AudioSubmitStatus::kInvalid);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);

  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 3)).status ==
             AudioSubmitStatus::kAccepted);
  PcmAudioFrame blocked_frame = MakeFrame(3, 2);
  const IngressAcceptResult blocked = ingress.Accept(&blocked_frame);
  TEST_CHECK(blocked.status == AudioSubmitStatus::kBackpressured);
  TEST_CHECK(blocked_frame.samples);
  TEST_CHECK(blocked.writable_frames == 1);
  TEST_CHECK(ingress.next_session_frame() == 3);
  PcmAudioFrame different_frame = MakeFrame(3, 1);
  TEST_CHECK(ingress.Accept(&different_frame).status ==
             AudioSubmitStatus::kProtocolError);
  PcmAudioFrame changed_payload = MakeFrame(3, 2);
  TEST_CHECK(ingress.Accept(&changed_payload).status ==
             AudioSubmitStatus::kProtocolError);
  TEST_CHECK(ingress.CloseEpoch(1).status ==
             BackendCommandStatus::kProtocolError);
  TEST_CHECK(ingress.next_session_frame() == 3);

  ingress.OnBackendWritable(4);
  TEST_CHECK(observer.writable_notifications.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(observer.writable_notifications.size() == 1);
  TEST_CHECK(observer.writable_notifications.front() >= 2);

  const IngressAcceptResult retried = ingress.Accept(&blocked_frame);
  TEST_CHECK(retried.status == AudioSubmitStatus::kAccepted);
  TEST_CHECK(!blocked_frame.samples);
  TEST_CHECK(retried.first_session_frame == 3);
  TEST_CHECK(ingress.next_session_frame() == 5);

  ingress.OnBackendWritable(4);
  TEST_CHECK(backend.submitted.size() == 3);
  TEST_CHECK(backend.submitted[0].first_epoch_frame == 0);
  TEST_CHECK(backend.submitted[0].frame_count == 2);
  TEST_CHECK(backend.submitted[0].samples == (std::vector<int16_t>{0, 1}));
  TEST_CHECK(backend.submitted[1].first_epoch_frame == 2);
  TEST_CHECK(backend.submitted[1].frame_count == 1);
  TEST_CHECK(backend.submitted[1].first_session_frame == 2);
  TEST_CHECK(backend.submitted[2].first_epoch_frame == 3);
  TEST_CHECK(backend.submitted[2].frame_count == 2);
  TEST_CHECK(backend.submitted[2].samples == (std::vector<int16_t>{3, 4}));
  TEST_CHECK(ingress.queued_frames() == 0);

  TEST_CHECK(ingress.RequestEndOfAudio().status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(backend.end_of_audio_count == 1);
  TEST_CHECK(observer.end_of_audio_accepted_count == 0);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(observer.end_of_audio_accepted_count == 1);
  TEST_CHECK(observer.errors.empty());
  return true;
}

bool BackendCapacityBoundsEachStableSubmission() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 8, base::Seconds(5),
                     Capabilities(8, 4, 4), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 8)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(backend.submitted.size() == 1);
  TEST_CHECK(backend.submitted[0].first_epoch_frame == 0);
  TEST_CHECK(backend.submitted[0].frame_count == 4);
  TEST_CHECK(ingress.queued_frames() == 4);

  ingress.OnBackendWritable(4);
  TEST_CHECK(backend.submitted.size() == 2);
  TEST_CHECK(backend.submitted[1].first_epoch_frame == 4);
  TEST_CHECK(backend.submitted[1].frame_count == 4);
  TEST_CHECK(ingress.queued_frames() == 0);
  TEST_CHECK(observer.errors.empty());
  return true;
}

bool PartialCreditDoesNotSplitOrResetStallDeadline() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Milliseconds(5),
                     Capabilities(2, 2, 0), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 2)).status ==
             AudioSubmitStatus::kAccepted);

  ingress.OnBackendWritable(1);
  TEST_CHECK(backend.submitted.empty());
  TEST_CHECK(ingress.queued_frames() == 2);
  RunFor(base::Milliseconds(50));
  TEST_CHECK(observer.errors.size() == 1);
  TEST_CHECK(observer.errors.front().code == ErrorCode::kBackendStallTimeout);
  TEST_CHECK(backend.abort_count == 1);
  return true;
}

bool RetainedBackendStorageRemainsInAggregateBudget() {
  FakeBackend backend;
  backend.retain_submitted_audio = true;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Seconds(5),
                     Capabilities(4, 4, 4), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 4)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(ingress.queued_frames() == 0);
  TEST_CHECK(ingress.buffered_frames() == 4);
  TEST_CHECK(ingress.writable_frames() == 0);
  PcmAudioFrame blocked_frame = MakeFrame(4, 1);
  TEST_CHECK(ingress.Accept(&blocked_frame).status ==
             AudioSubmitStatus::kBackpressured);

  backend.ReleaseSubmittedAudio();
  ingress.OnBackendWritable(4);
  TEST_CHECK(ingress.buffered_frames() == 0);
  TEST_CHECK(ingress.writable_frames() == 4);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(observer.writable_notifications.size() == 1);
  return true;
}

bool WritableInterestDoesNotAllocatePcm() {
  FakeBackend backend;
  backend.retain_submitted_audio = true;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Seconds(5),
                     Capabilities(4, 4, 4), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 4)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(ingress.queued_frames() == 0);
  TEST_CHECK(ingress.buffered_frames() == 4);
  TEST_CHECK(ingress.writable_frames() == 0);

  TEST_CHECK(ingress.RequestWritableNotification(1).status ==
             BackendCommandStatus::kAccepted);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(observer.writable_notifications.empty());
  TEST_CHECK(ingress.buffered_frames() == 4);

  backend.ReleaseSubmittedAudio();
  ingress.OnBackendWritable(4);
  TEST_CHECK(observer.writable_notifications.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(ingress.buffered_frames() == 0);
  TEST_CHECK(observer.writable_notifications.size() == 1);
  TEST_CHECK(observer.writable_notifications.front() == 4);
  TEST_CHECK(observer.errors.empty());
  return true;
}

bool RetainedStorageBlocksSourceUnderStallDeadline() {
  FakeBackend backend;
  backend.retain_submitted_audio = true;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Milliseconds(5),
                     Capabilities(4, 4, 4), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 4)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(ingress.queued_frames() == 0);
  TEST_CHECK(ingress.buffered_frames() == 4);

  PcmAudioFrame blocked_frame = MakeFrame(4, 1);
  TEST_CHECK(ingress.Accept(&blocked_frame).status ==
             AudioSubmitStatus::kBackpressured);
  RunFor(base::Milliseconds(50));
  TEST_CHECK(observer.errors.size() == 1);
  TEST_CHECK(observer.errors.front().code == ErrorCode::kBackendStallTimeout);
  TEST_CHECK(backend.abort_count == 1);
  TEST_CHECK(blocked_frame.samples);
  return true;
}

bool RestoredCreditCannotRetainSharedStorage() {
  FakeBackend backend;
  backend.retain_submitted_audio = true;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Seconds(5),
                     Capabilities(4, 4, 4), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 4)).status ==
             AudioSubmitStatus::kAccepted);

  ingress.OnBackendWritable(4);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(observer.errors.size() == 1);
  TEST_CHECK(observer.errors.front().code ==
             ErrorCode::kBackendResultProtocolError);
  ingress.AbortAndTakeDiscardedRanges();
  TEST_CHECK(backend.abort_count == 1);
  return true;
}

bool ValidatesTimestampBeforeAdvancingContinuity() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 16, base::Seconds(5),
                     Capabilities(16, 16, 16), &backend, &observer);

  SourceEpochTiming timing;
  timing.capture_clock = CaptureClockKind::kProcessMonotonic;
  timing.timestamp_jitter_tolerance_ns = 0;
  TEST_CHECK(ingress.OpenEpoch(1, timing).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 2, 100)).status ==
             AudioSubmitStatus::kAccepted);

  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(2, 2, 125101)).status ==
             AudioSubmitStatus::kInvalid);
  TEST_CHECK(ingress.next_session_frame() == 2);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(2, 2, 125100)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(ingress.next_session_frame() == 4);
  TEST_CHECK(!backend.submitted.empty());
  TEST_CHECK(backend.submitted.front().ingress_accepted_at_ns > 0);
  return true;
}

bool SplitTimestampsUseTheOriginalRationalOrigin() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(3), 4, base::Seconds(5),
                     Capabilities(1, 4, 4), &backend, &observer);
  SourceEpochTiming timing;
  timing.capture_clock = CaptureClockKind::kProcessMonotonic;
  timing.timestamp_jitter_tolerance_ns = 0;
  TEST_CHECK(ingress.OpenEpoch(1, timing).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 4, 100)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(backend.submitted.size() == 4);
  TEST_CHECK(backend.submitted[0].capture_time_ns == 100);
  TEST_CHECK(backend.submitted[1].capture_time_ns == 333333433);
  TEST_CHECK(backend.submitted[2].capture_time_ns == 666666766);
  TEST_CHECK(backend.submitted[3].capture_time_ns == 1000000100);
  return true;
}

bool SourceBoundaryOrdersEpochsAndIsPosted() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 8, base::Seconds(5),
                     Capabilities(8, 8, 8, true), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 2)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(ingress.CloseEpoch(1).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(ingress.OpenEpoch(2, {}).status ==
             BackendCommandStatus::kProtocolError);
  TEST_CHECK(ingress.QueueSourceBoundary(SourceBoundaryReason::kReconnect)
                 .status == BackendCommandStatus::kAccepted);
  TEST_CHECK(backend.boundaries.size() == 1);
  TEST_CHECK(backend.boundaries.front().ending_epoch == 1);
  TEST_CHECK(backend.boundaries.front().next_session_frame == 2);
  TEST_CHECK(ingress.QueueSourceBoundary(SourceBoundaryReason::kReconnect)
                 .status == BackendCommandStatus::kProtocolError);
  TEST_CHECK(observer.accepted_boundaries.empty());
  TEST_CHECK(ingress.OpenEpoch(2, {}).status ==
             BackendCommandStatus::kProtocolError);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(observer.accepted_boundaries.size() == 1);
  TEST_CHECK(ingress.OpenEpoch(2, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(
                 &ingress, MakeFrame(0, 1, std::nullopt, 2))
                 .status == AudioSubmitStatus::kAccepted);
  return true;
}

bool ExternalDropEndsEpochBeforePreservedBackendBoundary() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Seconds(5),
                     Capabilities(4, 4, 0, true), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 3)).status ==
             AudioSubmitStatus::kAccepted);

  PcmAudioFrame blocked_frame = MakeFrame(3, 2);
  TEST_CHECK(ingress.Accept(&blocked_frame).status ==
             AudioSubmitStatus::kBackpressured);
  PcmAudioFrame wrong_payload = MakeFrame(3, 2);
  TEST_CHECK(ingress.EndEpochAfterExternalDrop(wrong_payload).status ==
             BackendCommandStatus::kProtocolError);

  EndEpochAfterDropResult ended =
      ingress.EndEpochAfterExternalDrop(blocked_frame);
  TEST_CHECK(ended.status == BackendCommandStatus::kAccepted);
  TEST_CHECK(ended.dropped_range.has_value());
  TEST_CHECK(ended.dropped_range->source_epoch == 1);
  TEST_CHECK(ended.dropped_range->first_epoch_frame == 3);
  TEST_CHECK(ended.dropped_range->end_epoch_frame == 5);
  TEST_CHECK(blocked_frame.samples);
  TEST_CHECK(!ingress.epoch_open());
  TEST_CHECK(ingress.next_session_frame() == 3);

  TEST_CHECK(ingress.QueueSourceBoundary(SourceBoundaryReason::kSourceError)
                 .status == BackendCommandStatus::kAccepted);
  TEST_CHECK(backend.boundaries.empty());
  ingress.OnBackendWritable(4);
  TEST_CHECK(backend.submitted.size() == 1);
  TEST_CHECK(backend.submitted.front().first_epoch_frame == 0);
  TEST_CHECK(backend.submitted.front().frame_count == 3);
  TEST_CHECK(backend.boundaries.size() == 1);
  TEST_CHECK(backend.boundaries.front().reason ==
             SourceBoundaryReason::kSourceError);
  TEST_CHECK(observer.accepted_boundaries.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(observer.accepted_boundaries.size() == 1);

  TEST_CHECK(ingress.OpenEpoch(2, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(
                 &ingress, MakeFrame(0, 1, std::nullopt, 2))
                 .status == AudioSubmitStatus::kAccepted);
  return true;
}

bool AbortReportsOnlyAcceptedUnsentRanges() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 8, base::Seconds(5),
                     Capabilities(2, 2, 2), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 5)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(backend.submitted.size() == 1);

  const std::vector<SourceRange> discarded =
      ingress.AbortAndTakeDiscardedRanges();
  TEST_CHECK(discarded.size() == 1);
  TEST_CHECK(discarded[0].first_epoch_frame == 2);
  TEST_CHECK(discarded[0].end_epoch_frame == 5);
  TEST_CHECK(discarded[0].first_session_frame == 2);
  TEST_CHECK(discarded[0].end_session_frame == 5);
  TEST_CHECK(backend.abort_count == 1);
  TEST_CHECK(ingress.AbortAndTakeDiscardedRanges().empty());
  TEST_CHECK(backend.abort_count == 1);
  return true;
}

bool ReentrantBackendCallbackFailsWithoutCreditUnderflow() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Seconds(5),
                     Capabilities(2, 2, 2), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  backend.on_submit = [&ingress]() { ingress.OnBackendWritable(0); };
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 2)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(ingress.queued_frames() == 0);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(observer.errors.size() == 1);
  TEST_CHECK(observer.errors.front().code ==
             ErrorCode::kBackendResultProtocolError);
  const std::vector<SourceRange> discarded =
      ingress.AbortAndTakeDiscardedRanges();
  TEST_CHECK(discarded.empty());
  return true;
}

bool ImmediateSourceErrorDiscardsQueueBeforeBoundary() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 8, base::Seconds(5),
                     Capabilities(8, 8, 0, true), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 4)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(ingress.queued_frames() == 4);
  TEST_CHECK(backend.submitted.empty());

  EndEpochImmediatelyResult ended =
      ingress.EndEpochImmediatelyForSourceError(1);
  TEST_CHECK(ended.status == BackendCommandStatus::kAccepted);
  TEST_CHECK(ended.discarded_ranges.size() == 1);
  TEST_CHECK(ended.discarded_ranges[0].source_epoch == 1);
  TEST_CHECK(ended.discarded_ranges[0].first_epoch_frame == 0);
  TEST_CHECK(ended.discarded_ranges[0].end_epoch_frame == 4);
  TEST_CHECK(ended.discarded_ranges[0].first_session_frame == 0);
  TEST_CHECK(ended.discarded_ranges[0].end_session_frame == 4);
  TEST_CHECK(ingress.queued_frames() == 0);
  TEST_CHECK(ingress.buffered_frames() == 0);
  TEST_CHECK(!ingress.epoch_open());
  TEST_CHECK(backend.submitted.empty());
  TEST_CHECK(backend.boundaries.size() == 1);
  TEST_CHECK(backend.boundaries[0].ending_epoch == 1);
  TEST_CHECK(backend.boundaries[0].next_session_frame == 4);
  TEST_CHECK(backend.boundaries[0].reason ==
             SourceBoundaryReason::kSourceError);
  TEST_CHECK(observer.accepted_boundaries.empty());
  TEST_CHECK(ingress.OpenEpoch(2, {}).status ==
             BackendCommandStatus::kProtocolError);

  base::RunLoop().RunUntilIdle();
  TEST_CHECK(observer.accepted_boundaries.size() == 1);
  TEST_CHECK(ingress.OpenEpoch(2, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(
                 &ingress, MakeFrame(0, 1, std::nullopt, 2))
                 .status == AudioSubmitStatus::kAccepted);
  TEST_CHECK(backend.abort_count == 0);
  return true;
}

bool EndOfAudioClosesAtAcceptedCutoffWithBlockedRetry() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 2, base::Seconds(5),
                     Capabilities(2, 2, 0), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 2)).status ==
             AudioSubmitStatus::kAccepted);
  PcmAudioFrame blocked = MakeFrame(2, 1);
  const auto blocked_samples = blocked.samples;
  TEST_CHECK(ingress.Accept(&blocked).status ==
             AudioSubmitStatus::kBackpressured);
  TEST_CHECK(ingress.has_blocked_submission());

  TEST_CHECK(ingress.RequestEndOfAudio().status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(!ingress.has_blocked_submission());
  TEST_CHECK(!ingress.accepting_audio());
  TEST_CHECK(ingress.next_session_frame() == 2);
  TEST_CHECK(blocked.samples == blocked_samples);
  TEST_CHECK(ingress.Accept(&blocked).status == AudioSubmitStatus::kClosed);
  TEST_CHECK(blocked.samples == blocked_samples);

  ingress.OnBackendWritable(2);
  TEST_CHECK(backend.submitted.size() == 1);
  TEST_CHECK(backend.submitted.front().first_session_frame == 0);
  TEST_CHECK(backend.submitted.front().frame_count == 2);
  TEST_CHECK(backend.end_of_audio_count == 1);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(observer.end_of_audio_accepted_count == 1);
  TEST_CHECK(observer.errors.empty());
  return true;
}

bool ContextBarrierTimesOutOnlyWhenItBlocksProgress() {
  FakeBackend backend;
  FakeIngressObserver observer;
  BackendCapabilities capabilities = Capabilities(2, 2, 2);
  capabilities.supports_context_updates = true;
  PcmIngress ingress(MonoDescriptor(), 2, base::Milliseconds(1), capabilities,
                     &backend, &observer);
  RecognitionContextUpdate update;
  update.update_id = 1;
  TEST_CHECK(ingress.QueueContextUpdate(std::move(update)).status ==
             BackendCommandStatus::kAccepted);

  RunFor(base::Milliseconds(10));
  TEST_CHECK(observer.errors.empty());
  TEST_CHECK(backend.abort_count == 0);
  TEST_CHECK(ingress.RequestEndOfAudio().status ==
             BackendCommandStatus::kAccepted);

  RunFor(base::Milliseconds(50));
  TEST_CHECK(observer.errors.size() == 1);
  TEST_CHECK(observer.errors.front().code == ErrorCode::kBackendStallTimeout);
  TEST_CHECK(observer.errors.front().diagnostic.find("recognition-context") !=
             std::string::npos);
  TEST_CHECK(backend.abort_count == 1);
  ContextUpdateResult late_result;
  late_result.update_id = 1;
  late_result.status = ContextUpdateStatus::kApplied;
  TEST_CHECK(ingress.ResolveContextUpdate(
                 late_result, ContextBarrierDisposition::kResume)
                 .status == BackendCommandStatus::kClosed);
  RunFor(base::Milliseconds(5));
  TEST_CHECK(observer.errors.size() == 1);
  TEST_CHECK(backend.abort_count == 1);
  return true;
}

bool ContextBarrierDoesNotMaskBlockedSourceStall() {
  FakeBackend backend;
  backend.retain_submitted_audio = true;
  FakeIngressObserver observer;
  BackendCapabilities capabilities = Capabilities(2, 2, 2);
  capabilities.supports_context_updates = true;
  PcmIngress ingress(MonoDescriptor(), 2, base::Milliseconds(1), capabilities,
                     &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 2)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(backend.submitted.size() == 1);
  TEST_CHECK(ingress.writable_frames() == 0);

  RecognitionContextUpdate update;
  update.update_id = 1;
  TEST_CHECK(ingress.QueueContextUpdate(std::move(update)).status ==
             BackendCommandStatus::kAccepted);
  PcmAudioFrame blocked = MakeFrame(2, 1);
  const auto blocked_samples = blocked.samples;
  TEST_CHECK(ingress.Accept(&blocked).status ==
             AudioSubmitStatus::kBackpressured);

  RunFor(base::Milliseconds(50));
  TEST_CHECK(observer.errors.size() == 1);
  TEST_CHECK(observer.errors.front().code == ErrorCode::kBackendStallTimeout);
  TEST_CHECK(backend.abort_count == 1);
  TEST_CHECK(blocked.samples == blocked_samples);
  TEST_CHECK(ingress.Accept(&blocked).status == AudioSubmitStatus::kClosed);
  TEST_CHECK(blocked.samples == blocked_samples);
  return true;
}

bool PostBarrierAudioDoesNotRestartContextDeadline() {
  FakeBackend backend;
  FakeIngressObserver observer;
  BackendCapabilities capabilities = Capabilities(4, 4, 4);
  capabilities.supports_context_updates = true;
  PcmIngress ingress(MonoDescriptor(), 4, base::Milliseconds(100), capabilities,
                     &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  RecognitionContextUpdate update;
  update.update_id = 1;
  TEST_CHECK(ingress.QueueContextUpdate(std::move(update)).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 1)).status ==
             AudioSubmitStatus::kAccepted);

  RunFor(base::Milliseconds(60));
  TEST_CHECK(observer.errors.empty());
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(1, 1)).status ==
             AudioSubmitStatus::kAccepted);
  RunFor(base::Milliseconds(60));
  TEST_CHECK(observer.errors.size() == 1);
  TEST_CHECK(observer.errors.front().code == ErrorCode::kBackendStallTimeout);
  TEST_CHECK(backend.abort_count == 1);
  return true;
}

bool BackendCreditStallTimesOutAndAbortsOnce() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Milliseconds(1),
                     Capabilities(2, 2, 0), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(AcceptTemporary(&ingress, MakeFrame(0, 2)).status ==
             AudioSubmitStatus::kAccepted);

  RunFor(base::Milliseconds(50));
  TEST_CHECK(observer.errors.size() == 1);
  TEST_CHECK(observer.errors.front().code == ErrorCode::kBackendStallTimeout);
  TEST_CHECK(backend.abort_count == 1);

  const std::vector<SourceRange> discarded =
      ingress.AbortAndTakeDiscardedRanges();
  TEST_CHECK(discarded.size() == 1);
  TEST_CHECK(discarded.front().first_session_frame == 0);
  TEST_CHECK(discarded.front().end_session_frame == 2);
  TEST_CHECK(backend.abort_count == 1);
  return true;
}

bool AbortSuppressesPostedEndOfAudioNotification() {
  FakeBackend backend;
  FakeIngressObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Seconds(5),
                     Capabilities(2, 2, 2), &backend, &observer);
  TEST_CHECK(ingress.OpenEpoch(1, {}).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(ingress.RequestEndOfAudio().status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(backend.end_of_audio_count == 1);
  ingress.AbortAndTakeDiscardedRanges();
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(observer.end_of_audio_accepted_count == 0);
  TEST_CHECK(observer.errors.empty());
  return true;
}

using TestFunction = bool (*)();

struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"ReassemblesOneByteChunksAsLittleEndian",
       &ReassemblesOneByteChunksAsLittleEndian},
      {"PreservesUnconsumedBytesAtOutputLimit",
       &PreservesUnconsumedBytesAtOutputLimit},
      {"RejectsPartialFrameAtEof", &RejectsPartialFrameAtEof},
      {"RejectsInvalidIngressConfiguration",
       &RejectsInvalidIngressConfiguration},
      {"OversizedPcmAllocationCannotBypassTheQueueBudget",
       &OversizedPcmAllocationCannotBypassTheQueueBudget},
      {"BackpressureDoesNotAdvanceAndWritableIsPosted",
       &BackpressureDoesNotAdvanceAndWritableIsPosted},
      {"BackendCapacityBoundsEachStableSubmission",
       &BackendCapacityBoundsEachStableSubmission},
      {"PartialCreditDoesNotSplitOrResetStallDeadline",
       &PartialCreditDoesNotSplitOrResetStallDeadline},
      {"RetainedBackendStorageRemainsInAggregateBudget",
       &RetainedBackendStorageRemainsInAggregateBudget},
      {"WritableInterestDoesNotAllocatePcm",
       &WritableInterestDoesNotAllocatePcm},
      {"RetainedStorageBlocksSourceUnderStallDeadline",
       &RetainedStorageBlocksSourceUnderStallDeadline},
      {"RestoredCreditCannotRetainSharedStorage",
       &RestoredCreditCannotRetainSharedStorage},
      {"ValidatesTimestampBeforeAdvancingContinuity",
       &ValidatesTimestampBeforeAdvancingContinuity},
      {"SplitTimestampsUseTheOriginalRationalOrigin",
       &SplitTimestampsUseTheOriginalRationalOrigin},
      {"SourceBoundaryOrdersEpochsAndIsPosted",
       &SourceBoundaryOrdersEpochsAndIsPosted},
      {"ExternalDropEndsEpochBeforePreservedBackendBoundary",
       &ExternalDropEndsEpochBeforePreservedBackendBoundary},
      {"AbortReportsOnlyAcceptedUnsentRanges",
       &AbortReportsOnlyAcceptedUnsentRanges},
      {"ReentrantBackendCallbackFailsWithoutCreditUnderflow",
       &ReentrantBackendCallbackFailsWithoutCreditUnderflow},
      {"ImmediateSourceErrorDiscardsQueueBeforeBoundary",
       &ImmediateSourceErrorDiscardsQueueBeforeBoundary},
      {"EndOfAudioClosesAtAcceptedCutoffWithBlockedRetry",
       &EndOfAudioClosesAtAcceptedCutoffWithBlockedRetry},
      {"ContextBarrierTimesOutOnlyWhenItBlocksProgress",
       &ContextBarrierTimesOutOnlyWhenItBlocksProgress},
      {"ContextBarrierDoesNotMaskBlockedSourceStall",
       &ContextBarrierDoesNotMaskBlockedSourceStall},
      {"PostBarrierAudioDoesNotRestartContextDeadline",
       &PostBarrierAudioDoesNotRestartContextDeadline},
      {"BackendCreditStallTimesOutAndAbortsOnce",
       &BackendCreditStallTimesOutAndAbortsOnce},
      {"AbortSuppressesPostedEndOfAudioNotification",
       &AbortSuppressesPostedEndOfAudioNotification},
  };

  int failures = 0;
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      ++failures;
    }
  }
  if (failures == 0) {
    std::cout << "Passed " << std::size(tests) << " PCM ingress tests."
              << std::endl;
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace
}  // namespace speech_harness

int main() {
  base::SingleThreadTaskExecutor task_executor;
  return speech_harness::RunTests();
}
