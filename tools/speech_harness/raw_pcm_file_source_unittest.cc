#include "tools/speech_harness/raw_pcm_file_source.h"

#include <cstdint>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "base/files/file_util.h"
#include "base/files/scoped_temp_dir.h"
#include "base/functional/bind.h"
#include "base/location.h"
#include "base/run_loop.h"
#include "base/task/sequenced_task_runner.h"
#include "base/task/single_thread_task_executor.h"
#include "base/threading/thread.h"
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
                                 uint64_t initial_writable_frames) {
  BackendCapabilities capabilities;
  capabilities.max_submission_frames = max_submission_frames;
  capabilities.audio_capacity_frames = audio_capacity_frames;
  capabilities.initial_writable_frames = initial_writable_frames;
  return capabilities;
}

RawPcmFileSourceOptions FileOptions(const base::FilePath& path,
                                    uint64_t max_frames_per_read,
                                    size_t max_bytes_per_read,
                                    bool realtime_pacing = false) {
  return {path, max_frames_per_read, max_bytes_per_read, realtime_pacing};
}

void RunFor(base::TimeDelta duration) {
  base::RunLoop run_loop;
  base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
      FROM_HERE, run_loop.QuitClosure(), duration);
  run_loop.Run();
  base::RunLoop().RunUntilIdle();
}

bool RunUntil(const std::function<bool()>& condition,
              base::TimeDelta timeout = base::Seconds(2)) {
  const base::TimeTicks deadline = base::TimeTicks::Now() + timeout;
  while (!condition()) {
    const base::TimeTicks now = base::TimeTicks::Now();
    if (now >= deadline) {
      return false;
    }
    base::RunLoop run_loop;
    base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
        FROM_HERE, run_loop.QuitClosure(),
        std::min(base::Milliseconds(1), deadline - now));
    run_loop.Run();
  }
  return true;
}

RawPcmFilePrepareResult PrepareAndWait(RawPcmFileSource* source) {
  RawPcmFilePrepareResult result;
  base::RunLoop run_loop;
  source->Prepare(base::BindOnce(
      [](RawPcmFilePrepareResult* output, base::OnceClosure quit,
         RawPcmFilePrepareResult result) {
        *output = std::move(result);
        std::move(quit).Run();
      },
      &result, run_loop.QuitClosure()));
  run_loop.Run();
  return result;
}

struct SubmittedAudio {
  SourceEpochId source_epoch = 0;
  uint64_t first_epoch_frame = 0;
  uint64_t frame_count = 0;
  SessionFrameIndex first_session_frame = 0;
  std::optional<int64_t> capture_time_ns;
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
    if (!frame.samples || frame.first_sample > frame.samples->size() ||
        frame.frame_count > frame.samples->size() - frame.first_sample) {
      return {AudioSubmitStatus::kProtocolError, 0, 0,
              "Fake backend received invalid file audio."};
    }
    SubmittedAudio submitted_audio;
    submitted_audio.source_epoch = frame.source_epoch;
    submitted_audio.first_epoch_frame = frame.first_epoch_frame;
    submitted_audio.frame_count = frame.frame_count;
    submitted_audio.first_session_frame = frame.first_session_frame;
    submitted_audio.capture_time_ns = frame.capture_time_ns;
    submitted_audio.samples.assign(
        frame.samples->begin() + frame.first_sample,
        frame.samples->begin() + frame.first_sample + frame.frame_count);
    submitted.push_back(std::move(submitted_audio));
    return {AudioSubmitStatus::kAccepted, 0, 0, {}};
  }

  BackendCommandResult UpdateContext(RecognitionContextUpdate) override {
    return {BackendCommandStatus::kAccepted, {}};
  }

  BackendCommandResult SourceBoundaryBarrier(SourceBoundary) override {
    return {BackendCommandStatus::kAccepted, {}};
  }

  EndOfAudioResult EndOfAudio() override {
    ++end_of_audio_count;
    return {EndOfAudioStatus::kAccepted, {}};
  }

  void Abort() override { ++abort_count; }

  std::vector<SubmittedAudio> submitted;
  int end_of_audio_count = 0;
  int abort_count = 0;
};

class TestPcmSourceSession final : public PcmSourceSession {
 public:
  explicit TestPcmSourceSession(PcmIngress* ingress) : ingress_(ingress) {}

  base::WeakPtr<PcmSourceSession> GetWeakPtr() override {
    return weak_factory_.GetWeakPtr();
  }

  const PcmStreamDescriptor& pcm_descriptor() const override {
    return ingress_->descriptor();
  }

  uint64_t max_queued_audio_frames() const override {
    return ingress_->max_queued_frames();
  }

  bool ready_for_source() const override {
    return ingress_ && ingress_->configuration_validation().ok();
  }

  SourceEofPolicy source_eof_policy() const override {
    return SourceEofPolicy::kStopAndDrain;
  }

  SourceErrorPolicy source_error_policy() const override {
    return SourceErrorPolicy::kAbortSession;
  }

  BackendCommandResult SetSourceReadyCallback(
      PcmSourceReadyCallback callback) override {
    return callback ? std::move(callback).Run()
                    : BackendCommandResult{
                          BackendCommandStatus::kProtocolError,
                          "Test source readiness callback is empty."};
  }

  SessionCommandResult FailSourceAdapterStartup(
      std::string diagnostic) override {
    startup_failure = std::move(diagnostic);
    return {SessionCommandStatus::kAccepted, 0, {}};
  }

  SessionCommandResult FailSourceAdapterRuntime(
      ErrorCode code,
      std::string diagnostic) override {
    RawPcmFileSourceError error;
    error.code = code;
    error.diagnostic = std::move(diagnostic);
    runtime_failure = std::move(error);
    return {SessionCommandStatus::kAccepted, ingress_->next_session_frame(), {}};
  }

  BackendCommandResult OpenSourceEpoch(SourceEpochId source_epoch,
                                       SourceEpochTiming timing) override {
    opened_epoch_timing = timing;
    return ingress_->OpenEpoch(source_epoch, std::move(timing));
  }

  IngressAcceptResult SubmitAudio(PcmAudioFrame* frame) override {
    return ingress_->Accept(frame);
  }

  uint64_t writable_audio_frames() const override {
    return ingress_->writable_frames();
  }

  BackendCommandResult RequestAudioWritableNotification(
      uint64_t required_frames) override {
    return ingress_->RequestWritableNotification(required_frames);
  }

  void SetIngressWritableCallback(
      base::RepeatingCallback<void(uint64_t)> callback) override {
    writable_callback = std::move(callback);
  }

  SessionCommandResult HandleSourceEnd(SourceEpochId ending_epoch,
                                       bool,
                                       std::string) override {
    BackendCommandResult closed = ingress_->CloseEpoch(ending_epoch);
    if (closed.status != BackendCommandStatus::kAccepted) {
      return {SessionCommandStatus::kInvalidState, std::nullopt,
              std::move(closed.diagnostic)};
    }
    BackendCommandResult ended = ingress_->RequestEndOfAudio();
    return {ended.status == BackendCommandStatus::kAccepted
                ? SessionCommandStatus::kAccepted
                : SessionCommandStatus::kInvalidState,
            ingress_->next_session_frame(), std::move(ended.diagnostic)};
  }

  SessionCommandResult HandleSourceError(SourceEpochId source_epoch,
                                         ErrorCode code,
                                         std::string diagnostic) override {
    source_errors.push_back(
        {code, source_epoch, 0, std::move(diagnostic)});
    return {SessionCommandStatus::kAccepted, ingress_->next_session_frame(), {}};
  }

  PcmIngress* const ingress_;
  base::RepeatingCallback<void(uint64_t)> writable_callback;
  std::optional<std::string> startup_failure;
  std::optional<RawPcmFileSourceError> runtime_failure;
  std::optional<SourceEpochTiming> opened_epoch_timing;
  std::vector<RawPcmFileSourceError> source_errors;
  base::WeakPtrFactory<TestPcmSourceSession> weak_factory_{this};
};

class TestObserver final : public PcmIngressObserver,
                           public RawPcmFileSourceObserver {
 public:
  void OnIngressWritable(uint64_t writable_frames) override {
    writable_notifications.push_back(writable_frames);
    if (source) {
      source->OnIngressWritable(writable_frames);
    }
  }

  bool OnIngressAudioAccepted(SourceRange range) override {
    accepted_ranges.push_back(std::move(range));
    return true;
  }

  bool OnIngressAudioSubmitted(SourceRange range) override {
    submitted_ranges.push_back(std::move(range));
    return true;
  }

  void OnIngressBackendError(BackendError error) override {
    backend_errors.push_back(std::move(error));
  }

  void OnIngressSourceBoundaryAccepted(SourceBoundary boundary) override {
    boundaries.push_back(std::move(boundary));
  }

  void OnIngressEndOfAudioAccepted(int64_t) override {
    ++end_of_audio_accepted_count;
  }

  void OnRawPcmFileEof(SourceEpochId source_epoch,
                       uint64_t total_frames) override {
    ++eof_count;
    eof_epoch = source_epoch;
    eof_total_frames = total_frames;
  }

  void OnRawPcmFileError(RawPcmFileSourceError error) override {
    source_errors.push_back(std::move(error));
  }

  RawPcmFileSource* source = nullptr;
  std::vector<uint64_t> writable_notifications;
  std::vector<SourceRange> accepted_ranges;
  std::vector<SourceRange> submitted_ranges;
  std::vector<BackendError> backend_errors;
  std::vector<SourceBoundary> boundaries;
  std::vector<RawPcmFileSourceError> source_errors;
  SourceEpochId eof_epoch = 0;
  uint64_t eof_total_frames = 0;
  int eof_count = 0;
  int end_of_audio_accepted_count = 0;
};

bool IncrementalIrregularReadsAreUnpacedByDefault() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  const base::FilePath path = temp_dir.GetPath().AppendASCII("audio.pcm");
  const std::vector<uint8_t> bytes = {1, 0, 2, 0, 3, 0};
  TEST_CHECK(base::WriteFile(path, bytes));
  base::Thread file_thread("raw-pcm-file");
  TEST_CHECK(file_thread.Start());

  TestObserver observer;
  RawPcmFileSource source(FileOptions(path, 4, 3), MonoDescriptor(),
                          &observer, file_thread.task_runner());
  observer.source = &source;
  TEST_CHECK(source.configuration_validation().ok());
  TEST_CHECK(PrepareAndWait(&source).ok());

  FakeBackend backend;
  PcmIngress ingress(MonoDescriptor(), 8, base::Seconds(5),
                     Capabilities(8, 8, 8), &backend, &observer);
  TestPcmSourceSession source_session(&ingress);
  TEST_CHECK(source.Start(&source_session, 1).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_count == 1; }));
  base::RunLoop().RunUntilIdle();

  TEST_CHECK(source.state() == RawPcmFileSourceState::kCompleted);
  TEST_CHECK(source.read_count() == 3);
  TEST_CHECK(source.bytes_read() == bytes.size());
  TEST_CHECK(source.next_epoch_frame() == 3);
  TEST_CHECK(backend.submitted.size() == 2);
  TEST_CHECK(backend.submitted[0].first_epoch_frame == 0);
  TEST_CHECK(backend.submitted[0].samples == (std::vector<int16_t>{1}));
  TEST_CHECK(backend.submitted[1].first_epoch_frame == 1);
  TEST_CHECK(backend.submitted[1].samples ==
             (std::vector<int16_t>{2, 3}));
  TEST_CHECK(source_session.opened_epoch_timing.has_value());
  TEST_CHECK(source_session.opened_epoch_timing->capture_clock ==
             CaptureClockKind::kProcessMonotonic);
  TEST_CHECK(source_session.opened_epoch_timing
                 ->timestamp_jitter_tolerance_ns == 0);
  TEST_CHECK(!source_session.opened_epoch_timing->external_clock_id.has_value());
  TEST_CHECK(!source_session.opened_epoch_timing->clock_correlation.has_value());
  TEST_CHECK(backend.submitted[0].capture_time_ns.has_value());
  TEST_CHECK(backend.submitted[1].capture_time_ns.has_value());
  TEST_CHECK(*backend.submitted[0].capture_time_ns > 0);
  TEST_CHECK(*backend.submitted[1].capture_time_ns ==
             *backend.submitted[0].capture_time_ns + 62500);
  TEST_CHECK(backend.end_of_audio_count == 1);
  TEST_CHECK(observer.end_of_audio_accepted_count == 1);
  TEST_CHECK(observer.eof_epoch == 1);
  TEST_CHECK(observer.eof_total_frames == 3);
  TEST_CHECK(observer.source_errors.empty());
  TEST_CHECK(observer.backend_errors.empty());
  return true;
}

bool FortyEightKhzCaptureRangesRemainExactlyAdjacent() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  const base::FilePath path = temp_dir.GetPath().AppendASCII("48khz.pcm");
  constexpr uint64_t kFramesPerRead = 4096;
  constexpr uint64_t kReadCount = 3;
  const std::vector<uint8_t> bytes(kFramesPerRead * kReadCount *
                                       sizeof(int16_t),
                                   0);
  TEST_CHECK(base::WriteFile(path, bytes));
  base::Thread file_thread("raw-pcm-file-48khz");
  TEST_CHECK(file_thread.Start());

  FakeBackend backend;
  TestObserver observer;
  const PcmStreamDescriptor descriptor = MonoDescriptor(48000);
  PcmIngress ingress(descriptor, kFramesPerRead * kReadCount,
                     base::Seconds(5),
                     Capabilities(kFramesPerRead,
                                  kFramesPerRead * kReadCount,
                                  kFramesPerRead * kReadCount),
                     &backend, &observer);
  TestPcmSourceSession source_session(&ingress);
  RawPcmFileSource source(
      FileOptions(path, kFramesPerRead,
                  kFramesPerRead * sizeof(int16_t)),
      descriptor, &observer, file_thread.task_runner());
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());
  TEST_CHECK(source.Start(&source_session, 1).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_count == 1; }));
  base::RunLoop().RunUntilIdle();

  TEST_CHECK(observer.accepted_ranges.size() == kReadCount);
  TEST_CHECK(observer.submitted_ranges.size() == kReadCount);
  for (size_t index = 1; index < kReadCount; ++index) {
    TEST_CHECK(observer.accepted_ranges[index - 1].capture_end_ns ==
               observer.accepted_ranges[index].capture_start_ns);
    TEST_CHECK(observer.submitted_ranges[index - 1].capture_end_ns ==
               observer.submitted_ranges[index].capture_start_ns);
  }
  TEST_CHECK(*observer.accepted_ranges.front().capture_start_ns > 0);
  TEST_CHECK(*observer.accepted_ranges.back().capture_end_ns -
                 *observer.accepted_ranges.front().capture_start_ns ==
             256000000);
  TEST_CHECK(observer.source_errors.empty());
  TEST_CHECK(observer.backend_errors.empty());
  return true;
}

bool BackpressurePausesReadsWithinTheAggregateBudget() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  const base::FilePath path = temp_dir.GetPath().AppendASCII("audio.pcm");
  const std::vector<uint8_t> bytes = {1, 0, 2, 0, 3, 0, 4, 0, 5, 0};
  TEST_CHECK(base::WriteFile(path, bytes));
  base::Thread file_thread("raw-pcm-file");
  TEST_CHECK(file_thread.Start());

  FakeBackend backend;
  TestObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Seconds(5),
                     Capabilities(4, 4, 0), &backend, &observer);
  TestPcmSourceSession source_session(&ingress);
  RawPcmFileSource source(FileOptions(path, 2, 4), MonoDescriptor(),
                          &observer, file_thread.task_runner());
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());
  TEST_CHECK(source.Start(&source_session, 1).status == BackendCommandStatus::kAccepted);
  TEST_CHECK(RunUntil([&source]() {
    return source.state() == RawPcmFileSourceState::kWaitingForWritable;
  }));

  TEST_CHECK(!source.has_pending_retry());
  TEST_CHECK(source.pending_frames() == 0);
  TEST_CHECK(source.next_epoch_frame() == 4);
  TEST_CHECK(source.read_count() == 2);
  TEST_CHECK(source.bytes_read() == 8);
  TEST_CHECK(ingress.buffered_frames() + source.pending_frames() <=
             ingress.max_queued_frames());
  TEST_CHECK(backend.submitted.empty());
  RunFor(base::Milliseconds(20));
  TEST_CHECK(source.read_count() == 2);

  ingress.OnBackendWritable(4);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_count == 1; }));
  TEST_CHECK(source.next_epoch_frame() == 5);
  TEST_CHECK(source.read_count() == 4);
  TEST_CHECK(ingress.buffered_frames() + source.pending_frames() <=
             ingress.max_queued_frames());
  TEST_CHECK(backend.submitted.size() == 2);
  TEST_CHECK(backend.submitted[0].samples ==
             (std::vector<int16_t>{1, 2}));
  TEST_CHECK(backend.submitted[1].samples ==
             (std::vector<int16_t>{3, 4}));
  TEST_CHECK(backend.end_of_audio_count == 0);

  ingress.OnBackendWritable(4);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(backend.submitted.size() == 3);
  TEST_CHECK(backend.submitted[2].samples == (std::vector<int16_t>{5}));
  TEST_CHECK(backend.end_of_audio_count == 1);
  TEST_CHECK(observer.end_of_audio_accepted_count == 1);
  TEST_CHECK(observer.source_errors.empty());
  TEST_CHECK(observer.backend_errors.empty());
  return true;
}

bool PartialFrameEofIsMalformedAndDoesNotDrain() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  const base::FilePath path = temp_dir.GetPath().AppendASCII("partial.pcm");
  const std::vector<uint8_t> bytes = {1, 0, 2};
  TEST_CHECK(base::WriteFile(path, bytes));
  base::Thread file_thread("raw-pcm-file");
  TEST_CHECK(file_thread.Start());

  FakeBackend backend;
  TestObserver observer;
  PcmIngress ingress(MonoDescriptor(), 8, base::Seconds(5),
                     Capabilities(8, 8, 8), &backend, &observer);
  TestPcmSourceSession source_session(&ingress);
  RawPcmFileSource source(FileOptions(path, 4, 4), MonoDescriptor(),
                          &observer, file_thread.task_runner());
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());
  TEST_CHECK(source.Start(&source_session, 1).status == BackendCommandStatus::kAccepted);
  TEST_CHECK(RunUntil(
      [&observer]() { return observer.source_errors.size() == 1; }));

  TEST_CHECK(observer.source_errors[0].code == ErrorCode::kMalformedPcm);
  TEST_CHECK(observer.source_errors[0].next_epoch_frame == 1);
  TEST_CHECK(backend.submitted.size() == 1);
  TEST_CHECK(backend.submitted[0].samples == (std::vector<int16_t>{1}));
  TEST_CHECK(backend.end_of_audio_count == 0);
  TEST_CHECK(observer.eof_count == 0);
  return true;
}

bool NonRegularInputFailsDuringPreparation() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  base::Thread file_thread("raw-pcm-file");
  TEST_CHECK(file_thread.Start());

  TestObserver observer;
  RawPcmFileSource source(FileOptions(temp_dir.GetPath(), 4, 4),
                          MonoDescriptor(), &observer,
                          file_thread.task_runner());
  observer.source = &source;
  RawPcmFilePrepareResult prepared = PrepareAndWait(&source);

  TEST_CHECK(prepared.status == RawPcmFilePrepareStatus::kOpenFailed);
  TEST_CHECK(prepared.error_code == ErrorCode::kSourceAdapterStartupFailed);
  TEST_CHECK(source.state() == RawPcmFileSourceState::kFailed);
  TEST_CHECK(source.read_count() == 0);
  TEST_CHECK(observer.source_errors.empty());
  TEST_CHECK(observer.eof_count == 0);
  return true;
}

bool MissingFileFailsDuringPreparation() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  base::Thread file_thread("raw-pcm-file");
  TEST_CHECK(file_thread.Start());

  TestObserver observer;
  RawPcmFileSource source(
      FileOptions(temp_dir.GetPath().AppendASCII("missing.pcm"), 4, 4),
      MonoDescriptor(), &observer, file_thread.task_runner());
  observer.source = &source;
  RawPcmFilePrepareResult prepared = PrepareAndWait(&source);

  TEST_CHECK(prepared.status == RawPcmFilePrepareStatus::kOpenFailed);
  TEST_CHECK(prepared.error_code == ErrorCode::kSourceAdapterStartupFailed);
  TEST_CHECK(source.state() == RawPcmFileSourceState::kFailed);
  TEST_CHECK(observer.source_errors.empty());
  return true;
}

bool EachReadIsHardCapped() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  const base::FilePath path = temp_dir.GetPath().AppendASCII("bounded.pcm");
  const std::vector<uint8_t> bytes(kMaxRawPcmFileReadBytes + 2, 0);
  TEST_CHECK(base::WriteFile(path, bytes));
  base::Thread file_thread("raw-pcm-file");
  TEST_CHECK(file_thread.Start());

  TestObserver observer;
  RawPcmFileSource source(
      FileOptions(path, 40000, std::numeric_limits<size_t>::max()),
      MonoDescriptor(), &observer, file_thread.task_runner());
  observer.source = &source;
  TEST_CHECK(source.configuration_validation().ok());
  TEST_CHECK(PrepareAndWait(&source).ok());

  FakeBackend backend;
  PcmIngress ingress(MonoDescriptor(), 40000, base::Seconds(5),
                     Capabilities(40000, 40000, 40000), &backend, &observer);
  TestPcmSourceSession source_session(&ingress);
  TEST_CHECK(source.Start(&source_session, 1).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_count == 1; }));
  base::RunLoop().RunUntilIdle();

  TEST_CHECK(source.read_count() == 3);
  TEST_CHECK(source.bytes_read() == bytes.size());
  TEST_CHECK(backend.submitted.size() == 2);
  TEST_CHECK(backend.submitted[0].frame_count ==
             kMaxRawPcmFileReadBytes / sizeof(int16_t));
  TEST_CHECK(backend.submitted[1].frame_count == 1);
  TEST_CHECK(backend.end_of_audio_count == 1);
  TEST_CHECK(observer.source_errors.empty());
  TEST_CHECK(observer.backend_errors.empty());
  return true;
}

bool RealtimePacingUsesFrameIndexedDeadlines() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  const base::FilePath path = temp_dir.GetPath().AppendASCII("paced.pcm");
  const std::vector<uint8_t> bytes = {1, 0, 2, 0};
  TEST_CHECK(base::WriteFile(path, bytes));
  base::Thread file_thread("raw-pcm-file");
  TEST_CHECK(file_thread.Start());

  FakeBackend backend;
  TestObserver observer;
  PcmIngress ingress(MonoDescriptor(10), 4, base::Seconds(5),
                     Capabilities(4, 4, 4), &backend, &observer);
  TestPcmSourceSession source_session(&ingress);
  RawPcmFileSource source(FileOptions(path, 1, 2, true), MonoDescriptor(10),
                          &observer, file_thread.task_runner());
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());
  const base::TimeTicks started = base::TimeTicks::Now();
  TEST_CHECK(source.Start(&source_session, 1).status == BackendCommandStatus::kAccepted);
  TEST_CHECK(RunUntil([&backend, &source]() {
    return backend.submitted.size() == 1 &&
           source.state() == RawPcmFileSourceState::kPacing;
  }));

  TEST_CHECK(source.read_count() == 1);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_count == 1; },
                      base::Seconds(1)));
  const base::TimeDelta elapsed = base::TimeTicks::Now() - started;
  TEST_CHECK(elapsed >= base::Milliseconds(150));
  TEST_CHECK(backend.submitted.size() == 2);
  TEST_CHECK(source.read_count() == 3);
  TEST_CHECK(backend.end_of_audio_count == 1);
  TEST_CHECK(observer.source_errors.empty());
  return true;
}

bool CancelSuppressesPendingPacingWork() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  const base::FilePath path = temp_dir.GetPath().AppendASCII("cancel.pcm");
  const std::vector<uint8_t> bytes = {1, 0, 2, 0, 3, 0};
  TEST_CHECK(base::WriteFile(path, bytes));
  base::Thread file_thread("raw-pcm-file");
  TEST_CHECK(file_thread.Start());

  FakeBackend backend;
  TestObserver observer;
  PcmIngress ingress(MonoDescriptor(10), 4, base::Seconds(5),
                     Capabilities(4, 4, 4), &backend, &observer);
  TestPcmSourceSession source_session(&ingress);
  RawPcmFileSource source(FileOptions(path, 1, 2, true), MonoDescriptor(10),
                          &observer, file_thread.task_runner());
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());
  TEST_CHECK(source.Start(&source_session, 1).status == BackendCommandStatus::kAccepted);
  TEST_CHECK(RunUntil([&backend, &source]() {
    return backend.submitted.size() == 1 &&
           source.state() == RawPcmFileSourceState::kPacing;
  }));

  source.Cancel();
  RunFor(base::Milliseconds(150));
  TEST_CHECK(source.state() == RawPcmFileSourceState::kCancelled);
  TEST_CHECK(source.read_count() == 1);
  TEST_CHECK(backend.submitted.size() == 1);
  TEST_CHECK(backend.end_of_audio_count == 0);
  TEST_CHECK(observer.eof_count == 0);
  TEST_CHECK(observer.source_errors.empty());
  return true;
}

bool SessionDestructionCancelsPostedSourceWork() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  const base::FilePath path = temp_dir.GetPath().AppendASCII("expired-session.pcm");
  TEST_CHECK(base::WriteFile(path, std::vector<uint8_t>{1, 0, 2, 0}));
  base::Thread file_thread("raw-pcm-expired-session-file");
  TEST_CHECK(file_thread.Start());

  FakeBackend backend;
  TestObserver observer;
  PcmIngress ingress(MonoDescriptor(), 4, base::Seconds(5),
                     Capabilities(4, 4, 4), &backend, &observer);
  auto source_session = std::make_unique<TestPcmSourceSession>(&ingress);
  RawPcmFileSource source(FileOptions(path, 2, 4), MonoDescriptor(), &observer,
                          file_thread.task_runner());
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());
  TEST_CHECK(source.Start(source_session.get(), 1).status ==
             BackendCommandStatus::kAccepted);

  source_session.reset();
  RunFor(base::Milliseconds(20));
  TEST_CHECK(source.state() == RawPcmFileSourceState::kCancelled);
  TEST_CHECK(source.read_count() == 0);
  TEST_CHECK(backend.submitted.empty());
  TEST_CHECK(backend.end_of_audio_count == 0);
  TEST_CHECK(observer.eof_count == 0);
  TEST_CHECK(observer.source_errors.empty());
  return true;
}

using TestFunction = bool (*)();

struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"IncrementalIrregularReadsAreUnpacedByDefault",
       &IncrementalIrregularReadsAreUnpacedByDefault},
      {"FortyEightKhzCaptureRangesRemainExactlyAdjacent",
       &FortyEightKhzCaptureRangesRemainExactlyAdjacent},
      {"BackpressurePausesReadsWithinTheAggregateBudget",
       &BackpressurePausesReadsWithinTheAggregateBudget},
      {"PartialFrameEofIsMalformedAndDoesNotDrain",
       &PartialFrameEofIsMalformedAndDoesNotDrain},
      {"NonRegularInputFailsDuringPreparation",
       &NonRegularInputFailsDuringPreparation},
      {"MissingFileFailsDuringPreparation",
       &MissingFileFailsDuringPreparation},
      {"EachReadIsHardCapped", &EachReadIsHardCapped},
      {"RealtimePacingUsesFrameIndexedDeadlines",
       &RealtimePacingUsesFrameIndexedDeadlines},
      {"CancelSuppressesPendingPacingWork",
       &CancelSuppressesPendingPacingWork},
      {"SessionDestructionCancelsPostedSourceWork",
       &SessionDestructionCancelsPostedSourceWork},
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
              << " raw PCM file source tests." << std::endl;
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace
}  // namespace speech_harness

int main() {
  base::SingleThreadTaskExecutor task_executor;
  return speech_harness::RunTests();
}
