#include "tools/speech_harness/raw_tcp_pcm_source.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include "base/files/file_descriptor_watcher_posix.h"
#include "base/files/scoped_file.h"
#include "base/functional/bind.h"
#include "base/location.h"
#include "base/posix/eintr_wrapper.h"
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

PcmStreamDescriptor MonoDescriptor(uint32_t sample_rate_hz = 48000) {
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
  capabilities.supports_source_boundaries = true;
  return capabilities;
}

RawTcpPcmSourceOptions TcpOptions(uint16_t port,
                                 uint64_t max_frames_per_read,
                                 size_t max_bytes_per_read,
                                 bool stop_on_eof,
                                 bool persistent_listener = false) {
  RawTcpPcmSourceOptions options;
  options.listen_address = "127.0.0.1";
  options.listen_port = port;
  options.max_frames_per_read = max_frames_per_read;
  options.max_bytes_per_read = max_bytes_per_read;
  options.stop_on_eof = stop_on_eof;
  options.persistent_listener = persistent_listener;
  return options;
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

RawTcpPcmPrepareResult PrepareAndWait(RawTcpPcmSource* source) {
  RawTcpPcmPrepareResult result;
  base::RunLoop run_loop;
  source->Prepare(base::BindOnce(
      [](RawTcpPcmPrepareResult* output, base::OnceClosure quit,
         RawTcpPcmPrepareResult prepared) {
        *output = std::move(prepared);
        std::move(quit).Run();
      },
      &result, run_loop.QuitClosure()));
  run_loop.Run();
  return result;
}

base::ScopedFD ConnectTo(uint16_t port) {
  base::ScopedFD client(HANDLE_EINTR(
      socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, IPPROTO_TCP)));
  if (!client.is_valid()) {
    return {};
  }
  sockaddr_in address = {};
  address.sin_family = AF_INET;
  address.sin_port = htons(port);
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (HANDLE_EINTR(connect(client.get(),
                           reinterpret_cast<const sockaddr*>(&address),
                           sizeof(address))) != 0) {
    return {};
  }
  return client;
}

bool SendAll(int descriptor, std::span<const uint8_t> bytes) {
  size_t offset = 0;
  while (offset < bytes.size()) {
    const ssize_t sent = HANDLE_EINTR(
        send(descriptor, bytes.data() + offset, bytes.size() - offset, 0));
    if (sent <= 0) {
      return false;
    }
    offset += static_cast<size_t>(sent);
  }
  return true;
}

void CloseProducer(base::ScopedFD* producer) {
  if (producer->is_valid()) {
    HANDLE_EINTR(shutdown(producer->get(), SHUT_WR));
    producer->reset();
  }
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
              "Fake backend received invalid TCP audio."};
    }
    SubmittedAudio audio;
    audio.source_epoch = frame.source_epoch;
    audio.first_epoch_frame = frame.first_epoch_frame;
    audio.frame_count = frame.frame_count;
    audio.first_session_frame = frame.first_session_frame;
    audio.capture_time_ns = frame.capture_time_ns;
    audio.samples.assign(frame.samples->begin() + frame.first_sample,
                         frame.samples->begin() + frame.first_sample +
                             frame.frame_count);
    submitted.push_back(std::move(audio));
    return {AudioSubmitStatus::kAccepted, 0, 0, {}};
  }

  BackendCommandResult UpdateContext(RecognitionContextUpdate) override {
    return {BackendCommandStatus::kAccepted, {}};
  }

  BackendCommandResult SourceBoundaryBarrier(SourceBoundary boundary) override {
    boundaries.push_back(std::move(boundary));
    return {BackendCommandStatus::kAccepted, {}};
  }

  EndOfAudioResult EndOfAudio() override {
    ++end_of_audio_count;
    return {EndOfAudioStatus::kAccepted, {}};
  }

  void Abort() override { ++abort_count; }

  std::vector<SubmittedAudio> submitted;
  std::vector<SourceBoundary> boundaries;
  int end_of_audio_count = 0;
  int abort_count = 0;
};

class TestPcmSourceSession final : public PcmSourceSession {
 public:
  TestPcmSourceSession(
      PcmIngress* ingress,
      bool stop_on_eof,
      SourceErrorPolicy source_error_policy = SourceErrorPolicy::kAbortSession)
      : ingress_(ingress),
        stop_on_eof_(stop_on_eof),
        source_error_policy_(source_error_policy) {}

  base::WeakPtr<PcmSourceSession> GetWeakPtr() override {
    return weak_factory_.GetWeakPtr();
  }

  const PcmStreamDescriptor& pcm_descriptor() const override {
    return ingress_->descriptor();
  }

  uint64_t max_queued_audio_frames() const override {
    return ingress_->max_queued_frames();
  }

  bool ready_for_source() const override { return ready_; }

  SourceEofPolicy source_eof_policy() const override {
    return stop_on_eof_ ? SourceEofPolicy::kStopAndDrain
                        : SourceEofPolicy::kAwaitReconnect;
  }

  SourceErrorPolicy source_error_policy() const override {
    return source_error_policy_;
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
    runtime_failures.push_back(
        {code, 0, ingress_->next_session_frame(), std::move(diagnostic)});
    ready_ = false;
    ingress_->AbortAndTakeDiscardedRanges();
    return {SessionCommandStatus::kAccepted,
            ingress_->next_session_frame(), {}};
  }

  BackendCommandResult OpenSourceEpoch(SourceEpochId source_epoch,
                                       SourceEpochTiming timing) override {
    BackendCommandResult opened =
        ingress_->OpenEpoch(source_epoch, std::move(timing));
    if (opened.status == BackendCommandStatus::kAccepted) {
      opened_epochs.push_back(source_epoch);
    }
    return opened;
  }

  IngressAcceptResult SubmitAudio(PcmAudioFrame* frame) override {
    if (reject_next_submission_as_invalid) {
      reject_next_submission_as_invalid = false;
      const SourceEpochId source_epoch = frame ? frame->source_epoch : 0;
      HandleSourceError(source_epoch, ErrorCode::kMalformedPcm,
                        "Test source session rejected decoded TCP audio.");
      return {AudioSubmitStatus::kInvalid,
              frame ? frame->frame_count : 0,
              ingress_->writable_frames(), std::nullopt,
              "Test source session rejected decoded TCP audio."};
    }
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
    if (stop_on_eof_) {
      BackendCommandResult closed = ingress_->CloseEpoch(ending_epoch);
      if (closed.status != BackendCommandStatus::kAccepted) {
        return {SessionCommandStatus::kInvalidState, std::nullopt,
                std::move(closed.diagnostic)};
      }
      BackendCommandResult ended = ingress_->RequestEndOfAudio();
      ready_ = false;
      return {ended.status == BackendCommandStatus::kAccepted
                  ? SessionCommandStatus::kAccepted
                  : SessionCommandStatus::kInvalidState,
              ingress_->next_session_frame(), std::move(ended.diagnostic)};
    }
    BackendCommandResult boundary =
        ingress_->CloseEpochAndQueueSourceBoundary(
            ending_epoch, SourceBoundaryReason::kReconnect);
    return {boundary.status == BackendCommandStatus::kAccepted
                ? SessionCommandStatus::kAccepted
                : SessionCommandStatus::kInvalidState,
            ingress_->next_session_frame(), std::move(boundary.diagnostic)};
  }

  SessionCommandResult HandleSourceError(SourceEpochId source_epoch,
                                         ErrorCode code,
                                         std::string diagnostic) override {
    source_errors.push_back(
        {code, source_epoch, 0, std::move(diagnostic)});
    if (source_error_policy_ == SourceErrorPolicy::kAbortSession) {
      ready_ = false;
      ingress_->AbortAndTakeDiscardedRanges();
      return {SessionCommandStatus::kAccepted,
              ingress_->next_session_frame(), {}};
    }

    BackendCommandResult boundary;
    if (source_error_policy_ ==
        SourceErrorPolicy::kDrainThenAwaitReconnect) {
      boundary = ingress_->CloseEpochAndQueueSourceBoundary(
          source_epoch, SourceBoundaryReason::kSourceError);
    } else {
      EndEpochImmediatelyResult ended =
          ingress_->EndEpochImmediatelyForSourceError(source_epoch);
      boundary = {ended.status, std::move(ended.diagnostic)};
    }
    return {boundary.status == BackendCommandStatus::kAccepted
                ? SessionCommandStatus::kAccepted
                : SessionCommandStatus::kInvalidState,
            ingress_->next_session_frame(), std::move(boundary.diagnostic)};
  }

  PcmIngress* const ingress_;
  const bool stop_on_eof_;
  const SourceErrorPolicy source_error_policy_;
  bool ready_ = true;
  bool reject_next_submission_as_invalid = false;
  base::RepeatingCallback<void(uint64_t)> writable_callback;
  std::optional<std::string> startup_failure;
  std::vector<SourceEpochId> opened_epochs;
  std::vector<RawTcpPcmSourceError> source_errors;
  std::vector<RawTcpPcmSourceError> runtime_failures;
  base::WeakPtrFactory<TestPcmSourceSession> weak_factory_{this};
};

class TestObserver final : public PcmIngressObserver,
                           public RawTcpPcmSourceObserver {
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
    const SourceEpochId ending_epoch = boundary.ending_epoch;
    accepted_boundaries.push_back(std::move(boundary));
    if (source && auto_notify_source_epoch_ready) {
      source->OnSourceEpochReady(ending_epoch);
    }
  }

  void OnIngressEndOfAudioAccepted(int64_t) override {
    ++end_of_audio_accepted_count;
  }

  void OnRawTcpPcmConnected(SourceEpochId source_epoch) override {
    connected_epochs.push_back(source_epoch);
  }

  void OnRawTcpPcmEof(SourceEpochId source_epoch,
                      uint64_t total_frames,
                      bool awaiting_reconnect) override {
    eof_epochs.push_back(source_epoch);
    eof_frames.push_back(total_frames);
    eof_awaiting_reconnect.push_back(awaiting_reconnect);
  }

  void OnRawTcpPcmError(RawTcpPcmSourceError error) override {
    source_errors.push_back(std::move(error));
  }

  RawTcpPcmSource* source = nullptr;
  bool auto_notify_source_epoch_ready = true;
  std::vector<uint64_t> writable_notifications;
  std::vector<SourceRange> accepted_ranges;
  std::vector<SourceRange> submitted_ranges;
  std::vector<SourceBoundary> accepted_boundaries;
  std::vector<BackendError> backend_errors;
  std::vector<SourceEpochId> connected_epochs;
  std::vector<SourceEpochId> eof_epochs;
  std::vector<uint64_t> eof_frames;
  std::vector<bool> eof_awaiting_reconnect;
  std::vector<RawTcpPcmSourceError> source_errors;
  int end_of_audio_accepted_count = 0;
};

bool ListenerWaitsForReadinessAndDecodesOneByteReads() {
  TestObserver observer;
  RawTcpPcmSource source(TcpOptions(0, 2, 1, true), MonoDescriptor(),
                         &observer);
  observer.source = &source;
  TEST_CHECK(source.configuration_validation().ok());
  const RawTcpPcmPrepareResult prepared = PrepareAndWait(&source);
  TEST_CHECK(prepared.ok());
  TEST_CHECK(prepared.bound_port != 0);

  base::ScopedFD producer = ConnectTo(prepared.bound_port);
  TEST_CHECK(producer.is_valid());
  const std::vector<uint8_t> bytes = {1, 0, 2, 0, 3, 0};
  TEST_CHECK(SendAll(producer.get(), bytes));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(source.connection_count() == 0);
  TEST_CHECK(source.bytes_read() == 0);

  FakeBackend backend;
  PcmIngress ingress(MonoDescriptor(), 8, base::Seconds(5),
                     Capabilities(8, 8, 8), &backend, &observer);
  TestPcmSourceSession source_session(&ingress, true);
  TEST_CHECK(source.Start(&source_session, 1).status ==
             BackendCommandStatus::kAccepted);
  CloseProducer(&producer);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_epochs.size() == 1; }));
  base::RunLoop().RunUntilIdle();

  TEST_CHECK(source.state() == RawTcpPcmSourceState::kCompleted);
  TEST_CHECK(source.connection_count() == 1);
  TEST_CHECK(source.read_count() == bytes.size());
  TEST_CHECK(source.bytes_read() == bytes.size());
  TEST_CHECK(source.next_epoch_frame() == 3);
  TEST_CHECK(observer.connected_epochs == (std::vector<SourceEpochId>{1}));
  TEST_CHECK(observer.eof_epochs == (std::vector<SourceEpochId>{1}));
  TEST_CHECK(observer.eof_frames == (std::vector<uint64_t>{3}));
  TEST_CHECK(observer.eof_awaiting_reconnect == (std::vector<bool>{false}));
  TEST_CHECK(backend.submitted.size() == 3);
  TEST_CHECK(backend.submitted[0].samples == (std::vector<int16_t>{1}));
  TEST_CHECK(backend.submitted[1].samples == (std::vector<int16_t>{2}));
  TEST_CHECK(backend.submitted[2].samples == (std::vector<int16_t>{3}));
  TEST_CHECK(std::ranges::none_of(
      backend.submitted,
      [](const SubmittedAudio& audio) { return audio.capture_time_ns.has_value(); }));
  TEST_CHECK(backend.end_of_audio_count == 1);
  TEST_CHECK(observer.end_of_audio_accepted_count == 1);
  TEST_CHECK(observer.source_errors.empty());
  TEST_CHECK(observer.backend_errors.empty());
  return true;
}

bool PersistentListenerSeparatesRecognitionSessions() {
  TestObserver observer;
  RawTcpPcmSource source(TcpOptions(0, 4, 8, true, true), MonoDescriptor(),
                         &observer);
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());
  const uint16_t bound_port = source.bound_port();

  FakeBackend first_backend;
  PcmIngress first_ingress(MonoDescriptor(), 8, base::Seconds(5),
                           Capabilities(8, 8, 8), &first_backend, &observer);
  TestPcmSourceSession first_session(&first_ingress, true);
  TEST_CHECK(source.Start(&first_session, 1).status ==
             BackendCommandStatus::kAccepted);
  base::ScopedFD first = ConnectTo(bound_port);
  TEST_CHECK(first.is_valid());
  TEST_CHECK(SendAll(first.get(), std::vector<uint8_t>{1, 0, 2, 0}));
  CloseProducer(&first);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_epochs.size() == 1; }));
  TEST_CHECK(source.state() == RawTcpPcmSourceState::kWaitingForSession);
  TEST_CHECK(source.bound_port() == bound_port);
  TEST_CHECK(first_backend.submitted.size() == 1);
  TEST_CHECK(first_backend.submitted[0].samples ==
             (std::vector<int16_t>{1, 2}));

  FakeBackend second_backend;
  PcmIngress second_ingress(MonoDescriptor(), 8, base::Seconds(5),
                            Capabilities(8, 8, 8), &second_backend, &observer);
  TestPcmSourceSession second_session(&second_ingress, true);
  TEST_CHECK(source.Start(&second_session, 1).status ==
             BackendCommandStatus::kAccepted);
  base::ScopedFD second = ConnectTo(bound_port);
  TEST_CHECK(second.is_valid());
  TEST_CHECK(SendAll(second.get(), std::vector<uint8_t>{3, 0, 4, 0}));
  CloseProducer(&second);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_epochs.size() == 2; }));
  TEST_CHECK(source.state() == RawTcpPcmSourceState::kWaitingForSession);
  TEST_CHECK(source.connection_count() == 2);
  TEST_CHECK(second_backend.submitted.size() == 1);
  TEST_CHECK(second_backend.submitted[0].first_session_frame == 0);
  TEST_CHECK(second_backend.submitted[0].samples ==
             (std::vector<int16_t>{3, 4}));
  TEST_CHECK(first_backend.submitted.size() == 1);
  TEST_CHECK(observer.connected_epochs ==
             (std::vector<SourceEpochId>{1, 1}));
  TEST_CHECK(observer.source_errors.empty());
  source.Cancel();
  return true;
}

bool PersistentListenerDetachesAnActiveSession() {
  TestObserver observer;
  RawTcpPcmSource source(TcpOptions(0, 4, 8, true, true), MonoDescriptor(),
                         &observer);
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());
  const uint16_t bound_port = source.bound_port();

  FakeBackend first_backend;
  PcmIngress first_ingress(MonoDescriptor(), 8, base::Seconds(5),
                           Capabilities(8, 8, 8), &first_backend, &observer);
  TestPcmSourceSession first_session(&first_ingress, true);
  TEST_CHECK(source.Start(&first_session, 1).status ==
             BackendCommandStatus::kAccepted);
  base::ScopedFD first = ConnectTo(bound_port);
  TEST_CHECK(first.is_valid());
  TEST_CHECK(SendAll(first.get(), std::vector<uint8_t>{5, 0}));
  TEST_CHECK(RunUntil([&source]() { return source.bytes_read() == 2; }));
  TEST_CHECK(source.DetachSession().status == BackendCommandStatus::kAccepted);
  TEST_CHECK(source.state() == RawTcpPcmSourceState::kWaitingForSession);
  first.reset();

  FakeBackend second_backend;
  PcmIngress second_ingress(MonoDescriptor(), 8, base::Seconds(5),
                            Capabilities(8, 8, 8), &second_backend, &observer);
  TestPcmSourceSession second_session(&second_ingress, true);
  TEST_CHECK(source.Start(&second_session, 1).status ==
             BackendCommandStatus::kAccepted);
  base::ScopedFD second = ConnectTo(bound_port);
  TEST_CHECK(second.is_valid());
  TEST_CHECK(SendAll(second.get(), std::vector<uint8_t>{6, 0}));
  CloseProducer(&second);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_epochs.size() == 1; }));
  TEST_CHECK(second_backend.submitted.size() == 1);
  TEST_CHECK(second_backend.submitted[0].samples ==
             (std::vector<int16_t>{6}));
  TEST_CHECK(first_backend.submitted.size() == 1);
  TEST_CHECK(first_backend.submitted[0].samples ==
             (std::vector<int16_t>{5}));
  source.Cancel();
  return true;
}

bool PersistentListenerBoundsPendingProducers() {
  TestObserver observer;
  RawTcpPcmSource source(TcpOptions(0, 4, 8, true, true), MonoDescriptor(),
                         &observer);
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());
  const uint16_t bound_port = source.bound_port();

  FakeBackend first_backend;
  PcmIngress first_ingress(MonoDescriptor(), 8, base::Seconds(5),
                           Capabilities(8, 8, 8), &first_backend, &observer);
  TestPcmSourceSession first_session(&first_ingress, true);
  TEST_CHECK(source.Start(&first_session, 1).status ==
             BackendCommandStatus::kAccepted);
  base::ScopedFD first = ConnectTo(bound_port);
  TEST_CHECK(first.is_valid());
  TEST_CHECK(SendAll(first.get(), std::vector<uint8_t>{1, 0}));
  TEST_CHECK(RunUntil([&source]() { return source.connection_count() == 1; }));

  base::ScopedFD pending = ConnectTo(bound_port);
  TEST_CHECK(pending.is_valid());
  TEST_CHECK(SendAll(pending.get(), std::vector<uint8_t>{2, 0}));
  TEST_CHECK(RunUntil([&source]() { return source.has_pending_connection(); }));
  base::ScopedFD rejected = ConnectTo(bound_port);
  TEST_CHECK(rejected.is_valid());
  TEST_CHECK(RunUntil(
      [&source]() { return source.rejected_connection_count() == 1; }));
  CloseProducer(&rejected);

  CloseProducer(&first);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_epochs.size() == 1; }));
  TEST_CHECK(source.state() == RawTcpPcmSourceState::kWaitingForSession);
  TEST_CHECK(source.has_pending_connection());
  TEST_CHECK(source.DetachSession().status == BackendCommandStatus::kAccepted);

  FakeBackend second_backend;
  PcmIngress second_ingress(MonoDescriptor(), 8, base::Seconds(5),
                            Capabilities(8, 8, 8), &second_backend, &observer);
  TestPcmSourceSession second_session(&second_ingress, true);
  TEST_CHECK(source.Start(&second_session, 1).status ==
             BackendCommandStatus::kAccepted);
  CloseProducer(&pending);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_epochs.size() == 2; }));
  TEST_CHECK(second_backend.submitted.size() == 1);
  TEST_CHECK(second_backend.submitted[0].samples ==
             (std::vector<int16_t>{2}));
  TEST_CHECK(source.connection_count() == 2);
  TEST_CHECK(source.rejected_connection_count() == 1);
  TEST_CHECK(!source.has_pending_connection());
  source.Cancel();
  return true;
}

bool PersistentListenerRecoversAfterMalformedSession() {
  TestObserver observer;
  RawTcpPcmSource source(TcpOptions(0, 4, 8, true, true), MonoDescriptor(),
                         &observer);
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());
  const uint16_t bound_port = source.bound_port();

  FakeBackend malformed_backend;
  PcmIngress malformed_ingress(MonoDescriptor(), 8, base::Seconds(5),
                               Capabilities(8, 8, 8), &malformed_backend,
                               &observer);
  TestPcmSourceSession malformed_session(&malformed_ingress, true);
  TEST_CHECK(source.Start(&malformed_session, 1).status ==
             BackendCommandStatus::kAccepted);
  base::ScopedFD malformed = ConnectTo(bound_port);
  TEST_CHECK(malformed.is_valid());
  TEST_CHECK(SendAll(malformed.get(), std::vector<uint8_t>{0x7f}));
  CloseProducer(&malformed);
  TEST_CHECK(RunUntil([&observer]() { return observer.source_errors.size() == 1; }));
  TEST_CHECK(source.state() == RawTcpPcmSourceState::kWaitingForSession);
  TEST_CHECK(observer.source_errors[0].code == ErrorCode::kMalformedPcm);
  TEST_CHECK(source.DetachSession().status == BackendCommandStatus::kAccepted);

  FakeBackend valid_backend;
  PcmIngress valid_ingress(MonoDescriptor(), 8, base::Seconds(5),
                           Capabilities(8, 8, 8), &valid_backend, &observer);
  TestPcmSourceSession valid_session(&valid_ingress, true);
  TEST_CHECK(source.Start(&valid_session, 1).status ==
             BackendCommandStatus::kAccepted);
  base::ScopedFD valid = ConnectTo(bound_port);
  TEST_CHECK(valid.is_valid());
  TEST_CHECK(SendAll(valid.get(), std::vector<uint8_t>{9, 0}));
  CloseProducer(&valid);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_epochs.size() == 1; }));
  TEST_CHECK(valid_backend.submitted.size() == 1);
  TEST_CHECK(valid_backend.submitted[0].first_session_frame == 0);
  TEST_CHECK(valid_backend.submitted[0].samples ==
             (std::vector<int16_t>{9}));
  TEST_CHECK(source.connection_count() == 2);
  source.Cancel();
  return true;
}

bool BackpressureStopsSocketReadAheadAndResumesExactly() {
  TestObserver observer;
  RawTcpPcmSource source(TcpOptions(0, 2, 4, true), MonoDescriptor(),
                         &observer);
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());

  FakeBackend backend;
  PcmIngress ingress(MonoDescriptor(), 2, base::Seconds(5),
                     Capabilities(2, 2, 0), &backend, &observer);
  TestPcmSourceSession source_session(&ingress, true);
  TEST_CHECK(source.Start(&source_session, 1).status ==
             BackendCommandStatus::kAccepted);
  base::ScopedFD producer = ConnectTo(source.bound_port());
  TEST_CHECK(producer.is_valid());
  const std::vector<uint8_t> bytes = {
      1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0};
  TEST_CHECK(SendAll(producer.get(), bytes));

  const bool reached_backpressure = RunUntil([&source]() {
    return source.state() == RawTcpPcmSourceState::kWaitingForWritable;
  });
  if (!reached_backpressure) {
    std::cerr << "backpressure state=" << static_cast<int>(source.state())
              << " bytes=" << source.bytes_read()
              << " source_errors=" << observer.source_errors.size()
              << " backend_errors=" << observer.backend_errors.size()
              << std::endl;
  }
  TEST_CHECK(reached_backpressure);
  TEST_CHECK(source.bytes_read() == 4);
  TEST_CHECK(backend.submitted.empty());

  ingress.OnBackendWritable(2);
  TEST_CHECK(RunUntil([&source]() { return source.bytes_read() == 8; }));
  TEST_CHECK(RunUntil([&source]() {
    return source.state() == RawTcpPcmSourceState::kWaitingForWritable;
  }));
  TEST_CHECK(backend.submitted.size() == 1);
  TEST_CHECK(backend.submitted[0].samples == (std::vector<int16_t>{1, 2}));

  ingress.OnBackendWritable(2);
  CloseProducer(&producer);
  TEST_CHECK(RunUntil([&source]() { return source.bytes_read() == 12; }));
  TEST_CHECK(RunUntil([&source]() {
    return source.state() == RawTcpPcmSourceState::kWaitingForWritable;
  }));
  TEST_CHECK(backend.submitted.size() == 2);
  TEST_CHECK(backend.submitted[1].samples == (std::vector<int16_t>{3, 4}));

  ingress.OnBackendWritable(2);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_epochs.size() == 1; }));
  TEST_CHECK(backend.submitted.size() == 3);
  TEST_CHECK(backend.submitted[2].samples == (std::vector<int16_t>{5, 6}));
  TEST_CHECK(source.next_epoch_frame() == 6);
  TEST_CHECK(observer.source_errors.empty());
  TEST_CHECK(observer.backend_errors.empty());
  return true;
}

bool CleanEofReconnectsWithIncreasingEpochs() {
  TestObserver observer;
  observer.auto_notify_source_epoch_ready = false;
  RawTcpPcmSource source(TcpOptions(0, 4, 8, false), MonoDescriptor(),
                         &observer);
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());

  FakeBackend backend;
  PcmIngress ingress(MonoDescriptor(), 8, base::Seconds(5),
                     Capabilities(8, 8, 8), &backend, &observer);
  TestPcmSourceSession source_session(&ingress, false);
  TEST_CHECK(source.Start(&source_session, 1).status ==
             BackendCommandStatus::kAccepted);

  base::ScopedFD first = ConnectTo(source.bound_port());
  TEST_CHECK(first.is_valid());
  TEST_CHECK(SendAll(first.get(), std::vector<uint8_t>{1, 0, 2, 0}));
  CloseProducer(&first);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_epochs.size() == 1; }));
  TEST_CHECK(RunUntil(
      [&observer]() { return observer.accepted_boundaries.size() == 1; }));
  TEST_CHECK(source.state() ==
             RawTcpPcmSourceState::kWaitingForReconnectBoundary);
  source.OnSourceEpochReady(2);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(source.state() ==
             RawTcpPcmSourceState::kWaitingForReconnectBoundary);
  source.OnSourceEpochReady(1);
  TEST_CHECK(RunUntil([&source]() {
    return source.state() == RawTcpPcmSourceState::kAccepting;
  }));
  TEST_CHECK(observer.eof_epochs == (std::vector<SourceEpochId>{1}));
  TEST_CHECK(observer.eof_awaiting_reconnect == (std::vector<bool>{true}));

  base::ScopedFD second = ConnectTo(source.bound_port());
  TEST_CHECK(second.is_valid());
  TEST_CHECK(SendAll(second.get(), std::vector<uint8_t>{3, 0, 4, 0}));
  CloseProducer(&second);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_epochs.size() == 2; }));
  TEST_CHECK(RunUntil(
      [&observer]() { return observer.accepted_boundaries.size() == 2; }));
  source.OnSourceEpochReady(1);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(source.state() ==
             RawTcpPcmSourceState::kWaitingForReconnectBoundary);
  source.OnSourceEpochReady(2);
  TEST_CHECK(RunUntil([&source]() {
    return source.state() == RawTcpPcmSourceState::kAccepting;
  }));

  TEST_CHECK(observer.connected_epochs ==
             (std::vector<SourceEpochId>{1, 2}));
  TEST_CHECK(observer.eof_epochs == (std::vector<SourceEpochId>{1, 2}));
  TEST_CHECK(observer.eof_frames == (std::vector<uint64_t>{2, 2}));
  TEST_CHECK(source_session.opened_epochs ==
             (std::vector<SourceEpochId>{1, 2}));
  TEST_CHECK(backend.boundaries.size() == 2);
  TEST_CHECK(backend.submitted.size() == 2);
  TEST_CHECK(backend.submitted[0].source_epoch == 1);
  TEST_CHECK(backend.submitted[0].first_session_frame == 0);
  TEST_CHECK(backend.submitted[1].source_epoch == 2);
  TEST_CHECK(backend.submitted[1].first_session_frame == 2);
  TEST_CHECK(observer.accepted_ranges.size() == 2);
  TEST_CHECK(observer.accepted_ranges[0].end_session_frame ==
             observer.accepted_ranges[1].first_session_frame);
  TEST_CHECK(observer.source_errors.empty());
  TEST_CHECK(observer.backend_errors.empty());
  source.Cancel();
  return true;
}

bool PartialSampleAtEofFailsAsMalformedPcm() {
  TestObserver observer;
  RawTcpPcmSource source(TcpOptions(0, 4, 8, true), MonoDescriptor(),
                         &observer);
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());

  FakeBackend backend;
  PcmIngress ingress(MonoDescriptor(), 8, base::Seconds(5),
                     Capabilities(8, 8, 8), &backend, &observer);
  TestPcmSourceSession source_session(&ingress, true);
  TEST_CHECK(source.Start(&source_session, 1).status ==
             BackendCommandStatus::kAccepted);
  base::ScopedFD producer = ConnectTo(source.bound_port());
  TEST_CHECK(producer.is_valid());
  TEST_CHECK(SendAll(producer.get(), std::vector<uint8_t>{0x7f}));
  CloseProducer(&producer);

  TEST_CHECK(RunUntil([&observer]() { return !observer.source_errors.empty(); }));
  TEST_CHECK(source.state() == RawTcpPcmSourceState::kFailed);
  TEST_CHECK(observer.source_errors.size() == 1);
  TEST_CHECK(observer.source_errors[0].code == ErrorCode::kMalformedPcm);
  TEST_CHECK(observer.source_errors[0].source_epoch == 1);
  TEST_CHECK(source_session.source_errors.size() == 1);
  TEST_CHECK(source_session.source_errors[0].code == ErrorCode::kMalformedPcm);
  TEST_CHECK(backend.submitted.empty());
  TEST_CHECK(backend.end_of_audio_count == 0);
  TEST_CHECK(observer.eof_epochs.empty());
  return true;
}

bool InvalidSubmissionAppliesSourcePolicyExactlyOnce() {
  TestObserver observer;
  RawTcpPcmSource source(TcpOptions(0, 4, 8, false), MonoDescriptor(),
                         &observer);
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());

  FakeBackend backend;
  PcmIngress ingress(MonoDescriptor(), 8, base::Seconds(5),
                     Capabilities(8, 8, 8), &backend, &observer);
  TestPcmSourceSession source_session(
      &ingress, false, SourceErrorPolicy::kDrainThenAwaitReconnect);
  source_session.reject_next_submission_as_invalid = true;
  TEST_CHECK(source.Start(&source_session, 1).status ==
             BackendCommandStatus::kAccepted);

  base::ScopedFD rejected = ConnectTo(source.bound_port());
  TEST_CHECK(rejected.is_valid());
  TEST_CHECK(SendAll(rejected.get(), std::vector<uint8_t>{7, 0}));
  TEST_CHECK(RunUntil([&observer]() { return observer.source_errors.size() == 1; }));
  TEST_CHECK(RunUntil([&source]() {
    return source.state() == RawTcpPcmSourceState::kAccepting;
  }));
  CloseProducer(&rejected);

  TEST_CHECK(source_session.source_errors.size() == 1);
  TEST_CHECK(observer.source_errors.size() == 1);
  TEST_CHECK(observer.source_errors[0].code == ErrorCode::kMalformedPcm);
  TEST_CHECK(backend.submitted.empty());
  TEST_CHECK(backend.boundaries.size() == 1);
  TEST_CHECK(backend.boundaries[0].reason == SourceBoundaryReason::kSourceError);

  base::ScopedFD replacement = ConnectTo(source.bound_port());
  TEST_CHECK(replacement.is_valid());
  TEST_CHECK(SendAll(replacement.get(), std::vector<uint8_t>{8, 0}));
  CloseProducer(&replacement);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_epochs.size() == 1; }));
  TEST_CHECK(RunUntil([&source]() {
    return source.state() == RawTcpPcmSourceState::kAccepting;
  }));
  TEST_CHECK(backend.submitted.size() == 1);
  TEST_CHECK(backend.submitted[0].source_epoch == 2);
  TEST_CHECK(backend.submitted[0].samples == (std::vector<int16_t>{8}));
  source.Cancel();
  return true;
}

bool MalformedPartialFrameCanReconnectUnderSourceErrorPolicy() {
  TestObserver observer;
  RawTcpPcmSource source(TcpOptions(0, 4, 8, false), MonoDescriptor(),
                         &observer);
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());

  FakeBackend backend;
  PcmIngress ingress(MonoDescriptor(), 8, base::Seconds(5),
                     Capabilities(8, 8, 8), &backend, &observer);
  TestPcmSourceSession source_session(
      &ingress, false, SourceErrorPolicy::kDrainThenAwaitReconnect);
  TEST_CHECK(source.Start(&source_session, 1).status ==
             BackendCommandStatus::kAccepted);

  base::ScopedFD malformed = ConnectTo(source.bound_port());
  TEST_CHECK(malformed.is_valid());
  TEST_CHECK(SendAll(malformed.get(), std::vector<uint8_t>{0x7f}));
  CloseProducer(&malformed);
  TEST_CHECK(RunUntil([&observer]() { return observer.source_errors.size() == 1; }));
  TEST_CHECK(RunUntil([&source]() {
    return source.state() == RawTcpPcmSourceState::kAccepting;
  }));

  TEST_CHECK(observer.source_errors[0].code == ErrorCode::kMalformedPcm);
  TEST_CHECK(observer.source_errors[0].source_epoch == 1);
  TEST_CHECK(source_session.source_errors.size() == 1);
  TEST_CHECK(source_session.source_errors[0].code == ErrorCode::kMalformedPcm);
  TEST_CHECK(backend.boundaries.size() == 1);
  TEST_CHECK(backend.boundaries[0].reason == SourceBoundaryReason::kSourceError);

  base::ScopedFD valid = ConnectTo(source.bound_port());
  TEST_CHECK(valid.is_valid());
  TEST_CHECK(SendAll(valid.get(), std::vector<uint8_t>{42, 0}));
  CloseProducer(&valid);
  TEST_CHECK(RunUntil([&observer]() { return observer.eof_epochs.size() == 1; }));
  TEST_CHECK(RunUntil([&source]() {
    return source.state() == RawTcpPcmSourceState::kAccepting;
  }));

  TEST_CHECK(observer.connected_epochs ==
             (std::vector<SourceEpochId>{1, 2}));
  TEST_CHECK(observer.eof_epochs == (std::vector<SourceEpochId>{2}));
  TEST_CHECK(backend.submitted.size() == 1);
  TEST_CHECK(backend.submitted[0].source_epoch == 2);
  TEST_CHECK(backend.submitted[0].samples == (std::vector<int16_t>{42}));
  TEST_CHECK(backend.boundaries.size() == 2);
  TEST_CHECK(backend.boundaries[1].reason == SourceBoundaryReason::kReconnect);
  source.Cancel();
  return true;
}

bool CancelledPrepareCannotReportUsableListener() {
  TestObserver observer;
  RawTcpPcmSource source(TcpOptions(0, 4, 8, true), MonoDescriptor(),
                         &observer);
  observer.source = &source;

  std::optional<RawTcpPcmPrepareResult> result;
  base::RunLoop run_loop;
  source.Prepare(base::BindOnce(
      [](std::optional<RawTcpPcmPrepareResult>* output,
         base::OnceClosure quit, RawTcpPcmPrepareResult prepared) {
        *output = std::move(prepared);
        std::move(quit).Run();
      },
      &result, run_loop.QuitClosure()));
  const uint16_t prepared_port = source.bound_port();
  TEST_CHECK(prepared_port != 0);
  TEST_CHECK(source.state() == RawTcpPcmSourceState::kPrepared);
  source.Cancel();
  run_loop.Run();

  TEST_CHECK(result.has_value());
  TEST_CHECK(result->status == RawTcpPcmPrepareStatus::kCancelled);
  TEST_CHECK(result->error_code == ErrorCode::kAborted);
  TEST_CHECK(result->bound_address.empty());
  TEST_CHECK(result->bound_port == 0);
  TEST_CHECK(source.state() == RawTcpPcmSourceState::kCancelled);
  TEST_CHECK(!ConnectTo(prepared_port).is_valid());
  return true;
}

bool StartRejectsMismatchedEofPolicy() {
  TestObserver observer;
  RawTcpPcmSource source(TcpOptions(0, 4, 8, false), MonoDescriptor(),
                         &observer);
  observer.source = &source;
  TEST_CHECK(PrepareAndWait(&source).ok());
  const uint16_t prepared_port = source.bound_port();

  FakeBackend backend;
  PcmIngress ingress(MonoDescriptor(), 8, base::Seconds(5),
                     Capabilities(8, 8, 8), &backend, &observer);
  TestPcmSourceSession source_session(&ingress, true);
  const BackendCommandResult started = source.Start(&source_session, 1);
  TEST_CHECK(started.status == BackendCommandStatus::kProtocolError);
  TEST_CHECK(!started.diagnostic.empty());
  TEST_CHECK(source.state() == RawTcpPcmSourceState::kFailed);
  TEST_CHECK(!ConnectTo(prepared_port).is_valid());
  TEST_CHECK(observer.connected_epochs.empty());
  TEST_CHECK(observer.source_errors.empty());
  return true;
}

bool ListenerBindFailureIsReportedBeforeStart() {
  base::ScopedFD occupied(HANDLE_EINTR(
      socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, IPPROTO_TCP)));
  TEST_CHECK(occupied.is_valid());
  sockaddr_in address = {};
  address.sin_family = AF_INET;
  address.sin_port = 0;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  TEST_CHECK(HANDLE_EINTR(bind(occupied.get(),
                               reinterpret_cast<const sockaddr*>(&address),
                               sizeof(address))) == 0);
  TEST_CHECK(HANDLE_EINTR(listen(occupied.get(), 1)) == 0);
  socklen_t address_size = sizeof(address);
  TEST_CHECK(getsockname(occupied.get(), reinterpret_cast<sockaddr*>(&address),
                         &address_size) == 0);

  TestObserver observer;
  RawTcpPcmSource source(
      TcpOptions(ntohs(address.sin_port), 4, 8, true), MonoDescriptor(),
      &observer);
  observer.source = &source;
  const RawTcpPcmPrepareResult result = PrepareAndWait(&source);
  TEST_CHECK(!result.ok());
  TEST_CHECK(result.status == RawTcpPcmPrepareStatus::kBindFailed);
  TEST_CHECK(result.error_code == ErrorCode::kSourceAdapterStartupFailed);
  TEST_CHECK(!result.diagnostic.empty());
  TEST_CHECK(source.state() == RawTcpPcmSourceState::kFailed);
  TEST_CHECK(source.connection_count() == 0);
  TEST_CHECK(source.read_count() == 0);
  return true;
}

int RunTests() {
  struct TestCase {
    const char* name;
    bool (*function)();
  };
  const TestCase tests[] = {
      {"ListenerWaitsForReadinessAndDecodesOneByteReads",
       &ListenerWaitsForReadinessAndDecodesOneByteReads},
      {"PersistentListenerSeparatesRecognitionSessions",
       &PersistentListenerSeparatesRecognitionSessions},
      {"PersistentListenerDetachesAnActiveSession",
       &PersistentListenerDetachesAnActiveSession},
      {"PersistentListenerBoundsPendingProducers",
       &PersistentListenerBoundsPendingProducers},
      {"PersistentListenerRecoversAfterMalformedSession",
       &PersistentListenerRecoversAfterMalformedSession},
      {"BackpressureStopsSocketReadAheadAndResumesExactly",
       &BackpressureStopsSocketReadAheadAndResumesExactly},
      {"CleanEofReconnectsWithIncreasingEpochs",
       &CleanEofReconnectsWithIncreasingEpochs},
      {"PartialSampleAtEofFailsAsMalformedPcm",
       &PartialSampleAtEofFailsAsMalformedPcm},
      {"InvalidSubmissionAppliesSourcePolicyExactlyOnce",
       &InvalidSubmissionAppliesSourcePolicyExactlyOnce},
      {"MalformedPartialFrameCanReconnectUnderSourceErrorPolicy",
       &MalformedPartialFrameCanReconnectUnderSourceErrorPolicy},
      {"CancelledPrepareCannotReportUsableListener",
       &CancelledPrepareCannotReportUsableListener},
      {"StartRejectsMismatchedEofPolicy",
       &StartRejectsMismatchedEofPolicy},
      {"ListenerBindFailureIsReportedBeforeStart",
       &ListenerBindFailureIsReportedBeforeStart},
  };

  int failures = 0;
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      ++failures;
    }
    base::RunLoop().RunUntilIdle();
  }
  if (failures == 0) {
    std::cout << "Passed " << std::size(tests)
              << " raw TCP PCM source tests." << std::endl;
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace
}  // namespace speech_harness

int main() {
  base::SingleThreadTaskExecutor task_executor(base::MessagePumpType::IO);
  base::FileDescriptorWatcher file_descriptor_watcher(
      task_executor.task_runner());
  return speech_harness::RunTests();
}
