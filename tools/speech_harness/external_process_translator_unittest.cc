#include "tools/speech_harness/external_process_translator.h"

#include <cerrno>
#include <csignal>
#include <cstddef>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <unistd.h>

#include "base/at_exit.h"
#include "base/command_line.h"
#include "base/files/file_util.h"
#include "base/files/scoped_temp_dir.h"
#include "base/functional/bind.h"
#include "base/functional/callback_helpers.h"
#include "base/location.h"
#include "base/no_destructor.h"
#include "base/posix/eintr_wrapper.h"
#include "base/run_loop.h"
#include "base/task/bind_post_task.h"
#include "base/task/sequenced_task_runner.h"
#include "base/task/single_thread_task_executor.h"
#include "base/strings/string_number_conversions.h"
#include "base/threading/thread.h"
#include "base/time/time.h"
#include "tools/speech_harness/external_process_translator_protocol.h"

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

base::FilePath& FakeProviderPath() {
  static base::NoDestructor<base::FilePath> path;
  return *path;
}

TranslationRequest Request(TranslationRequestId request_id,
                           uint64_t source_revision,
                           std::string text,
                           base::TimeDelta timeout = base::Seconds(2)) {
  TranslationRequest request;
  request.token = {request_id, 0};
  request.key.surface_id = 7;
  request.key.translated_segment_id = 11;
  request.key.translation_generation = 1;
  request.key.source_language_generation = 1;
  request.key.target_language_generation = 1;
  request.key.source_caption_event_id = 20 + source_revision;
  request.key.source_caption_segment_id = 5;
  request.key.source_caption_revision = source_revision;
  request.key.source_language = "en-US";
  request.key.target_language = "es";
  request.source_text = std::move(text);
  request.key.source_text_sha256 =
      ComputeTranslationSourceDigest(request.source_text);
  request.absolute_deadline = base::TimeTicks::Now() + timeout;
  request.max_output_utf8_bytes = 4096;
  return request;
}

struct CallbackRecord {
  TranslationRequestToken token;
  TranslationResult result;
};

TranslationCallback RecordInto(
    std::vector<CallbackRecord>* records,
    size_t expected_count,
    base::RepeatingClosure quit_closure) {
  return base::BindPostTask(
      base::SequencedTaskRunner::GetCurrentDefault(),
      base::BindOnce(
          [](std::vector<CallbackRecord>* records, size_t expected_count,
             base::RepeatingClosure quit_closure,
             TranslationRequestToken token, TranslationResult result) {
            records->push_back({token, std::move(result)});
            if (records->size() >= expected_count) {
              quit_closure.Run();
            }
          },
          records, expected_count, std::move(quit_closure)));
}

class TranslatorFixture {
 public:
  TranslatorFixture() : io_thread_("external-translator-test-io") {}
  TranslatorFixture(const TranslatorFixture&) = delete;
  TranslatorFixture& operator=(const TranslatorFixture&) = delete;

  ~TranslatorFixture() {
    translator_.reset();
    base::RunLoop().RunUntilIdle();
    io_thread_.Stop();
  }

  ExternalProcessTranslatorPrepareResult Start(
      std::string_view mode,
      base::OnceCallback<void(ExternalProcessTranslatorOptions*)>
          customize = {}) {
    if (!temp_dir_.CreateUniqueTempDir()) {
      return {ExternalProcessTranslatorPrepareStatus::kInvalidOptions,
              "Unable to create test config directory."};
    }
    config_path_ = temp_dir_.GetPath().Append("provider-mode");
    if (!base::WriteFile(config_path_, mode)) {
      return {ExternalProcessTranslatorPrepareStatus::kInvalidOptions,
              "Unable to write test provider config."};
    }
    base::Thread::Options thread_options(base::MessagePumpType::IO, 0);
    if (!io_thread_.StartWithOptions(std::move(thread_options))) {
      return {ExternalProcessTranslatorPrepareStatus::kInvalidOptions,
              "Unable to start test provider I/O thread."};
    }

    ExternalProcessTranslatorOptions options;
    options.program = FakeProviderPath();
    options.config_path = config_path_;
    options.max_pending_requests = 8;
    options.max_pending_bytes = 4 * 1024 * 1024;
    options.max_wire_message_bytes = 2 * 1024 * 1024;
    options.max_stderr_bytes = 4096;
    options.startup_timeout = base::Milliseconds(250);
    options.shutdown_timeout = base::Milliseconds(100);
    if (customize) {
      std::move(customize).Run(&options);
    }
    translator_ = std::make_unique<ExternalProcessTranslator>(
        std::move(options), io_thread_.task_runner());
    if (!translator_->configuration_validation().ok()) {
      return {ExternalProcessTranslatorPrepareStatus::kInvalidOptions,
              translator_->configuration_validation().diagnostic};
    }

    std::optional<ExternalProcessTranslatorPrepareResult> result;
    base::RunLoop run_loop;
    translator_->Prepare(base::BindOnce(
        [](std::optional<ExternalProcessTranslatorPrepareResult>* result,
           base::OnceClosure quit,
           ExternalProcessTranslatorPrepareResult prepared) {
          *result = std::move(prepared);
          std::move(quit).Run();
        },
        &result, run_loop.QuitClosure()));
    run_loop.Run();
    return result.value_or(ExternalProcessTranslatorPrepareResult{
        ExternalProcessTranslatorPrepareStatus::kCancelled,
        "External translator prepare callback was lost."});
  }

  ExternalProcessTranslator* translator() { return translator_.get(); }

  base::FilePath ProviderSidePath(std::string_view suffix) const {
    return base::FilePath(config_path_.value() + std::string(suffix));
  }

 private:
  base::Thread io_thread_;
  base::ScopedTempDir temp_dir_;
  base::FilePath config_path_;
  std::unique_ptr<ExternalProcessTranslator> translator_;
};

bool ProtocolRoundTripsBinaryTextAndRejectsMalformedFrames() {
  base::SingleThreadTaskExecutor executor;
  ExternalTranslatorTranslate request;
  request.wire_request_id = 7;
  request.token = {9, 2};
  request.is_final = true;
  request.deadline_budget_ns = 1234;
  request.max_output_utf8_bytes = 4096;
  request.source_language = "en-US";
  request.target_language = "es";
  request.source_text = std::string("a\0b\tc\n", 6);
  std::optional<std::vector<uint8_t>> encoded =
      EncodeExternalTranslatorMessage(request, 4096);
  TEST_CHECK(encoded.has_value());
  std::vector<uint8_t> buffer = *encoded;
  ExternalTranslatorDecodeResult decoded =
      DecodeExternalTranslatorMessage(&buffer, 4096);
  TEST_CHECK(decoded.status == ExternalTranslatorDecodeStatus::kDecoded);
  TEST_CHECK(buffer.empty());
  const auto* round_trip =
      std::get_if<ExternalTranslatorTranslate>(&*decoded.message);
  TEST_CHECK(round_trip != nullptr);
  TEST_CHECK(round_trip->wire_request_id == request.wire_request_id);
  TEST_CHECK(round_trip->token == request.token);
  TEST_CHECK(round_trip->source_text == request.source_text);

  buffer = {0, 0, 0, 2, 99, 99};
  decoded = DecodeExternalTranslatorMessage(&buffer, 4096);
  TEST_CHECK(decoded.status == ExternalTranslatorDecodeStatus::kMalformed);
  TEST_CHECK(!decoded.diagnostic.empty());
  return true;
}

bool OptionsAndHandshakeFailClosed() {
  base::SingleThreadTaskExecutor executor;
  ExternalProcessTranslatorOptions invalid;
  invalid.program = base::FilePath("relative-provider");
  TEST_CHECK(!ValidateExternalProcessTranslatorOptions(invalid).ok());
  ExternalProcessTranslator invalid_translator(invalid, {});
  TEST_CHECK(invalid_translator
                 .Translate(
                     Request(90, 1, "invalid"),
                     base::BindOnce([](TranslationRequestToken,
                                       TranslationResult) {}))
                 .status == TranslationSubmitStatus::kClosed);
  invalid_translator.Cancel({90, 0});

  TranslatorFixture missing;
  ExternalProcessTranslatorPrepareResult result = missing.Start(
      "success", base::BindOnce([](ExternalProcessTranslatorOptions* options) {
        options->program = base::FilePath("/definitely/missing/translator");
      }));
  TEST_CHECK(result.status ==
             ExternalProcessTranslatorPrepareStatus::kLaunchFailed);

  TranslatorFixture bad_handshake;
  result = bad_handshake.Start("bad_handshake");
  TEST_CHECK(result.status ==
             ExternalProcessTranslatorPrepareStatus::kHandshakeFailed);

  TranslatorFixture timeout;
  result = timeout.Start(
      "no_handshake",
      base::BindOnce([](ExternalProcessTranslatorOptions* options) {
        options->startup_timeout = base::Milliseconds(30);
      }));
  TEST_CHECK(result.status ==
             ExternalProcessTranslatorPrepareStatus::kHandshakeFailed);

  TranslatorFixture tiny_handshake;
  result = tiny_handshake.Start("tiny_handshake");
  TEST_CHECK(result.status ==
             ExternalProcessTranslatorPrepareStatus::kHandshakeFailed);

  TranslatorFixture unsolicited_handshake;
  result = unsolicited_handshake.Start("unsolicited_handshake");
  TEST_CHECK(result.status ==
             ExternalProcessTranslatorPrepareStatus::kHandshakeFailed);

  TranslatorFixture stderr_flood;
  result = stderr_flood.Start(
      "stderr_flood",
      base::BindOnce([](ExternalProcessTranslatorOptions* options) {
        options->startup_timeout = base::Milliseconds(30);
      }));
  TEST_CHECK(result.status ==
             ExternalProcessTranslatorPrepareStatus::kHandshakeFailed);
  return true;
}

bool PreparationDestructionCompletesCancellationPromptly() {
  base::SingleThreadTaskExecutor executor;
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  const base::FilePath config = temp_dir.GetPath().Append("provider-mode");
  TEST_CHECK(base::WriteFile(config, "no_handshake"));
  base::Thread io_thread("external-translator-cancel-io");
  base::Thread::Options thread_options(base::MessagePumpType::IO, 0);
  TEST_CHECK(io_thread.StartWithOptions(std::move(thread_options)));

  ExternalProcessTranslatorOptions options;
  options.program = FakeProviderPath();
  options.config_path = config;
  options.startup_timeout = base::Seconds(5);
  options.shutdown_timeout = base::Milliseconds(50);
  auto translator = std::make_unique<ExternalProcessTranslator>(
      std::move(options), io_thread.task_runner());
  std::optional<ExternalProcessTranslatorPrepareResult> result;
  base::RunLoop run_loop;
  translator->Prepare(base::BindOnce(
      [](std::optional<ExternalProcessTranslatorPrepareResult>* result,
         base::OnceClosure quit,
         ExternalProcessTranslatorPrepareResult prepared) {
        *result = std::move(prepared);
        std::move(quit).Run();
      },
      &result, run_loop.QuitClosure()));
  translator.reset();
  run_loop.Run();
  TEST_CHECK(result.has_value());
  TEST_CHECK(result->status ==
             ExternalProcessTranslatorPrepareStatus::kCancelled);
  io_thread.Stop();
  return true;
}

bool SuccessfulAndTypedFailureResponsesAreAsynchronous() {
  base::SingleThreadTaskExecutor executor;
  TranslatorFixture success;
  TEST_CHECK(success.Start("success").ok());
  std::vector<CallbackRecord> success_callbacks;
  base::RunLoop success_loop;
  TranslationRequest success_request = Request(1, 1, "hello");
  TEST_CHECK(success.translator()
                 ->Translate(success_request,
                             RecordInto(&success_callbacks, 1,
                                        success_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  TEST_CHECK(success_callbacks.empty());
  success_loop.Run();
  TEST_CHECK(success_callbacks.size() == 1);
  TEST_CHECK(success_callbacks[0].token == success_request.token);
  TEST_CHECK(std::get<TranslationSuccess>(success_callbacks[0].result).text ==
             "es:hello");
  TEST_CHECK(success.translator()->pending_request_count_for_testing() == 0);
  TEST_CHECK(success.translator()->retained_bytes_for_testing() == 0);

  TranslatorFixture failure;
  TEST_CHECK(failure.Start("failure").ok());
  std::vector<CallbackRecord> failure_callbacks;
  base::RunLoop failure_loop;
  TranslationRequest failure_request = Request(2, 1, "network");
  TEST_CHECK(failure.translator()
                 ->Translate(failure_request,
                             RecordInto(&failure_callbacks, 1,
                                        failure_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  failure_loop.Run();
  TEST_CHECK(failure_callbacks.size() == 1);
  const auto* typed_failure =
      std::get_if<TranslatorFailure>(&failure_callbacks[0].result);
  TEST_CHECK(typed_failure != nullptr);
  TEST_CHECK(typed_failure->code == TranslatorFailureCode::kNetwork);
  TEST_CHECK(typed_failure->retryable);
  return true;
}

bool ResponsesMayArriveOutOfOrderWithoutMisattribution() {
  base::SingleThreadTaskExecutor executor;
  TranslatorFixture fixture;
  TEST_CHECK(fixture.Start("out_of_order").ok());
  TranslationRequest first = Request(10, 1, "first");
  TranslationRequest second = Request(11, 2, "second");
  std::vector<CallbackRecord> callbacks;
  base::RunLoop run_loop;
  TEST_CHECK(fixture.translator()
                 ->Translate(first,
                             RecordInto(&callbacks, 2, run_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  TEST_CHECK(fixture.translator()
                 ->Translate(second,
                             RecordInto(&callbacks, 2, run_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  run_loop.Run();
  TEST_CHECK(callbacks.size() == 2);
  TEST_CHECK(callbacks[0].token == second.token);
  TEST_CHECK(callbacks[1].token == first.token);
  TEST_CHECK(std::get<TranslationSuccess>(callbacks[0].result).text ==
             "es:second");
  TEST_CHECK(std::get<TranslationSuccess>(callbacks[1].result).text ==
             "es:first");
  return true;
}

bool CancellationSuppressesLateProviderResponse() {
  base::SingleThreadTaskExecutor executor;
  TranslatorFixture fixture;
  TEST_CHECK(fixture.Start("late_after_cancel").ok());
  TranslationRequest request = Request(20, 1, "replaceable");
  std::vector<CallbackRecord> callbacks;
  TEST_CHECK(fixture.translator()
                 ->Translate(request,
                             RecordInto(&callbacks, 1, base::DoNothing()))
                 .status == TranslationSubmitStatus::kAccepted);

  base::RunLoop sent_wait;
  base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
      FROM_HERE, sent_wait.QuitClosure(), base::Milliseconds(20));
  sent_wait.Run();
  fixture.translator()->Cancel(request.token);
  base::RunLoop response_wait;
  base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
      FROM_HERE, response_wait.QuitClosure(), base::Milliseconds(30));
  response_wait.Run();
  TEST_CHECK(callbacks.empty());
  TEST_CHECK(fixture.translator()->pending_request_count_for_testing() == 0);
  TEST_CHECK(fixture.translator()->retained_bytes_for_testing() == 0);
  return true;
}

bool CancellationReleasesActiveAdmissionBeforeLateResponse() {
  base::SingleThreadTaskExecutor executor;
  TranslatorFixture fixture;
  TEST_CHECK(fixture
                 .Start("late_after_cancel",
                        base::BindOnce(
                            [](ExternalProcessTranslatorOptions* options) {
                              options->max_pending_requests = 1;
                            }))
                 .ok());
  std::vector<CallbackRecord> callbacks;
  TranslationRequest first = Request(21, 1, "replaceable-first");
  TEST_CHECK(fixture.translator()
                 ->Translate(first,
                             RecordInto(&callbacks, 1, base::DoNothing()))
                 .status == TranslationSubmitStatus::kAccepted);
  base::RunLoop sent_wait;
  base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
      FROM_HERE, sent_wait.QuitClosure(), base::Milliseconds(20));
  sent_wait.Run();
  fixture.translator()->Cancel(first.token);
  TEST_CHECK(fixture.translator()->pending_request_count_for_testing() == 0);

  TranslationRequest second = Request(22, 2, "replacement");
  TEST_CHECK(fixture.translator()
                 ->Translate(second,
                             RecordInto(&callbacks, 1, base::DoNothing()))
                 .status == TranslationSubmitStatus::kAccepted);
  TEST_CHECK(fixture.translator()->pending_request_count_for_testing() == 1);
  fixture.translator()->Cancel(second.token);
  base::RunLoop settle;
  base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
      FROM_HERE, settle.QuitClosure(), base::Milliseconds(30));
  settle.Run();
  TEST_CHECK(callbacks.empty());
  TEST_CHECK(fixture.translator()->pending_request_count_for_testing() == 0);
  TEST_CHECK(fixture.translator()->retained_bytes_for_testing() == 0);
  return true;
}

bool ArbitrarilyLateCancelledResponseCannotFailNewerWork() {
  base::SingleThreadTaskExecutor executor;
  TranslatorFixture fixture;
  TEST_CHECK(fixture
                 .Start("delayed_after_cancel",
                        base::BindOnce(
                            [](ExternalProcessTranslatorOptions* options) {
                              options->stale_response_timeout =
                                  base::Milliseconds(10);
                            }))
                 .ok());
  std::vector<CallbackRecord> callbacks;
  TranslationRequest first = Request(23, 1, "stale-first");
  TEST_CHECK(fixture.translator()
                 ->Translate(first,
                             RecordInto(&callbacks, 1, base::DoNothing()))
                 .status == TranslationSubmitStatus::kAccepted);
  base::RunLoop sent_wait;
  base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
      FROM_HERE, sent_wait.QuitClosure(), base::Milliseconds(20));
  sent_wait.Run();
  fixture.translator()->Cancel(first.token);

  TranslationRequest second = Request(24, 2, "newer");
  base::RunLoop response_loop;
  TEST_CHECK(fixture.translator()
                 ->Translate(second,
                             RecordInto(&callbacks, 1,
                                        response_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  response_loop.Run();
  TEST_CHECK(callbacks.size() == 1);
  TEST_CHECK(callbacks[0].token == second.token);
  TEST_CHECK(std::get<TranslationSuccess>(callbacks[0].result).text ==
             "es:newer");
  TEST_CHECK(fixture.translator()
                 ->Translate(Request(25, 3, "still open"),
                             RecordInto(&callbacks, 2, base::DoNothing()))
                 .status == TranslationSubmitStatus::kAccepted);
  return true;
}

bool CountAndByteAdmissionRemainBounded() {
  base::SingleThreadTaskExecutor executor;
  TranslatorFixture fixture;
  TEST_CHECK(fixture
                 .Start("hold", base::BindOnce(
                                    [](ExternalProcessTranslatorOptions* options) {
                                      options->max_pending_requests = 1;
                                    }))
                 .ok());
  std::vector<CallbackRecord> callbacks;
  TranslationRequest first = Request(30, 1, "first");
  TranslationRequest second = Request(31, 2, "second");
  TEST_CHECK(fixture.translator()
                 ->Translate(first,
                             RecordInto(&callbacks, 1, base::DoNothing()))
                 .status == TranslationSubmitStatus::kAccepted);
  TranslationSubmitResult rejected = fixture.translator()->Translate(
      second, RecordInto(&callbacks, 1, base::DoNothing()));
  TEST_CHECK(rejected.status == TranslationSubmitStatus::kRejected);
  TEST_CHECK(rejected.failure.has_value());
  TEST_CHECK(rejected.failure->code == TranslatorFailureCode::kRateLimited);
  TEST_CHECK(fixture.translator()->pending_request_count_for_testing() == 1);
  TEST_CHECK(fixture.translator()->retained_bytes_for_testing() <=
             4 * 1024 * 1024);
  fixture.translator()->Cancel(first.token);
  return true;
}

bool DeadlineAndProviderDeathCompleteAcceptedRequests() {
  base::SingleThreadTaskExecutor executor;
  TranslatorFixture deadline;
  TEST_CHECK(deadline.Start("hold").ok());
  std::vector<CallbackRecord> timeout_callbacks;
  base::RunLoop timeout_loop;
  TranslationRequest expiring =
      Request(40, 1, "timeout", base::Milliseconds(30));
  TEST_CHECK(deadline.translator()
                 ->Translate(expiring,
                             RecordInto(&timeout_callbacks, 1,
                                        timeout_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  timeout_loop.Run();
  TEST_CHECK(timeout_callbacks.size() == 1);
  const auto* timeout =
      std::get_if<TranslatorFailure>(&timeout_callbacks[0].result);
  TEST_CHECK(timeout != nullptr);
  TEST_CHECK(timeout->code == TranslatorFailureCode::kTimeout);

  TranslatorFixture crash;
  TEST_CHECK(crash.Start("crash").ok());
  std::vector<CallbackRecord> crash_callbacks;
  base::RunLoop crash_loop;
  TranslationRequest crashing = Request(41, 1, "crash");
  TEST_CHECK(crash.translator()
                 ->Translate(crashing,
                             RecordInto(&crash_callbacks, 1,
                                        crash_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  crash_loop.Run();
  TEST_CHECK(crash_callbacks.size() == 1);
  const auto* unavailable =
      std::get_if<TranslatorFailure>(&crash_callbacks[0].result);
  TEST_CHECK(unavailable != nullptr);
  TEST_CHECK(unavailable->code == TranslatorFailureCode::kUnavailable);
  TEST_CHECK(crash.translator()
                 ->Translate(Request(42, 2, "closed"),
                             RecordInto(&crash_callbacks, 2,
                                        base::DoNothing()))
                 .status == TranslationSubmitStatus::kClosed);

  TranslatorFixture late_response;
  TEST_CHECK(late_response.Start("late_success").ok());
  std::vector<CallbackRecord> late_callbacks;
  base::RunLoop late_loop;
  TranslationRequest late =
      Request(43, 1, "late", base::Milliseconds(30));
  TEST_CHECK(late_response.translator()
                 ->Translate(late,
                             RecordInto(&late_callbacks, 1,
                                        late_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  late_loop.Run();
  TEST_CHECK(late_callbacks.size() == 1);
  const auto* late_timeout =
      std::get_if<TranslatorFailure>(&late_callbacks[0].result);
  TEST_CHECK(late_timeout != nullptr);
  TEST_CHECK(late_timeout->code == TranslatorFailureCode::kTimeout);

  TranslatorFixture closed_input;
  TEST_CHECK(closed_input.Start("close_input_keep_output").ok());
  base::RunLoop close_wait;
  base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
      FROM_HERE, close_wait.QuitClosure(), base::Milliseconds(20));
  close_wait.Run();
  std::vector<CallbackRecord> closed_callbacks;
  base::RunLoop closed_loop;
  TEST_CHECK(closed_input.translator()
                 ->Translate(Request(44, 1, "closed input"),
                             RecordInto(&closed_callbacks, 1,
                                        closed_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  closed_loop.Run();
  TEST_CHECK(closed_callbacks.size() == 1);
  const auto* closed_failure =
      std::get_if<TranslatorFailure>(&closed_callbacks[0].result);
  TEST_CHECK(closed_failure != nullptr);
  TEST_CHECK(closed_failure->code == TranslatorFailureCode::kUnavailable);
  return true;
}

bool ProcessGroupShutdownTerminatesProviderDescendants() {
  base::SingleThreadTaskExecutor executor;
  pid_t descendant_pid = -1;
  {
    auto fixture = std::make_unique<TranslatorFixture>();
    TEST_CHECK(fixture->Start("fork_descendant").ok());
    const base::FilePath child_pid_path =
        fixture->ProviderSidePath(".child-pid");
    std::string child_pid_text;
    int parsed_pid = -1;
    const base::TimeTicks deadline =
        base::TimeTicks::Now() + base::Seconds(1);
    while (base::TimeTicks::Now() < deadline) {
      child_pid_text.clear();
      if (base::ReadFileToString(child_pid_path, &child_pid_text) &&
          base::StringToInt(child_pid_text, &parsed_pid)) {
        break;
      }
      base::RunLoop wait;
      base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
          FROM_HERE, wait.QuitClosure(), base::Milliseconds(10));
      wait.Run();
    }
    TEST_CHECK(parsed_pid > 0);
    TEST_CHECK(parsed_pid > 0);
    descendant_pid = static_cast<pid_t>(parsed_pid);
    fixture.reset();
  }

  const base::TimeTicks deadline =
      base::TimeTicks::Now() + base::Seconds(1);
  while (base::TimeTicks::Now() < deadline &&
         HANDLE_EINTR(kill(descendant_pid, 0)) == 0) {
    base::RunLoop wait;
    base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
        FROM_HERE, wait.QuitClosure(), base::Milliseconds(10));
    wait.Run();
  }
  TEST_CHECK(HANDLE_EINTR(kill(descendant_pid, 0)) != 0);
  TEST_CHECK(errno == ESRCH);
  return true;
}

bool MalformedAndOversizedResponsesFailClosed() {
  base::SingleThreadTaskExecutor executor;
  for (std::string_view mode : {"malformed", "oversize"}) {
    TranslatorFixture fixture;
    TEST_CHECK(fixture.Start(mode).ok());
    std::vector<CallbackRecord> callbacks;
    base::RunLoop run_loop;
    TranslationRequest request = Request(50, 1, std::string(mode));
    request.max_output_utf8_bytes = 32;
    TEST_CHECK(fixture.translator()
                   ->Translate(request,
                               RecordInto(&callbacks, 1,
                                          run_loop.QuitClosure()))
                   .status == TranslationSubmitStatus::kAccepted);
    run_loop.Run();
    TEST_CHECK(callbacks.size() == 1);
    const auto* failure =
        std::get_if<TranslatorFailure>(&callbacks[0].result);
    TEST_CHECK(failure != nullptr);
    TEST_CHECK(failure->code == TranslatorFailureCode::kInternal);
    TEST_CHECK(fixture.translator()
                   ->Translate(Request(51, 2, "after failure"),
                               RecordInto(&callbacks, 2, base::DoNothing()))
                   .status == TranslationSubmitStatus::kClosed);
  }

  TranslatorFixture duplicate;
  TEST_CHECK(duplicate.Start("duplicate").ok());
  std::vector<CallbackRecord> duplicate_callbacks;
  base::RunLoop first_loop;
  TEST_CHECK(duplicate.translator()
                 ->Translate(Request(52, 1, "first"),
                             RecordInto(&duplicate_callbacks, 1,
                                        first_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  first_loop.Run();
  TEST_CHECK(duplicate_callbacks.size() == 1);
  base::RunLoop settle;
  base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
      FROM_HERE, settle.QuitClosure(), base::Milliseconds(20));
  settle.Run();
  base::RunLoop second_loop;
  TEST_CHECK(duplicate.translator()
                 ->Translate(Request(53, 2, "second"),
                             RecordInto(&duplicate_callbacks, 2,
                                        second_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  second_loop.Run();
  TEST_CHECK(duplicate_callbacks.size() == 2);
  TEST_CHECK(duplicate_callbacks[1].token.request_id == 53);
  return true;
}

bool PartiallyWrittenCancellationRemainsCharged() {
  base::SingleThreadTaskExecutor executor;
  TranslatorFixture fixture;
  TEST_CHECK(fixture
                 .Start("no_runtime_read",
                        base::BindOnce(
                            [](ExternalProcessTranslatorOptions* options) {
                              options->max_pending_bytes = 2 * 1024 * 1024;
                            }))
                 .ok());

  std::vector<CallbackRecord> callbacks;
  TranslationRequest large = Request(58, 1, std::string(800 * 1024, 'x'));
  TEST_CHECK(fixture.translator()
                 ->Translate(large,
                             RecordInto(&callbacks, 1, base::DoNothing()))
                 .status == TranslationSubmitStatus::kAccepted);
  base::RunLoop write_wait;
  base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
      FROM_HERE, write_wait.QuitClosure(), base::Milliseconds(30));
  write_wait.Run();
  fixture.translator()->Cancel(large.token);
  TEST_CHECK(fixture.translator()->retained_bytes_for_testing() <=
             2 * 1024 * 1024);

  TranslationRequest replacement =
      Request(59, 2, std::string(800 * 1024, 'y'));
  TranslationSubmitResult replacement_result = fixture.translator()->Translate(
      replacement, RecordInto(&callbacks, 1, base::DoNothing()));
  TEST_CHECK(replacement_result.status == TranslationSubmitStatus::kRejected);
  TEST_CHECK(replacement_result.failure.has_value());
  TEST_CHECK(replacement_result.failure->code ==
             TranslatorFailureCode::kRateLimited);
  TEST_CHECK(fixture.translator()->retained_bytes_for_testing() <=
             2 * 1024 * 1024);
  return true;
}

bool RetiredResponseFloodCannotStarveRequestDeadline() {
  base::SingleThreadTaskExecutor executor;
  TranslatorFixture fixture;
  TEST_CHECK(fixture.Start("retired_flood").ok());

  std::vector<CallbackRecord> callbacks;
  base::RunLoop first_loop;
  TEST_CHECK(fixture.translator()
                 ->Translate(Request(60, 1, "retire"),
                             RecordInto(&callbacks, 1,
                                        first_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  first_loop.Run();
  TEST_CHECK(callbacks.size() == 1);

  base::RunLoop deadline_loop;
  TranslationRequest expiring =
      Request(61, 1, "must time out", base::Milliseconds(40));
  TEST_CHECK(fixture.translator()
                 ->Translate(expiring,
                             RecordInto(&callbacks, 2,
                                        deadline_loop.QuitClosure()))
                 .status == TranslationSubmitStatus::kAccepted);
  deadline_loop.Run();
  TEST_CHECK(callbacks.size() == 2);
  const auto* timeout = std::get_if<TranslatorFailure>(&callbacks[1].result);
  TEST_CHECK(timeout != nullptr);
  TEST_CHECK(timeout->code == TranslatorFailureCode::kTimeout);
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"ProtocolRoundTripsBinaryTextAndRejectsMalformedFrames",
       &ProtocolRoundTripsBinaryTextAndRejectsMalformedFrames},
      {"OptionsAndHandshakeFailClosed", &OptionsAndHandshakeFailClosed},
      {"PreparationDestructionCompletesCancellationPromptly",
       &PreparationDestructionCompletesCancellationPromptly},
      {"SuccessfulAndTypedFailureResponsesAreAsynchronous",
       &SuccessfulAndTypedFailureResponsesAreAsynchronous},
      {"ResponsesMayArriveOutOfOrderWithoutMisattribution",
       &ResponsesMayArriveOutOfOrderWithoutMisattribution},
      {"CancellationSuppressesLateProviderResponse",
       &CancellationSuppressesLateProviderResponse},
      {"CancellationReleasesActiveAdmissionBeforeLateResponse",
       &CancellationReleasesActiveAdmissionBeforeLateResponse},
      {"ArbitrarilyLateCancelledResponseCannotFailNewerWork",
       &ArbitrarilyLateCancelledResponseCannotFailNewerWork},
      {"CountAndByteAdmissionRemainBounded",
       &CountAndByteAdmissionRemainBounded},
      {"DeadlineAndProviderDeathCompleteAcceptedRequests",
       &DeadlineAndProviderDeathCompleteAcceptedRequests},
      {"ProcessGroupShutdownTerminatesProviderDescendants",
       &ProcessGroupShutdownTerminatesProviderDescendants},
      {"MalformedAndOversizedResponsesFailClosed",
       &MalformedAndOversizedResponsesFailClosed},
      {"PartiallyWrittenCancellationRemainsCharged",
       &PartiallyWrittenCancellationRemainsCharged},
      {"RetiredResponseFloodCannotStarveRequestDeadline",
       &RetiredResponseFloodCannotStarveRequestDeadline},
  };
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      return 1;
    }
  }
  std::cout << "Passed " << std::size(tests)
            << " external process translator tests." << std::endl;
  return 0;
}

}  // namespace
}  // namespace speech_harness

int main(int argc, char** argv) {
  base::AtExitManager at_exit;
  base::CommandLine::Init(argc, argv);
  speech_harness::FakeProviderPath() = base::MakeAbsoluteFilePath(
      base::CommandLine::ForCurrentProcess()->GetProgram().DirName().Append(
          "fake_external_translator"));
  return speech_harness::RunTests();
}
