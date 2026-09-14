#include "tools/speech_harness/scripted_translator.h"

#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "base/functional/bind.h"
#include "base/run_loop.h"
#include "base/task/sequenced_task_runner.h"
#include "base/task/single_thread_task_executor.h"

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

TranslationRequest Request(TranslationRequestId request_id,
                           uint64_t source_revision,
                           std::string text,
                           bool is_final = false) {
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
  request.is_final = is_final;
  request.absolute_deadline =
      base::TimeTicks::Now() + base::Seconds(30) + base::Nanoseconds(request_id);
  request.max_output_utf8_bytes = 4096;
  return request;
}

struct CallbackRecord {
  TranslationRequestToken token;
  TranslationResult result;
};

TranslationCallback RecordInto(std::vector<CallbackRecord>* records) {
  return base::BindOnce(
      [](std::vector<CallbackRecord>* records,
         TranslationRequestToken token, TranslationResult result) {
        records->push_back({token, std::move(result)});
      },
      records);
}

bool RequestAndFailureValidationIsClosedAndBounded() {
  TranslationRequest request = Request(1, 1, "hello");
  TEST_CHECK(ValidateTranslationRequest(request).ok());
  const Sha256Digest expected_abc = {
      0xbau, 0x78u, 0x16u, 0xbfu, 0x8fu, 0x01u, 0xcfu, 0xeau,
      0x41u, 0x41u, 0x40u, 0xdeu, 0x5du, 0xaeu, 0x22u, 0x23u,
      0xb0u, 0x03u, 0x61u, 0xa3u, 0x96u, 0x17u, 0x7au, 0x9cu,
      0xb4u, 0x10u, 0xffu, 0x61u, 0xf2u, 0x00u, 0x15u, 0xadu};
  TEST_CHECK(ComputeTranslationSourceDigest("abc") == expected_abc);

  request.token.request_id = 0;
  TEST_CHECK(!ValidateTranslationRequest(request).ok());
  request = Request(1, 1, "hello");
  request.source_text = std::string("\xC0\xAF", 2);
  TEST_CHECK(!ValidateTranslationRequest(request).ok());
  request = Request(1, 1, "hello");
  request.key.source_text_sha256.fill(0);
  TEST_CHECK(!ValidateTranslationRequest(request).ok());
  request = Request(1, 1, "hello");
  request.absolute_deadline = base::TimeTicks();
  TEST_CHECK(!ValidateTranslationRequest(request).ok());
  request = Request(1, 1, "hello");
  request.max_output_utf8_bytes = 0;
  TEST_CHECK(!ValidateTranslationRequest(request).ok());

  TranslatorFailure failure{TranslatorFailureCode::kNetwork, true,
                            "network unavailable"};
  TEST_CHECK(ValidateTranslatorFailure(failure).ok());
  failure.code = static_cast<TranslatorFailureCode>(999);
  TEST_CHECK(!ValidateTranslatorFailure(failure).ok());

  request = Request(2, 1, "bounded");
  TranslationResult empty = TranslationSuccess{""};
  TEST_CHECK(!ValidateTranslationResultForRequest(request, empty).ok());
  TranslationResult oversized = TranslationSuccess{std::string(4097, 'x')};
  TEST_CHECK(!ValidateTranslationResultForRequest(request, oversized).ok());

  TranslationSubmitResult accepted{TranslationSubmitStatus::kAccepted,
                                   std::nullopt};
  TEST_CHECK(ValidateTranslationSubmitResult(accepted).ok());
  accepted.failure =
      TranslatorFailure{TranslatorFailureCode::kInternal, false, "bad"};
  TEST_CHECK(!ValidateTranslationSubmitResult(accepted).ok());
  TranslationSubmitResult rejected{TranslationSubmitStatus::kRejected,
                                   std::nullopt};
  TEST_CHECK(!ValidateTranslationSubmitResult(rejected).ok());
  return true;
}

bool AcceptedCallbacksArePostedAndMayCompleteOutOfOrder() {
  base::SingleThreadTaskExecutor executor;
  TranslationRequest first = Request(1, 1, "hello");
  TranslationRequest second = Request(2, 2, "hello world");
  ScriptedTranslatorScript script;
  script.expectations = {{first}, {second}};
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      std::move(script), base::SequencedTaskRunner::GetCurrentDefault());

  std::vector<CallbackRecord> callbacks;
  TEST_CHECK(pair.translator->Translate(first, RecordInto(&callbacks)).status ==
             TranslationSubmitStatus::kAccepted);
  TEST_CHECK(pair.translator->Translate(second, RecordInto(&callbacks)).status ==
             TranslationSubmitStatus::kAccepted);
  TEST_CHECK(callbacks.empty());
  TEST_CHECK(pair.controller->pending_request_count() == 2);

  TEST_CHECK(pair.controller->PostSuccess(second.token, "hola mundo"));
  TEST_CHECK(pair.controller->PostSuccess(first.token, "hola"));
  TEST_CHECK(callbacks.empty());
  base::RunLoop().RunUntilIdle();

  TEST_CHECK(callbacks.size() == 2);
  TEST_CHECK(callbacks[0].token == second.token);
  TEST_CHECK(callbacks[1].token == first.token);
  TEST_CHECK(std::get<TranslationSuccess>(callbacks[0].result).text ==
             "hola mundo");
  TEST_CHECK(std::get<TranslationSuccess>(callbacks[1].result).text == "hola");
  TEST_CHECK(pair.controller->pending_request_count() == 0);
  TEST_CHECK(pair.controller->expectations_satisfied());
  TEST_CHECK(pair.controller->requests() ==
             std::vector<TranslationRequest>({first, second}));
  return true;
}

bool CancellationIsAdvisoryAndLateCallbackRemainsTyped() {
  base::SingleThreadTaskExecutor executor;
  TranslationRequest request = Request(3, 1, "replaceable");
  ScriptedTranslatorScript script;
  script.expectations = {{request}};
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      std::move(script), base::SequencedTaskRunner::GetCurrentDefault());

  std::vector<CallbackRecord> callbacks;
  TEST_CHECK(pair.translator->Translate(request, RecordInto(&callbacks)).status ==
             TranslationSubmitStatus::kAccepted);
  TEST_CHECK(pair.controller->PostFailure(
      request.token,
      {TranslatorFailureCode::kNetwork, true, "late network failure"}));
  TEST_CHECK(pair.controller->pending_request_count() == 1);
  pair.translator->Cancel(request.token);
  TEST_CHECK(pair.controller->cancellations() ==
             std::vector<TranslationRequestToken>({request.token}));
  TEST_CHECK(callbacks.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(callbacks.size() == 1);
  const auto* failure = std::get_if<TranslatorFailure>(&callbacks[0].result);
  TEST_CHECK(failure);
  TEST_CHECK(failure->code == TranslatorFailureCode::kNetwork);
  TEST_CHECK(failure->retryable);
  TEST_CHECK(pair.controller->pending_request_count() == 0);
  TEST_CHECK(pair.controller->expectations_satisfied());
  return true;
}

bool RequestTokenCannotBeReusedWhileCallbackIsPosted() {
  base::SingleThreadTaskExecutor executor;
  TranslationRequest first = Request(30, 1, "first");
  TranslationRequest reused = Request(30, 2, "second");
  ScriptedTranslatorScript script;
  script.expectations = {{first}, {reused}};
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      std::move(script), base::SequencedTaskRunner::GetCurrentDefault());

  std::vector<CallbackRecord> callbacks;
  TEST_CHECK(pair.translator->Translate(first, RecordInto(&callbacks)).status ==
             TranslationSubmitStatus::kAccepted);
  TEST_CHECK(pair.controller->PostSuccess(first.token, "primero"));
  TEST_CHECK(pair.controller->pending_request_count() == 1);
  TEST_CHECK(pair.translator->Translate(reused, RecordInto(&callbacks)).status ==
             TranslationSubmitStatus::kRejected);
  TEST_CHECK(pair.controller->failed());
  TEST_CHECK(pair.controller->diagnostic().find("reused") != std::string::npos);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(callbacks.size() == 1);
  TEST_CHECK(pair.controller->pending_request_count() == 0);
  return true;
}

bool SynchronousSubmissionFailureIsTypedAndHasNoCallback() {
  base::SingleThreadTaskExecutor executor;
  TranslationRequest request = Request(4, 1, "unsupported");
  TranslatorFailure failure{TranslatorFailureCode::kUnsupportedLanguagePair,
                            false, "unsupported pair"};
  ScriptedTranslatorScript script;
  script.expectations = {
      {request,
       {TranslationSubmitStatus::kUnsupported, std::move(failure)}}};
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      std::move(script), base::SequencedTaskRunner::GetCurrentDefault());

  std::vector<CallbackRecord> callbacks;
  TranslationSubmitResult result =
      pair.translator->Translate(request, RecordInto(&callbacks));
  TEST_CHECK(result.status == TranslationSubmitStatus::kUnsupported);
  TEST_CHECK(result.failure.has_value());
  TEST_CHECK(result.failure->code ==
             TranslatorFailureCode::kUnsupportedLanguagePair);
  TEST_CHECK(pair.controller->pending_request_count() == 0);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(callbacks.empty());
  TEST_CHECK(pair.controller->expectations_satisfied());
  return true;
}

bool MismatchAndDestructionFailClosed() {
  base::SingleThreadTaskExecutor executor;
  TranslationRequest expected = Request(5, 1, "expected");
  ScriptedTranslatorScript mismatch_script;
  mismatch_script.expectations = {{expected}};
  ScriptedTranslatorPair mismatch = CreateScriptedTranslator(
      std::move(mismatch_script),
      base::SequencedTaskRunner::GetCurrentDefault());
  TranslationRequest wrong = expected;
  wrong.source_text = "wrong";
  std::vector<CallbackRecord> callbacks;
  TEST_CHECK(mismatch.translator->Translate(wrong, RecordInto(&callbacks)).status ==
             TranslationSubmitStatus::kRejected);
  TEST_CHECK(mismatch.controller->failed());
  TEST_CHECK(mismatch.controller->pending_request_count() == 0);

  ScriptedTranslatorScript destruction_script;
  destruction_script.expectations = {{expected}};
  ScriptedTranslatorPair destruction = CreateScriptedTranslator(
      std::move(destruction_script),
      base::SequencedTaskRunner::GetCurrentDefault());
  TEST_CHECK(destruction.translator
                 ->Translate(expected, RecordInto(&callbacks))
                 .status == TranslationSubmitStatus::kAccepted);
  TEST_CHECK(destruction.controller->PostSuccess(expected.token, "translated"));
  destruction.translator.reset();
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(callbacks.size() == 1);
  TEST_CHECK(callbacks[0].token == expected.token);
  TEST_CHECK(std::get<TranslationSuccess>(callbacks[0].result).text ==
             "translated");
  TEST_CHECK(destruction.controller->pending_request_count() == 0);
  TEST_CHECK(destruction.controller->expectations_satisfied());
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"RequestAndFailureValidationIsClosedAndBounded",
       &RequestAndFailureValidationIsClosedAndBounded},
      {"AcceptedCallbacksArePostedAndMayCompleteOutOfOrder",
       &AcceptedCallbacksArePostedAndMayCompleteOutOfOrder},
      {"CancellationIsAdvisoryAndLateCallbackRemainsTyped",
       &CancellationIsAdvisoryAndLateCallbackRemainsTyped},
      {"RequestTokenCannotBeReusedWhileCallbackIsPosted",
       &RequestTokenCannotBeReusedWhileCallbackIsPosted},
      {"SynchronousSubmissionFailureIsTypedAndHasNoCallback",
       &SynchronousSubmissionFailureIsTypedAndHasNoCallback},
      {"MismatchAndDestructionFailClosed", &MismatchAndDestructionFailClosed},
  };
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      return 1;
    }
  }
  std::cout << "Passed " << std::size(tests)
            << " scripted translator tests." << std::endl;
  return 0;
}

}  // namespace
}  // namespace speech_harness

int main() {
  return speech_harness::RunTests();
}
