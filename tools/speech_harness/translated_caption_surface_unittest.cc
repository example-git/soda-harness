#include "tools/speech_harness/translated_caption_surface.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "base/functional/bind.h"
#include "base/run_loop.h"
#include "base/synchronization/waitable_event.h"
#include "base/task/sequenced_task_runner.h"
#include "base/task/single_thread_task_executor.h"
#include "base/threading/thread.h"
#include "base/time/time.h"
#include "tools/speech_harness/scripted_translator.h"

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

TranslatedCaptionSurfaceOptions SurfaceOptions(
    TranslationFailurePolicy failure_policy =
        TranslationFailurePolicy::kContinue) {
  TranslatedCaptionSurfaceOptions options;
  options.surface_id = 7;
  options.source_language = "en-US";
  options.target_language = "es";
  options.failure_policy = failure_policy;
  options.request_timeout = base::Seconds(5);
  options.stabilizer.min_token_frequency = 0;
  options.output_queue = {64, 128 * 1024};
  return options;
}

ScriptedTranslatorScript AnyValidScript(size_t request_count) {
  ScriptedTranslatorScript script;
  script.expectations.resize(request_count);
  for (ScriptedTranslationExpectation& expectation : script.expectations) {
    expectation.match_mode = ScriptedTranslationMatchMode::kAnyValid;
  }
  return script;
}

std::shared_ptr<const CanonicalEvent> CaptionEvent(
    EventId event_id,
    uint64_t session_sequence,
    SegmentId segment_id,
    uint64_t revision,
    bool is_final,
    std::string text,
    std::optional<std::string> language = std::nullopt) {
  auto event = std::make_shared<CanonicalEvent>();
  event->envelope.event_id = event_id;
  event->envelope.session_id = 1;
  event->envelope.surface_id = 0;
  event->envelope.session_sequence = session_sequence;
  event->envelope.surface_sequence = 0;
  event->envelope.attribution_status = AttributionStatus::kComplete;
  event->envelope.source_ranges.push_back(
      {1, event_id, event_id + 4, event_id, event_id + 4, std::nullopt,
       std::nullopt, std::nullopt});
  event->envelope.event_created_at_ns = 1000 + event_id;
  event->envelope.kind = CanonicalEventKind::kCaptionRevision;
  event->envelope.trace_graph_id = 2000 + event_id;

  CaptionRevision caption;
  caption.caption_segment_id = segment_id;
  caption.revision = revision;
  caption.text = std::move(text);
  caption.is_final = is_final;
  caption.source_recognition_event_id = 100 + event_id;
  caption.source_recognition_segment_id = segment_id;
  caption.source_recognition_revision = revision;
  caption.source_recognition_session_sequence = session_sequence - 1;
  caption.source_recognition_event_created_at_ns = 900 + event_id;
  caption.backend_callback_trace_node_id = 3000 + event_id;
  caption.audio_start_frame = event_id;
  caption.audio_end_frame = event_id + 4;
  caption.language = std::move(language);
  event->payload = std::move(caption);
  return event;
}

const TranslatedCaptionRevision* AsTranslated(
    const TranslationSurfaceEmission& emission) {
  return std::get_if<TranslatedCaptionRevision>(&emission.payload);
}

const StreamingError* AsError(const TranslationSurfaceEmission& emission) {
  return std::get_if<StreamingError>(&emission.payload);
}

const SegmentBoundary* AsBoundary(
    const TranslationSurfaceEmission& emission) {
  return std::get_if<SegmentBoundary>(&emission.payload);
}

bool SameSourceRanges(const std::vector<SourceRange>& left,
                      const std::vector<SourceRange>& right) {
  return left.size() == right.size() &&
         std::equal(
             left.begin(), left.end(), right.begin(),
             [](const SourceRange& first, const SourceRange& second) {
               return first.source_epoch == second.source_epoch &&
                      first.first_epoch_frame == second.first_epoch_frame &&
                      first.end_epoch_frame == second.end_epoch_frame &&
                      first.first_session_frame ==
                          second.first_session_frame &&
                      first.end_session_frame == second.end_session_frame &&
                      first.capture_start_ns == second.capture_start_ns &&
                      first.capture_end_ns == second.capture_end_ns &&
                      first.capture_uncertainty_ns ==
                          second.capture_uncertainty_ns;
             });
}

struct SurfaceCallbacks {
  std::vector<TranslationSurfaceEmission> emissions;
  std::vector<TranslationSurfaceFailure> failures;
  std::vector<TranslationDrainResult> drains;
  std::vector<std::string> order;
};

std::unique_ptr<TranslatedCaptionSurface> CreateSurface(
    TranslatedCaptionSurfaceOptions options,
    std::unique_ptr<Translator> translator,
    SurfaceCallbacks* callbacks) {
  return std::make_unique<TranslatedCaptionSurface>(
      std::move(options), std::move(translator),
      base::SequencedTaskRunner::GetCurrentDefault(),
      base::BindRepeating(
          [](SurfaceCallbacks* callbacks, TranslationSurfaceEmission emission) {
            callbacks->order.push_back("emission");
            callbacks->emissions.push_back(std::move(emission));
          },
          callbacks),
      base::BindRepeating(
          [](SurfaceCallbacks* callbacks, TranslationSurfaceFailure failure) {
            callbacks->order.push_back("failure");
            callbacks->failures.push_back(std::move(failure));
          },
          callbacks),
      base::BindRepeating(
          [](SurfaceCallbacks* callbacks, TranslationDrainResult result) {
            callbacks->order.push_back("drained");
            callbacks->drains.push_back(std::move(result));
          },
          callbacks));
}

void RunUntilIdle() {
  base::RunLoop().RunUntilIdle();
}

void RunFor(base::TimeDelta duration) {
  base::RunLoop loop;
  base::SequencedTaskRunner::GetCurrentDefault()->PostDelayedTask(
      FROM_HERE, loop.QuitClosure(), duration);
  loop.Run();
  RunUntilIdle();
}

bool InterimReplacementCancelsAndRejectsStaleCallbacks() {
  base::SingleThreadTaskExecutor executor;
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(2), base::SequencedTaskRunner::GetCurrentDefault());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(SurfaceOptions(), std::move(pair.translator),
                               &callbacks);
  TEST_CHECK(surface->configuration_validation().ok());

  auto first = CaptionEvent(1, 2, 10, 1, false, "hello");
  TEST_CHECK(surface->OnCaptionEvent(first) ==
             TranslatedCaptionInputStatus::kAccepted);
  TEST_CHECK(controller->requests().size() == 1);
  const TranslationRequestToken first_token = controller->requests()[0].token;

  auto second = CaptionEvent(2, 3, 10, 2, false, "hello world");
  TEST_CHECK(surface->OnCaptionEvent(second) ==
             TranslatedCaptionInputStatus::kAccepted);
  TEST_CHECK(controller->requests().size() == 2);
  const TranslationRequestToken second_token = controller->requests()[1].token;
  TEST_CHECK(controller->cancellations() ==
             std::vector<TranslationRequestToken>({first_token}));

  TEST_CHECK(controller->PostSuccess(first_token, "obsoleto"));
  TEST_CHECK(controller->PostSuccess(second_token, "hola mundo"));
  RunUntilIdle();

  TEST_CHECK(callbacks.failures.empty());
  TEST_CHECK(callbacks.emissions.size() == 1);
  const TranslatedCaptionRevision* translated =
      AsTranslated(callbacks.emissions[0]);
  TEST_CHECK(translated);
  TEST_CHECK(translated->text == "hola mundo");
  TEST_CHECK(!translated->is_final);
  TEST_CHECK(translated->translated_revision == 1);
  TEST_CHECK(translated->source_caption_event_id ==
             second->envelope.event_id);
  TEST_CHECK(callbacks.emissions[0].source_event == second);
  TEST_CHECK(controller->expectations_satisfied());
  return true;
}

bool ExactInterimResultIsCachedForItsFinalRevision() {
  base::SingleThreadTaskExecutor executor;
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(1), base::SequencedTaskRunner::GetCurrentDefault());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(SurfaceOptions(), std::move(pair.translator),
                               &callbacks);

  auto interim = CaptionEvent(10, 11, 20, 1, false, "same words");
  TEST_CHECK(surface->OnCaptionEvent(interim) ==
             TranslatedCaptionInputStatus::kAccepted);
  const TranslationRequest request = controller->requests()[0];
  TEST_CHECK(controller->PostSuccess(request.token, "mismas palabras"));
  RunUntilIdle();
  TEST_CHECK(callbacks.emissions.size() == 1);

  auto final = CaptionEvent(11, 12, 20, 2, true, "same words");
  TEST_CHECK(surface->OnCaptionEvent(final) ==
             TranslatedCaptionInputStatus::kAccepted);
  TEST_CHECK(controller->requests().size() == 1);
  TEST_CHECK(callbacks.emissions.size() == 2);
  const TranslatedCaptionRevision* interim_translation =
      AsTranslated(callbacks.emissions[0]);
  const TranslatedCaptionRevision* final_translation =
      AsTranslated(callbacks.emissions[1]);
  TEST_CHECK(interim_translation && final_translation);
  TEST_CHECK(interim_translation->translated_revision == 1);
  TEST_CHECK(!interim_translation->is_final);
  TEST_CHECK(final_translation->translated_revision == 2);
  TEST_CHECK(final_translation->is_final);
  TEST_CHECK(final_translation->text == "mismas palabras");
  TEST_CHECK(final_translation->source_caption_event_id ==
             final->envelope.event_id);
  TEST_CHECK(callbacks.emissions[1].source_event == final);
  TEST_CHECK(surface->BeginUpstreamCompletion(false));
  TEST_CHECK(surface->drain_result().failed == false);
  TEST_CHECK(controller->expectations_satisfied());
  return true;
}

bool FinalTranslationsPublishInSourceOrder() {
  base::SingleThreadTaskExecutor executor;
  TranslatedCaptionSurfaceOptions options = SurfaceOptions();
  options.max_active_final_requests = 2;
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(2), base::SequencedTaskRunner::GetCurrentDefault());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(std::move(options), std::move(pair.translator),
                               &callbacks);

  auto first = CaptionEvent(20, 21, 30, 1, true, "first");
  auto second = CaptionEvent(21, 22, 31, 1, true, "second");
  TEST_CHECK(surface->OnCaptionEvent(first) ==
             TranslatedCaptionInputStatus::kAccepted);
  TEST_CHECK(surface->OnCaptionEvent(second) ==
             TranslatedCaptionInputStatus::kAccepted);
  const std::vector<TranslationRequest> requests = controller->requests();
  TEST_CHECK(requests.size() == 2);

  TEST_CHECK(controller->PostSuccess(requests[1].token, "segundo"));
  RunUntilIdle();
  TEST_CHECK(callbacks.emissions.empty());
  TEST_CHECK(controller->PostSuccess(requests[0].token, "primero"));
  RunUntilIdle();

  TEST_CHECK(callbacks.emissions.size() == 2);
  TEST_CHECK(AsTranslated(callbacks.emissions[0]));
  TEST_CHECK(AsTranslated(callbacks.emissions[1]));
  TEST_CHECK(AsTranslated(callbacks.emissions[0])->text == "primero");
  TEST_CHECK(AsTranslated(callbacks.emissions[1])->text == "segundo");
  TEST_CHECK(callbacks.emissions[0].source_event == first);
  TEST_CHECK(callbacks.emissions[1].source_event == second);
  TEST_CHECK(controller->expectations_satisfied());
  return true;
}

bool FailurePoliciesRemainDownstreamAndTyped() {
  base::SingleThreadTaskExecutor executor;
  const TranslatorFailure network_failure{TranslatorFailureCode::kNetwork,
                                          false, "translation network failed"};

  {
    ScriptedTranslatorPair pair = CreateScriptedTranslator(
        AnyValidScript(1), base::SequencedTaskRunner::GetCurrentDefault());
    auto controller = pair.controller;
    SurfaceCallbacks callbacks;
    auto surface = CreateSurface(
        SurfaceOptions(TranslationFailurePolicy::kContinue),
        std::move(pair.translator), &callbacks);
    auto final = CaptionEvent(30, 31, 40, 1, true, "source");
    TEST_CHECK(surface->OnCaptionEvent(final) ==
               TranslatedCaptionInputStatus::kAccepted);
    TEST_CHECK(!surface->BeginUpstreamCompletion(false));
    TEST_CHECK(controller->PostFailure(controller->requests()[0].token,
                                       network_failure));
    RunUntilIdle();
    TEST_CHECK(callbacks.failures.empty());
    TEST_CHECK(callbacks.emissions.empty());
    TEST_CHECK(callbacks.drains.size() == 1);
    TEST_CHECK(callbacks.drains[0].failed);
    TEST_CHECK(!callbacks.drains[0].final_translation_abandoned);
    TEST_CHECK(!callbacks.drains[0].terminal_boundary.has_value());
    TEST_CHECK(callbacks.drains[0].error_code ==
               ErrorCode::kTranslatorFailed);
    TEST_CHECK(callbacks.drains[0].request.has_value());
    TEST_CHECK(callbacks.drains[0].request->source_caption_event_id ==
               final->envelope.event_id);
    TEST_CHECK(SameSourceRanges(callbacks.drains[0].source_ranges,
                                final->envelope.source_ranges));
    TEST_CHECK(callbacks.drains[0].trace_graph_id ==
               final->envelope.trace_graph_id);
    TEST_CHECK(callbacks.drains[0].source_event == final);
    TEST_CHECK(callbacks.order == std::vector<std::string>({"drained"}));
  }

  {
    ScriptedTranslatorPair pair = CreateScriptedTranslator(
        AnyValidScript(1), base::SequencedTaskRunner::GetCurrentDefault());
    auto controller = pair.controller;
    SurfaceCallbacks callbacks;
    auto surface = CreateSurface(
        SurfaceOptions(TranslationFailurePolicy::kSourceTextFallback),
        std::move(pair.translator), &callbacks);
    auto final = CaptionEvent(40, 41, 50, 1, true, "source fallback");
    TEST_CHECK(surface->OnCaptionEvent(final) ==
               TranslatedCaptionInputStatus::kAccepted);
    TEST_CHECK(controller->PostFailure(controller->requests()[0].token,
                                       network_failure));
    RunUntilIdle();
    TEST_CHECK(callbacks.failures.empty());
    TEST_CHECK(callbacks.emissions.size() == 2);
    TEST_CHECK(AsError(callbacks.emissions[0]));
    const TranslatedCaptionRevision* fallback =
        AsTranslated(callbacks.emissions[1]);
    TEST_CHECK(fallback);
    TEST_CHECK(fallback->is_final);
    TEST_CHECK(fallback->status == TranslationStatus::kSourceTextFallback);
    TEST_CHECK(fallback->text == "source fallback");
    TEST_CHECK(fallback->source_text_sha256 ==
               ComputeTranslationSourceDigest(fallback->text));
  }

  {
    ScriptedTranslatorPair pair = CreateScriptedTranslator(
        AnyValidScript(1), base::SequencedTaskRunner::GetCurrentDefault());
    auto controller = pair.controller;
    SurfaceCallbacks callbacks;
    auto surface = CreateSurface(
        SurfaceOptions(TranslationFailurePolicy::kCompleteSurface),
        std::move(pair.translator), &callbacks);
    auto final = CaptionEvent(50, 51, 60, 1, true, "terminate translation");
    TEST_CHECK(surface->OnCaptionEvent(final) ==
               TranslatedCaptionInputStatus::kAccepted);
    TEST_CHECK(controller->PostFailure(controller->requests()[0].token,
                                       network_failure));
    RunUntilIdle();
    TEST_CHECK(callbacks.emissions.empty());
    TEST_CHECK(callbacks.failures.size() == 1);
    TEST_CHECK(callbacks.failures[0].code == ErrorCode::kTranslatorFailed);
    TEST_CHECK(callbacks.failures[0].initiating_actor ==
               CompletionActor::kTranslator);
    TEST_CHECK(callbacks.failures[0].request.has_value());
    TEST_CHECK(callbacks.failures[0].source_event == final);
    TEST_CHECK(surface->closed());
  }
  return true;
}

bool VisibleInterimDrainFailureRetainsTerminalBoundary() {
  base::SingleThreadTaskExecutor executor;
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(2), base::SequencedTaskRunner::GetCurrentDefault());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(
      SurfaceOptions(TranslationFailurePolicy::kContinue),
      std::move(pair.translator), &callbacks);

  auto interim = CaptionEvent(55, 56, 65, 1, false, "visible");
  TEST_CHECK(surface->OnCaptionEvent(interim) ==
             TranslatedCaptionInputStatus::kAccepted);
  const TranslationRequest interim_request = controller->requests()[0];
  TEST_CHECK(controller->PostSuccess(interim_request.token, "visible-es"));
  RunUntilIdle();
  TEST_CHECK(callbacks.emissions.size() == 1);
  const TranslatedCaptionRevision* translated_interim =
      AsTranslated(callbacks.emissions[0]);
  TEST_CHECK(translated_interim);
  TEST_CHECK(!translated_interim->is_final);
  TEST_CHECK(translated_interim->translated_revision == 1);

  auto final = CaptionEvent(56, 57, 65, 2, true, "visible final");
  TEST_CHECK(surface->OnCaptionEvent(final) ==
             TranslatedCaptionInputStatus::kAccepted);
  TEST_CHECK(controller->requests().size() == 2);
  const TranslationRequest final_request = controller->requests()[1];
  TEST_CHECK(final_request.key.translated_segment_id ==
             interim_request.key.translated_segment_id);
  TEST_CHECK(!surface->BeginUpstreamCompletion(false));
  TEST_CHECK(controller->PostFailure(
      final_request.token,
      {TranslatorFailureCode::kNetwork, false, "final failed"}));
  RunUntilIdle();

  TEST_CHECK(callbacks.failures.empty());
  TEST_CHECK(callbacks.emissions.size() == 1);
  TEST_CHECK(callbacks.drains.size() == 1);
  const TranslationDrainResult& drain = callbacks.drains[0];
  TEST_CHECK(drain.failed);
  TEST_CHECK(!drain.final_translation_abandoned);
  TEST_CHECK(drain.terminal_boundary.has_value());
  TEST_CHECK(drain.terminal_boundary->segment_id ==
             translated_interim->translated_segment_id);
  TEST_CHECK(drain.terminal_boundary->last_revision == 1);
  TEST_CHECK(drain.terminal_boundary->reason ==
             SegmentBoundaryReason::kSurfacePolicy);
  TEST_CHECK(drain.terminal_boundary->next_session_frame ==
             std::optional<SessionFrameIndex>(60));
  TEST_CHECK(drain.request ==
             std::optional<TranslationRequestKey>(final_request.key));
  TEST_CHECK(SameSourceRanges(drain.source_ranges,
                              final->envelope.source_ranges));
  TEST_CHECK(drain.trace_graph_id == final->envelope.trace_graph_id);
  TEST_CHECK(drain.source_event == final);
  TEST_CHECK(callbacks.order ==
             std::vector<std::string>({"emission", "drained"}));
  TEST_CHECK(controller->expectations_satisfied());
  return true;
}

bool LanguageBarrierStartsANewGenerationAndSegment() {
  base::SingleThreadTaskExecutor executor;
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(2), base::SequencedTaskRunner::GetCurrentDefault());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(SurfaceOptions(), std::move(pair.translator),
                               &callbacks);

  auto first = CaptionEvent(60, 61, 70, 1, false, "hello");
  TEST_CHECK(surface->OnCaptionEvent(first) ==
             TranslatedCaptionInputStatus::kAccepted);
  TEST_CHECK(controller->PostSuccess(controller->requests()[0].token, "hola"));
  RunUntilIdle();
  TEST_CHECK(callbacks.emissions.size() == 1);
  const TranslatedCaptionRevision* first_translation =
      AsTranslated(callbacks.emissions[0]);
  TEST_CHECK(first_translation);
  TEST_CHECK(first_translation->translation_generation == 1);
  TEST_CHECK(first_translation->source_language == "en-US");

  TEST_CHECK(surface->ObserveSourceLanguage("fr").ok());
  TEST_CHECK(callbacks.emissions.size() == 2);
  TEST_CHECK(AsBoundary(callbacks.emissions[1]));
  TEST_CHECK(AsBoundary(callbacks.emissions[1])->reason ==
             SegmentBoundaryReason::kLanguageGenerationChange);
  TEST_CHECK(callbacks.emissions[1].source_event == first);

  auto second = CaptionEvent(61, 62, 70, 2, false, "bonjour");
  TEST_CHECK(surface->OnCaptionEvent(second) ==
             TranslatedCaptionInputStatus::kAccepted);
  TEST_CHECK(callbacks.emissions.size() == 2);

  const std::vector<TranslationRequest> requests = controller->requests();
  TEST_CHECK(requests.size() == 2);
  TEST_CHECK(requests[1].key.translation_generation == 2);
  TEST_CHECK(requests[1].key.source_language_generation == 2);
  TEST_CHECK(requests[1].key.source_language == "fr");
  TEST_CHECK(requests[1].key.translated_segment_id !=
             requests[0].key.translated_segment_id);
  TEST_CHECK(controller->PostSuccess(requests[1].token, "buenos dias"));
  RunUntilIdle();
  TEST_CHECK(callbacks.emissions.size() == 3);
  const TranslatedCaptionRevision* second_translation =
      AsTranslated(callbacks.emissions[2]);
  TEST_CHECK(second_translation);
  TEST_CHECK(second_translation->translation_generation == 2);
  TEST_CHECK(second_translation->source_language == "fr");
  return true;
}

bool SourceLanguageBarrierImmediatelyRejectsLateInterim() {
  base::SingleThreadTaskExecutor executor;
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(2), base::SequencedTaskRunner::GetCurrentDefault());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(SurfaceOptions(), std::move(pair.translator),
                               &callbacks);

  auto old_caption = CaptionEvent(62, 63, 71, 1, false, "hello");
  TEST_CHECK(surface->OnCaptionEvent(old_caption) ==
             TranslatedCaptionInputStatus::kAccepted);
  const TranslationRequestToken old_token = controller->requests()[0].token;

  TEST_CHECK(controller->PostSuccess(old_token, "stale"));
  TEST_CHECK(surface->ObserveSourceLanguage("fr").ok());
  TEST_CHECK(controller->cancellations() ==
             std::vector<TranslationRequestToken>({old_token}));
  TEST_CHECK(callbacks.emissions.empty());

  RunUntilIdle();
  TEST_CHECK(callbacks.emissions.empty());

  auto new_caption = CaptionEvent(63, 64, 71, 2, false, "bonjour");
  TEST_CHECK(surface->OnCaptionEvent(new_caption) ==
             TranslatedCaptionInputStatus::kAccepted);
  const std::vector<TranslationRequest> requests = controller->requests();
  TEST_CHECK(requests.size() == 2);
  TEST_CHECK(requests[1].key.translation_generation == 2);
  TEST_CHECK(requests[1].key.source_language_generation == 2);
  TEST_CHECK(requests[1].key.source_language == "fr");
  TEST_CHECK(controller->PostSuccess(requests[1].token, "salut"));
  RunUntilIdle();
  TEST_CHECK(callbacks.emissions.size() == 1);
  TEST_CHECK(AsTranslated(callbacks.emissions[0]));
  TEST_CHECK(AsTranslated(callbacks.emissions[0])->text == "salut");
  return true;
}

bool TargetLanguageBarrierPreservesAcceptedFinal() {
  base::SingleThreadTaskExecutor executor;
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(2), base::SequencedTaskRunner::GetCurrentDefault());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(SurfaceOptions(), std::move(pair.translator),
                               &callbacks);

  auto old_final = CaptionEvent(64, 65, 72, 1, true, "hello");
  TEST_CHECK(surface->OnCaptionEvent(old_final) ==
             TranslatedCaptionInputStatus::kAccepted);
  const TranslationRequest old_request = controller->requests()[0];
  TEST_CHECK(surface->UpdateTargetLanguage("de").ok());
  TEST_CHECK(controller->cancellations().empty());
  TEST_CHECK(callbacks.emissions.empty());

  TEST_CHECK(controller->PostSuccess(old_request.token, "hola"));
  RunUntilIdle();
  TEST_CHECK(callbacks.emissions.size() == 1);
  const TranslatedCaptionRevision* old_translation =
      AsTranslated(callbacks.emissions[0]);
  TEST_CHECK(old_translation);
  TEST_CHECK(old_translation->is_final);
  TEST_CHECK(old_translation->translation_generation == 1);
  TEST_CHECK(old_translation->target_language == "es");

  auto new_caption = CaptionEvent(65, 66, 73, 1, false, "good morning");
  TEST_CHECK(surface->OnCaptionEvent(new_caption) ==
             TranslatedCaptionInputStatus::kAccepted);
  const std::vector<TranslationRequest> requests = controller->requests();
  TEST_CHECK(requests.size() == 2);
  TEST_CHECK(requests[1].key.translation_generation == 2);
  TEST_CHECK(requests[1].key.source_language_generation == 1);
  TEST_CHECK(requests[1].key.target_language_generation == 2);
  TEST_CHECK(requests[1].key.target_language == "de");
  TEST_CHECK(controller->PostSuccess(requests[1].token, "guten morgen"));
  RunUntilIdle();
  TEST_CHECK(callbacks.emissions.size() == 2);
  TEST_CHECK(AsTranslated(callbacks.emissions[1]));
  TEST_CHECK(AsTranslated(callbacks.emissions[1])->target_language == "de");
  return true;
}

bool SourceFallbackRequiresOutputBoundsCoverCaptionBounds() {
  TranslatedCaptionSurfaceOptions options =
      SurfaceOptions(TranslationFailurePolicy::kSourceTextFallback);
  options.stabilizer.max_utf8_bytes = 1024;
  options.stabilizer.max_unicode_scalars = 512;
  options.max_output_utf8_bytes = 1023;
  TEST_CHECK(!ValidateTranslatedCaptionSurfaceOptions(options).ok());
  options.max_output_utf8_bytes = 1024;
  options.max_output_unicode_scalars = 511;
  TEST_CHECK(!ValidateTranslatedCaptionSurfaceOptions(options).ok());
  options.max_output_unicode_scalars = 512;
  TEST_CHECK(ValidateTranslatedCaptionSurfaceOptions(options).ok());
  options.stabilizer.display_format.normalize_spacing = true;
  TEST_CHECK(!ValidateTranslatedCaptionSurfaceOptions(options).ok());
  options.stabilizer.display_format.normalize_spacing = false;

  options.failure_policy = TranslationFailurePolicy::kContinue;
  options.max_output_utf8_bytes = 1;
  options.max_output_unicode_scalars = 1;
  TEST_CHECK(ValidateTranslatedCaptionSurfaceOptions(options).ok());
  return true;
}

bool CaptionScalarLimitRejectsOversizedSource() {
  base::SingleThreadTaskExecutor executor;
  TranslatedCaptionSurfaceOptions options = SurfaceOptions();
  options.stabilizer.max_utf8_bytes = 16;
  options.stabilizer.max_unicode_scalars = 1;
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(0), base::SequencedTaskRunner::GetCurrentDefault());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(std::move(options), std::move(pair.translator),
                               &callbacks);

  TEST_CHECK(surface->OnCaptionEvent(
                 CaptionEvent(66, 67, 74, 1, true, "éé")) ==
             TranslatedCaptionInputStatus::kFailed);
  TEST_CHECK(controller->requests().empty());
  TEST_CHECK(callbacks.emissions.empty());
  TEST_CHECK(callbacks.failures.size() == 1);
  TEST_CHECK(surface->closed());
  return true;
}

bool StaleCallbacksUseOneBoundedOwnerMailboxTask() {
  base::SingleThreadTaskExecutor executor;
  base::Thread callback_thread("translation-callback-mailbox");
  TEST_CHECK(callback_thread.Start());
  constexpr size_t kRequestCount = 257;
  TranslatedCaptionSurfaceOptions options = SurfaceOptions();
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(kRequestCount), callback_thread.task_runner());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(options, std::move(pair.translator), &callbacks);

  for (size_t index = 0; index < kRequestCount; ++index) {
    auto caption = CaptionEvent(100 + index, 101 + index, 200, index + 1,
                                false, "revision " + std::to_string(index));
    TEST_CHECK(surface->OnCaptionEvent(caption) ==
               TranslatedCaptionInputStatus::kAccepted);
    const TranslationRequestToken token = controller->requests().back().token;
    TEST_CHECK(controller->PostSuccess(
        token, "translated " + std::to_string(index)));

    base::WaitableEvent callback_entered(
        base::WaitableEvent::ResetPolicy::MANUAL,
        base::WaitableEvent::InitialState::NOT_SIGNALED);
    TEST_CHECK(callback_thread.task_runner()->PostTask(
        FROM_HERE, base::BindOnce(&base::WaitableEvent::Signal,
                                  base::Unretained(&callback_entered))));
    callback_entered.Wait();
  }
  TEST_CHECK(controller->cancellations().size() == kRequestCount - 1);
  TEST_CHECK(callbacks.emissions.empty());
  TEST_CHECK(surface->callback_mailbox_high_water_events() == 1);
  TEST_CHECK(surface->callback_mailbox_high_water_bytes() > 0);
  TEST_CHECK(surface->callback_mailbox_high_water_bytes() <=
             options.max_retained_text_bytes);

  RunUntilIdle();
  TEST_CHECK(callbacks.emissions.size() == 1);
  TEST_CHECK(AsTranslated(callbacks.emissions[0]));
  TEST_CHECK(AsTranslated(callbacks.emissions[0])->text == "translated 256");
  TEST_CHECK(controller->expectations_satisfied());
  callback_thread.Stop();
  return true;
}

bool FinalDrainWaitsButAbortCancelsImmediately() {
  base::SingleThreadTaskExecutor executor;
  {
    ScriptedTranslatorPair pair = CreateScriptedTranslator(
        AnyValidScript(1), base::SequencedTaskRunner::GetCurrentDefault());
    auto controller = pair.controller;
    SurfaceCallbacks callbacks;
    auto surface = CreateSurface(SurfaceOptions(), std::move(pair.translator),
                                 &callbacks);
    auto final = CaptionEvent(70, 71, 80, 1, true, "finish me");
    TEST_CHECK(surface->OnCaptionEvent(final) ==
               TranslatedCaptionInputStatus::kAccepted);
    const TranslationRequestToken token = controller->requests()[0].token;
    TEST_CHECK(!surface->BeginUpstreamCompletion(false));
    TEST_CHECK(callbacks.drains.empty());
    TEST_CHECK(controller->PostSuccess(token, "terminame"));
    RunUntilIdle();
    TEST_CHECK(callbacks.emissions.size() == 1);
    TEST_CHECK(AsTranslated(callbacks.emissions[0]));
    TEST_CHECK(AsTranslated(callbacks.emissions[0])->is_final);
    TEST_CHECK(callbacks.drains.size() == 1);
    TEST_CHECK(!callbacks.drains[0].failed);
    TEST_CHECK(callbacks.order ==
               std::vector<std::string>({"emission", "drained"}));
  }

  {
    ScriptedTranslatorPair pair = CreateScriptedTranslator(
        AnyValidScript(1), base::SequencedTaskRunner::GetCurrentDefault());
    auto controller = pair.controller;
    SurfaceCallbacks callbacks;
    auto surface = CreateSurface(SurfaceOptions(), std::move(pair.translator),
                                 &callbacks);
    TEST_CHECK(surface->OnCaptionEvent(
                   CaptionEvent(80, 81, 90, 1, true, "abort me")) ==
               TranslatedCaptionInputStatus::kAccepted);
    const TranslationRequestToken token = controller->requests()[0].token;
    TEST_CHECK(surface->BeginUpstreamCompletion(true));
    TEST_CHECK(controller->cancellations() ==
               std::vector<TranslationRequestToken>({token}));
    TEST_CHECK(controller->PostSuccess(token, "too late"));
    RunUntilIdle();
    TEST_CHECK(callbacks.emissions.empty());
    TEST_CHECK(callbacks.failures.empty());
    TEST_CHECK(callbacks.drains.empty());
  }
  return true;
}

bool MultipleDrainFailuresLatchFirstAndCancelRemainingFinals() {
  base::SingleThreadTaskExecutor executor;
  TranslatedCaptionSurfaceOptions options = SurfaceOptions();
  options.max_active_final_requests = 2;
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(2), base::SequencedTaskRunner::GetCurrentDefault());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(std::move(options), std::move(pair.translator),
                               &callbacks);

  auto first = CaptionEvent(90, 91, 100, 1, true, "first failure");
  auto second = CaptionEvent(91, 92, 101, 1, true, "second pending");
  TEST_CHECK(surface->OnCaptionEvent(first) ==
             TranslatedCaptionInputStatus::kAccepted);
  TEST_CHECK(surface->OnCaptionEvent(second) ==
             TranslatedCaptionInputStatus::kAccepted);
  const std::vector<TranslationRequest> requests = controller->requests();
  TEST_CHECK(requests.size() == 2);
  TEST_CHECK(!surface->BeginUpstreamCompletion(false));

  TEST_CHECK(controller->PostFailure(
      requests[0].token,
      {TranslatorFailureCode::kNetwork, false, "first is authoritative"}));
  RunUntilIdle();

  TEST_CHECK(callbacks.failures.empty());
  TEST_CHECK(callbacks.emissions.empty());
  TEST_CHECK(callbacks.drains.size() == 1);
  TEST_CHECK(callbacks.drains[0].failed);
  TEST_CHECK(callbacks.drains[0].final_translation_abandoned);
  TEST_CHECK(!callbacks.drains[0].terminal_boundary.has_value());
  TEST_CHECK(callbacks.drains[0].request ==
             std::optional<TranslationRequestKey>(requests[0].key));
  TEST_CHECK(callbacks.drains[0].diagnostic == "first is authoritative");
  TEST_CHECK(callbacks.drains[0].source_event == first);
  TEST_CHECK(controller->cancellations() ==
             std::vector<TranslationRequestToken>({requests[1].token}));
  TEST_CHECK(surface->pending_final_request_count() == 0);
  TEST_CHECK(controller->expectations_satisfied());
  return true;
}

bool DisplayFormattingAppliesOnlyAfterEnglishTranslation() {
  base::SingleThreadTaskExecutor executor;
  TranslatedCaptionSurfaceOptions english_options = SurfaceOptions();
  english_options.source_language = "ja";
  english_options.target_language = "en-US";
  english_options.target_display_format.normalize_spacing = true;
  english_options.target_display_format.capitalize_sentences = true;
  english_options.target_display_format.append_period_to_final = true;
  ScriptedTranslatorPair english_pair = CreateScriptedTranslator(
      AnyValidScript(1), base::SequencedTaskRunner::GetCurrentDefault());
  auto english_controller = english_pair.controller;
  SurfaceCallbacks english_callbacks;
  auto english_surface =
      CreateSurface(english_options, std::move(english_pair.translator),
                    &english_callbacks);

  const std::string exact_source = "  原文  ";
  TEST_CHECK(english_surface->OnCaptionEvent(CaptionEvent(
                 91, 92, 101, 1, true, exact_source, "ja")) ==
             TranslatedCaptionInputStatus::kAccepted);
  TEST_CHECK(english_controller->requests().size() == 1);
  TEST_CHECK(english_controller->requests()[0].source_text == exact_source);
  TEST_CHECK(english_controller->PostSuccess(
      english_controller->requests()[0].token, "  hello   , world”"));
  RunUntilIdle();
  TEST_CHECK(english_callbacks.emissions.size() == 1);
  TEST_CHECK(AsTranslated(english_callbacks.emissions[0]) != nullptr);
  TEST_CHECK(AsTranslated(english_callbacks.emissions[0])->text ==
             "Hello, world.”");
  TEST_CHECK(english_controller->expectations_satisfied());
  english_surface.reset();

  TranslatedCaptionSurfaceOptions french_options = SurfaceOptions();
  french_options.target_language = "fr";
  french_options.target_display_format = english_options.target_display_format;
  ScriptedTranslatorPair french_pair = CreateScriptedTranslator(
      AnyValidScript(1), base::SequencedTaskRunner::GetCurrentDefault());
  auto french_controller = french_pair.controller;
  SurfaceCallbacks french_callbacks;
  auto french_surface =
      CreateSurface(french_options, std::move(french_pair.translator),
                    &french_callbacks);
  TEST_CHECK(french_surface->OnCaptionEvent(
                 CaptionEvent(92, 93, 102, 1, true, "hello")) ==
             TranslatedCaptionInputStatus::kAccepted);
  TEST_CHECK(french_controller->PostSuccess(
      french_controller->requests()[0].token, "bonjour ; tout le monde"));
  RunUntilIdle();
  TEST_CHECK(french_callbacks.emissions.size() == 1);
  TEST_CHECK(AsTranslated(french_callbacks.emissions[0]) != nullptr);
  TEST_CHECK(AsTranslated(french_callbacks.emissions[0])->text ==
             "bonjour ; tout le monde");
  TEST_CHECK(french_controller->expectations_satisfied());
  return true;
}

bool SamePrimaryLanguageBypassesTranslator() {
  base::SingleThreadTaskExecutor executor;
  TranslatedCaptionSurfaceOptions options = SurfaceOptions();
  options.source_language = "en-US";
  options.target_language = "en";
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(0), base::SequencedTaskRunner::GetCurrentDefault());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(std::move(options), std::move(pair.translator),
                               &callbacks);

  TEST_CHECK(surface->OnCaptionEvent(
                 CaptionEvent(93, 94, 103, 1, true, "english", "en-GB")) ==
             TranslatedCaptionInputStatus::kSuppressed);
  TEST_CHECK(controller->requests().empty());
  TEST_CHECK(callbacks.emissions.empty());
  TEST_CHECK(callbacks.failures.empty());
  TEST_CHECK(controller->expectations_satisfied());
  return true;
}

bool RuntimeEnableSuppressesAndCancelsTranslationWork() {
  base::SingleThreadTaskExecutor executor;
  TranslatedCaptionSurfaceOptions options = SurfaceOptions();
  options.initially_enabled = false;
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(2), base::SequencedTaskRunner::GetCurrentDefault());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(std::move(options), std::move(pair.translator),
                               &callbacks);

  TEST_CHECK(!surface->enabled());
  TEST_CHECK(surface->OnCaptionEvent(
                 CaptionEvent(90, 91, 100, 1, false, "suppressed", "ja")) ==
             TranslatedCaptionInputStatus::kSuppressed);
  TEST_CHECK(controller->requests().empty());
  TEST_CHECK(surface->SetEnabled(true).ok());
  TEST_CHECK(surface->enabled());
  TEST_CHECK(surface->OnCaptionEvent(
                 CaptionEvent(91, 92, 100, 2, false, "translate", "ja")) ==
             TranslatedCaptionInputStatus::kAccepted);
  TEST_CHECK(controller->requests().size() == 1);
  const TranslationRequestToken cancelled = controller->requests()[0].token;
  TEST_CHECK(surface->SetEnabled(false).ok());
  TEST_CHECK(controller->cancellations() ==
             std::vector<TranslationRequestToken>({cancelled}));
  TEST_CHECK(controller->PostSuccess(cancelled, "stale"));
  RunUntilIdle();
  TEST_CHECK(callbacks.emissions.empty());

  TEST_CHECK(surface->OnCaptionEvent(
                 CaptionEvent(92, 93, 101, 1, false, "still suppressed", "ko")) ==
             TranslatedCaptionInputStatus::kSuppressed);
  TEST_CHECK(surface->SetEnabled(true).ok());
  TEST_CHECK(surface->OnCaptionEvent(
                 CaptionEvent(93, 94, 101, 2, true, "translate now", "ko")) ==
             TranslatedCaptionInputStatus::kAccepted);
  TEST_CHECK(controller->requests().size() == 2);
  const TranslationRequest request = controller->requests()[1];
  TEST_CHECK(request.key.source_language == "ko");
  TEST_CHECK(controller->PostSuccess(request.token, "translated"));
  RunUntilIdle();
  TEST_CHECK(callbacks.emissions.size() == 1);
  TEST_CHECK(AsTranslated(callbacks.emissions[0]) != nullptr);
  TEST_CHECK(AsTranslated(callbacks.emissions[0])->text == "translated");
  TEST_CHECK(controller->expectations_satisfied());
  return true;
}

bool AbsoluteDeadlineProducesTypedTranslationTimeout() {
  base::SingleThreadTaskExecutor executor;
  TranslatedCaptionSurfaceOptions options = SurfaceOptions();
  options.request_timeout = base::Milliseconds(10);
  ScriptedTranslatorPair pair = CreateScriptedTranslator(
      AnyValidScript(1), base::SequencedTaskRunner::GetCurrentDefault());
  auto controller = pair.controller;
  SurfaceCallbacks callbacks;
  auto surface = CreateSurface(std::move(options), std::move(pair.translator),
                               &callbacks);

  TEST_CHECK(surface->OnCaptionEvent(
                 CaptionEvent(90, 91, 100, 1, true, "timeout")) ==
             TranslatedCaptionInputStatus::kAccepted);
  const TranslationRequest request = controller->requests()[0];
  TEST_CHECK(!request.absolute_deadline.is_null());
  TEST_CHECK(request.absolute_deadline > base::TimeTicks::Now());
  TEST_CHECK(!surface->BeginUpstreamCompletion(false));
  RunFor(base::Milliseconds(30));

  TEST_CHECK(controller->cancellations() ==
             std::vector<TranslationRequestToken>({request.token}));
  TEST_CHECK(callbacks.failures.empty());
  TEST_CHECK(callbacks.emissions.empty());
  TEST_CHECK(callbacks.drains.size() == 1);
  TEST_CHECK(callbacks.drains[0].failed);
  TEST_CHECK(!callbacks.drains[0].final_translation_abandoned);
  TEST_CHECK(!callbacks.drains[0].terminal_boundary.has_value());
  TEST_CHECK(callbacks.drains[0].timeout_kind == TimeoutKind::kTranslation);
  TEST_CHECK(callbacks.drains[0].initiating_actor ==
             CompletionActor::kTimeoutPolicy);
  TEST_CHECK(callbacks.drains[0].error_code == ErrorCode::kTranslatorFailed);
  TEST_CHECK(callbacks.drains[0].request ==
             std::optional<TranslationRequestKey>(request.key));
  TEST_CHECK(callbacks.drains[0].source_event != nullptr);
  TEST_CHECK(callbacks.drains[0].trace_graph_id ==
             callbacks.drains[0].source_event->envelope.trace_graph_id);
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"InterimReplacementCancelsAndRejectsStaleCallbacks",
       &InterimReplacementCancelsAndRejectsStaleCallbacks},
      {"ExactInterimResultIsCachedForItsFinalRevision",
       &ExactInterimResultIsCachedForItsFinalRevision},
      {"FinalTranslationsPublishInSourceOrder",
       &FinalTranslationsPublishInSourceOrder},
      {"FailurePoliciesRemainDownstreamAndTyped",
       &FailurePoliciesRemainDownstreamAndTyped},
      {"VisibleInterimDrainFailureRetainsTerminalBoundary",
       &VisibleInterimDrainFailureRetainsTerminalBoundary},
      {"LanguageBarrierStartsANewGenerationAndSegment",
       &LanguageBarrierStartsANewGenerationAndSegment},
      {"SourceLanguageBarrierImmediatelyRejectsLateInterim",
       &SourceLanguageBarrierImmediatelyRejectsLateInterim},
      {"TargetLanguageBarrierPreservesAcceptedFinal",
       &TargetLanguageBarrierPreservesAcceptedFinal},
      {"SourceFallbackRequiresOutputBoundsCoverCaptionBounds",
       &SourceFallbackRequiresOutputBoundsCoverCaptionBounds},
      {"CaptionScalarLimitRejectsOversizedSource",
       &CaptionScalarLimitRejectsOversizedSource},
      {"StaleCallbacksUseOneBoundedOwnerMailboxTask",
       &StaleCallbacksUseOneBoundedOwnerMailboxTask},
      {"FinalDrainWaitsButAbortCancelsImmediately",
       &FinalDrainWaitsButAbortCancelsImmediately},
      {"MultipleDrainFailuresLatchFirstAndCancelRemainingFinals",
       &MultipleDrainFailuresLatchFirstAndCancelRemainingFinals},
      {"DisplayFormattingAppliesOnlyAfterEnglishTranslation",
       &DisplayFormattingAppliesOnlyAfterEnglishTranslation},
      {"SamePrimaryLanguageBypassesTranslator",
       &SamePrimaryLanguageBypassesTranslator},
      {"RuntimeEnableSuppressesAndCancelsTranslationWork",
       &RuntimeEnableSuppressesAndCancelsTranslationWork},
      {"AbsoluteDeadlineProducesTypedTranslationTimeout",
       &AbsoluteDeadlineProducesTypedTranslationTimeout},
  };
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      return 1;
    }
  }
  std::cout << "Passed " << std::size(tests)
            << " translated caption surface tests." << std::endl;
  return 0;
}

}  // namespace
}  // namespace speech_harness

int main() {
  return speech_harness::RunTests();
}
