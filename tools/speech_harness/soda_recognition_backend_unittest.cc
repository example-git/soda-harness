#include "tools/speech_harness/soda_recognition_backend.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/files/file_util.h"
#include "base/files/scoped_temp_dir.h"
#include "base/functional/bind.h"
#include "base/run_loop.h"
#include "base/synchronization/waitable_event.h"
#include "base/task/sequenced_task_runner.h"
#include "base/task/single_thread_task_executor.h"
#include "base/threading/thread.h"
#include "tools/speech_harness/proto/soda_api.pb.h"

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

enum class CallbackKind {
  kReady,
  kWritable,
  kResults,
  kNoMatch,
  kLanguage,
  kContext,
  kError,
  kStopped,
  kDisconnected,
};

class RecordingClient final : public RecognitionBackendClient {
 public:
  void OnBackendReady(BackendStreamToken token,
                      BackendCapabilities capabilities) override {
    tokens.push_back(token);
    last_capabilities = capabilities;
    callbacks.push_back(CallbackKind::kReady);
    if (ready_hook) {
      ready_hook.Run();
    }
  }

  void OnBackendWritable(BackendStreamToken token,
                         uint64_t writable_frames) override {
    tokens.push_back(token);
    last_writable_frames = writable_frames;
    callbacks.push_back(CallbackKind::kWritable);
  }

  void OnBackendResults(
      BackendStreamToken token,
      std::vector<BackendRecognitionResult> results) override {
    tokens.push_back(token);
    result_callbacks.push_back(std::move(results));
    callbacks.push_back(CallbackKind::kResults);
    if (results_hook) {
      results_hook.Run();
    }
  }

  void OnBackendNoMatch(BackendStreamToken token,
                        BackendNoMatchEvent no_match) override {
    tokens.push_back(token);
    no_matches.push_back(std::move(no_match));
    callbacks.push_back(CallbackKind::kNoMatch);
  }

  void OnBackendLanguage(BackendStreamToken token,
                         BackendLanguageUpdate language) override {
    tokens.push_back(token);
    languages.push_back(std::move(language));
    callbacks.push_back(CallbackKind::kLanguage);
  }

  void OnBackendContextUpdated(BackendStreamToken token,
                               ContextUpdateResult result) override {
    tokens.push_back(token);
    context_results.push_back(std::move(result));
    callbacks.push_back(CallbackKind::kContext);
  }

  void OnBackendError(BackendStreamToken token, BackendError error) override {
    tokens.push_back(token);
    errors.push_back(std::move(error));
    callbacks.push_back(CallbackKind::kError);
  }

  void OnBackendStopped(BackendStreamToken token,
                        BackendStopEvent stop) override {
    tokens.push_back(token);
    stops.push_back(stop);
    callbacks.push_back(CallbackKind::kStopped);
  }

  void OnBackendDisconnected(BackendStreamToken token) override {
    tokens.push_back(token);
    callbacks.push_back(CallbackKind::kDisconnected);
  }

  void ClearCallbacks() {
    callbacks.clear();
    tokens.clear();
  }

  std::vector<CallbackKind> callbacks;
  std::vector<BackendStreamToken> tokens;
  BackendCapabilities last_capabilities;
  uint64_t last_writable_frames = 0;
  std::vector<std::vector<BackendRecognitionResult>> result_callbacks;
  std::vector<BackendNoMatchEvent> no_matches;
  std::vector<BackendLanguageUpdate> languages;
  std::vector<ContextUpdateResult> context_results;
  std::vector<BackendError> errors;
  std::vector<BackendStopEvent> stops;
  base::RepeatingClosure ready_hook;
  base::RepeatingClosure results_hook;
};

struct FakeNativeState {
  bool loaded = true;
  bool context_supported = true;
  bool initialize_succeeds = true;
  bool start_succeeds = true;
  bool add_audio_succeeds = true;
  bool mark_done_succeeds = true;
  bool context_update_succeeds = true;
  std::optional<std::string> event_during_initialize;
  bool malformed_during_initialize = false;
  std::optional<std::string> event_during_start;
  std::optional<std::string> event_during_add_audio;
  std::vector<std::string> events_during_mark_done;

  base::FilePath loaded_library_path;
  std::string serialized_config;
  int sample_rate = 0;
  int channel_count = 0;
  SerializedSodaEventHandler callback = nullptr;
  void* callback_handle = nullptr;
  std::vector<std::string> audio_calls;
  std::vector<std::string> context_calls;
  int initialize_count = 0;
  int start_count = 0;
  int mark_done_count = 0;
  int context_update_count = 0;
  int shutdown_count = 0;

  bool EmitSerialized(std::string_view serialized) const {
    if (!callback || serialized.size() >
                         static_cast<size_t>(std::numeric_limits<int>::max())) {
      return false;
    }
    callback(serialized.data(), static_cast<int>(serialized.size()),
             callback_handle);
    return true;
  }

  bool EmitResponse(
      const speech::soda::chrome::SodaResponse& response) const {
    return EmitSerialized(response.SerializeAsString());
  }

  bool EmitMalformed(const char* data, int size) const {
    if (!callback) {
      return false;
    }
    callback(data, size, callback_handle);
    return true;
  }
};

class FakeNativeClient final : public SodaNativeClient {
 public:
  explicit FakeNativeClient(std::shared_ptr<FakeNativeState> state)
      : state_(std::move(state)) {}

  ~FakeNativeClient() override { Shutdown(); }

  bool is_loaded() const override { return state_->loaded; }
  bool is_initialized() const override { return initialized_; }
  bool supports_context_updates() const override {
    return state_->context_supported;
  }

  bool Initialize(::SerializedSodaConfig config,
                  int sample_rate,
                  int channel_count) override {
    ++state_->initialize_count;
    if (!state_->initialize_succeeds || !config.soda_config ||
        config.soda_config_size <= 0 || !config.callback) {
      return false;
    }
    state_->serialized_config.assign(config.soda_config,
                                     config.soda_config_size);
    state_->sample_rate = sample_rate;
    state_->channel_count = channel_count;
    state_->callback = config.callback;
    state_->callback_handle = config.callback_handle;
    initialized_ = true;
    if (state_->malformed_during_initialize) {
      state_->EmitMalformed(nullptr, -1);
    } else if (state_->event_during_initialize.has_value()) {
      state_->EmitSerialized(*state_->event_during_initialize);
    }
    return true;
  }

  bool Start() override {
    ++state_->start_count;
    if (!initialized_ || started_ || !state_->start_succeeds) {
      return false;
    }
    started_ = true;
    if (state_->event_during_start.has_value()) {
      state_->EmitSerialized(*state_->event_during_start);
    }
    return true;
  }

  bool AddAudio(const char* audio, int size) override {
    if (!started_ || !audio || size <= 0 || !state_->add_audio_succeeds) {
      return false;
    }
    state_->audio_calls.emplace_back(audio, static_cast<size_t>(size));
    if (state_->event_during_add_audio.has_value()) {
      state_->EmitSerialized(*state_->event_during_add_audio);
    }
    return true;
  }

  bool MarkDone() override {
    if (!started_ || !state_->mark_done_succeeds) {
      return false;
    }
    ++state_->mark_done_count;
    for (const std::string& event : state_->events_during_mark_done) {
      state_->EmitSerialized(event);
    }
    return true;
  }

  bool UpdateRecognitionContext(::RecognitionContext context) override {
    if (!started_ || !state_->context_supported ||
        !state_->context_update_succeeds || !context.recognition_context ||
        context.recognition_context_size < 0) {
      return false;
    }
    ++state_->context_update_count;
    state_->context_calls.emplace_back(
        context.recognition_context,
        static_cast<size_t>(context.recognition_context_size));
    return true;
  }

  void Shutdown() override {
    if (shutdown_) {
      return;
    }
    shutdown_ = true;
    initialized_ = false;
    started_ = false;
    ++state_->shutdown_count;
  }

 private:
  const std::shared_ptr<FakeNativeState> state_;
  bool initialized_ = false;
  bool started_ = false;
  bool shutdown_ = false;
};

SodaNativeClientFactory FakeFactory(std::shared_ptr<FakeNativeState> state) {
  return base::BindRepeating(
      [](std::shared_ptr<FakeNativeState> state,
         const base::FilePath& library_path)
          -> std::unique_ptr<SodaNativeClient> {
        state->loaded_library_path = library_path;
        return std::make_unique<FakeNativeClient>(std::move(state));
      },
      std::move(state));
}

RecognitionBackendOptions Options() {
  RecognitionBackendOptions options;
  options.pcm = {PcmSampleFormat::kS16Le, 16000, 1,
                 PcmChannelLayout::kMono};
  options.primary_language = "en-US";
  options.max_alternatives = 1;
  return options;
}

SodaBackendSelection Selection(const base::FilePath& component_root,
                               uint64_t max_submission_frames = 4) {
  SodaBackendSelection selection;
  selection.component_root = component_root;
  selection.max_submission_frames = max_submission_frames;
  selection.max_native_callback_events = 8;
  selection.max_native_callback_bytes = 64 * 1024;
  return selection;
}

bool CreateSodaInstall(const base::FilePath& root,
                       std::string_view library_version,
                       std::string_view language,
                       std::string_view model_version) {
  const base::FilePath library =
      root.AppendASCII("SODA")
          .AppendASCII(library_version)
          .Append(FILE_PATH_LITERAL("SODAFiles/libsoda.so"));
  const base::FilePath model =
      root.AppendASCII("SODALanguagePacks")
          .AppendASCII(language)
          .AppendASCII(model_version)
          .AppendASCII("SODAModels");
  return base::CreateDirectory(library.DirName()) &&
         base::WriteFile(library, "fake SODA library") &&
         base::CreateDirectory(model);
}

bool CreateGasrInstall(const base::FilePath& root,
                       bool include_multilingual = false) {
  if (!base::WriteFile(root.AppendASCII("libsoda.so"),
                       "fake gasr SODA library") ||
      !base::CreateDirectory(root.AppendASCII("SODAModels"))) {
    return false;
  }
  if (!include_multilingual) {
    return true;
  }
  const base::FilePath multilingual =
      root.AppendASCII("SODAMultilangModels");
  return base::CreateDirectory(multilingual.AppendASCII("ja-JP")) &&
         base::CreateDirectory(multilingual.AppendASCII("es-ES")) &&
         base::CreateDirectory(multilingual.AppendASCII("fr-FR")) &&
         base::CreateDirectory(multilingual.AppendASCII("ko-KR"));
}

BackendAudioFrame AudioFrame(
    SessionFrameIndex first_session_frame,
    uint64_t first_epoch_frame,
    uint64_t frame_count,
    std::shared_ptr<const std::vector<int16_t>> samples,
    size_t first_sample = 0) {
  BackendAudioFrame frame;
  frame.source_epoch = 1;
  frame.first_epoch_frame = first_epoch_frame;
  frame.frame_count = frame_count;
  frame.samples = std::move(samples);
  frame.first_sample = first_sample;
  frame.first_session_frame = first_session_frame;
  return frame;
}

speech::soda::chrome::SodaResponse RecognitionResponse(
    speech::soda::chrome::SodaRecognitionResult::ResultType type,
    std::vector<std::string> hypotheses) {
  speech::soda::chrome::SodaResponse response;
  response.set_soda_type(speech::soda::chrome::SodaResponse::RECOGNITION);
  auto* result = response.mutable_recognition_result();
  result->set_result_type(type);
  for (std::string& hypothesis : hypotheses) {
    result->add_hypothesis(std::move(hypothesis));
  }
  return response;
}

speech::soda::chrome::SodaResponse LanguageResponse(
    std::string language,
    speech::soda::chrome::SodaLangIdEvent::AsrSwitchResult switch_result) {
  speech::soda::chrome::SodaResponse response;
  response.set_soda_type(speech::soda::chrome::SodaResponse::LANGID);
  response.mutable_langid_event()->set_language(std::move(language));
  response.mutable_langid_event()->set_confidence_level(2);
  response.mutable_langid_event()->set_asr_switch_result(switch_result);
  return response;
}

speech::soda::chrome::SodaResponse ControlResponse(
    speech::soda::chrome::SodaResponse::SodaMessageType type) {
  speech::soda::chrome::SodaResponse response;
  response.set_soda_type(type);
  return response;
}

speech::soda::chrome::SodaResponse StopResponse() {
  return ControlResponse(speech::soda::chrome::SodaResponse::STOP);
}

speech::soda::chrome::SodaResponse ShutdownResponse() {
  return ControlResponse(speech::soda::chrome::SodaResponse::SHUTDOWN);
}

bool ConfigTranslationAndResourceDiscoveryAreBackendPrivate() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.2.4", "en-US", "1.0"));
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.10.0", "en-US", "1.9"));
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.10.0", "fr-FR", "2.0"));

  speech::soda::chrome::ExtendedSodaConfigMsg template_config;
  template_config.set_max_buffer_bytes(12345);
  template_config.set_api_key("template-key");
  template_config.set_enable_formatting(true);
  const base::FilePath template_path =
      temp_dir.GetPath().AppendASCII("soda-config.pb");
  TEST_CHECK(base::WriteFile(template_path,
                             template_config.SerializeAsString()));

  auto state = std::make_shared<FakeNativeState>();
  SodaBackendSelection selection = Selection(temp_dir.GetPath());
  selection.config_template_path = template_path;
  selection.api_key = "explicit-key";
  selection.allow_multilingual = true;
  selection.enable_language_identification = true;
  selection.enable_speaker_change_detection = true;
  auto backend = CreateSodaRecognitionBackendForTesting(
      selection, FakeFactory(state));
  auto client = std::make_shared<RecordingClient>();
  RecognitionBackendOptions options = Options();
  options.primary_language = "en-us";
  options.quality = RecognitionQuality::kConversation;
  options.enable_formatting = false;
  options.mask_offensive_words = true;
  options.initial_context.phrases.push_back({"Chromium", 2.5f});

  TEST_CHECK(backend->Start(options, {4, 7}, client).status ==
             BackendStartStatus::kPending);
  TEST_CHECK(state->initialize_count == 1);
  TEST_CHECK(state->start_count == 0);
  TEST_CHECK(client->callbacks.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kReady}));
  TEST_CHECK(client->tokens[0].stream_id == 4);
  TEST_CHECK(client->tokens[0].generation == 7);
  TEST_CHECK(state->start_count == 1);
  TEST_CHECK(state->loaded_library_path ==
             temp_dir.GetPath()
                 .AppendASCII("SODA")
                 .AppendASCII("1.2.4")
                 .Append(FILE_PATH_LITERAL("SODAFiles/libsoda.so")));

  speech::soda::chrome::ExtendedSodaConfigMsg config;
  TEST_CHECK(config.ParseFromString(state->serialized_config));
  TEST_CHECK(config.channel_count() == 1);
  TEST_CHECK(config.sample_rate() == 16000);
  TEST_CHECK(config.max_buffer_bytes() == 12345);
  TEST_CHECK(config.api_key() == "explicit-key");
  TEST_CHECK(config.language_pack_directory() ==
             temp_dir.GetPath()
                 .AppendASCII("SODALanguagePacks")
                 .AppendASCII("en-US")
                 .AppendASCII("1.9")
                 .AppendASCII("SODAModels")
                 .AsUTF8Unsafe());
  TEST_CHECK(config.recognition_mode() ==
             speech::soda::chrome::ExtendedSodaConfigMsg::CAPTION);
  TEST_CHECK(!config.enable_formatting());
  TEST_CHECK(config.mask_offensive_words());
  TEST_CHECK(config.enable_lang_id());
  TEST_CHECK(config.enable_speaker_change_detection());
  TEST_CHECK(!config.simulate_realtime_testonly());
  TEST_CHECK(config.reset_on_final_result());
  TEST_CHECK(config.include_timing_metrics());
  TEST_CHECK(config.has_multilang_config());
  const auto& language_paths =
      config.multilang_config().multilang_language_pack_directory();
  TEST_CHECK(language_paths.find("en-us") != language_paths.end());
  TEST_CHECK(language_paths.find("fr-fr") != language_paths.end());
  TEST_CHECK(config.has_recognition_context());
  TEST_CHECK(config.recognition_context().context_size() == 1);
  const auto& context = config.recognition_context().context(0);
  TEST_CHECK(context.name() == "android-speech-api-generic-phrases");
  TEST_CHECK(context.phrases().phrase_size() == 1);
  TEST_CHECK(context.phrases().phrase(0).phrase() == "Chromium");
  TEST_CHECK(context.phrases().phrase(0).boost() == 2.5f);

  auto missing_state = std::make_shared<FakeNativeState>();
  SodaBackendSelection missing_selection =
      Selection(temp_dir.GetPath().AppendASCII("missing"));
  auto missing = CreateSodaRecognitionBackendForTesting(
      missing_selection, FakeFactory(missing_state));
  TEST_CHECK(missing->Start(Options(), {1, 1}, client).status ==
             BackendStartStatus::kRejected);
  TEST_CHECK(missing_state->initialize_count == 0);
  return true;
}

bool MultilingualDiscoveryUsesDesktopCanonicalLanguageSet() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "fr-FR", "1.0"));
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "cmn-Hans-CN",
                               "1.0"));
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "nb-NO", "1.0"));
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "qaa-x-test",
                               "1.0"));

  auto state = std::make_shared<FakeNativeState>();
  SodaBackendSelection selection = Selection(temp_dir.GetPath());
  selection.allow_multilingual = true;
  auto backend = CreateSodaRecognitionBackendForTesting(
      selection, FakeFactory(state));
  auto client = std::make_shared<RecordingClient>();
  RecognitionBackendOptions options = Options();
  options.primary_language = "EN";
  TEST_CHECK(backend->Start(options, {1, 1}, client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();

  speech::soda::chrome::ExtendedSodaConfigMsg config;
  TEST_CHECK(config.ParseFromString(state->serialized_config));
  TEST_CHECK(config.language_pack_directory().find("en-US") !=
             std::string::npos);
  const auto& paths =
      config.multilang_config().multilang_language_pack_directory();
  TEST_CHECK(paths.find("en-us") != paths.end());
  TEST_CHECK(paths.find("fr-fr") != paths.end());
  TEST_CHECK(paths.find("cmn-hans-cn") != paths.end());
  TEST_CHECK(paths.find("nb-no") == paths.end());
  TEST_CHECK(paths.find("qaa-x-test") == paths.end());

  RecognitionBackendOptions unsupported = Options();
  unsupported.primary_language = "nb-NO";
  auto unsupported_backend = CreateSodaRecognitionBackendForTesting(
      selection, FakeFactory(std::make_shared<FakeNativeState>()));
  TEST_CHECK(unsupported_backend->Start(unsupported, {2, 1}, client).status ==
             BackendStartStatus::kRejected);

  unsupported.primary_language = "cmn-Hans";
  unsupported_backend = CreateSodaRecognitionBackendForTesting(
      selection, FakeFactory(std::make_shared<FakeNativeState>()));
  TEST_CHECK(unsupported_backend->Start(unsupported, {3, 1}, client).status ==
             BackendStartStatus::kRejected);
  return true;
}

bool PcmCreditAndOptionalContextAbiRemainFiniteAndAsynchronous() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));
  auto state = std::make_shared<FakeNativeState>();
  auto backend = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(state));
  auto client = std::make_shared<RecordingClient>();
  TEST_CHECK(backend->Start(Options(), {1, 1}, client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  client->ClearCallbacks();

  auto storage = std::make_shared<const std::vector<int16_t>>(
      std::vector<int16_t>{99, 1, 2, 3, 4, 88});
  BackendAudioFrame first = AudioFrame(0, 0, 4, storage, 1);
  std::weak_ptr<const std::vector<int16_t>> storage_weak = storage;
  TEST_CHECK(backend->SubmitAudio(first).status == AudioSubmitStatus::kAccepted);
  TEST_CHECK(state->audio_calls.size() == 1);
  TEST_CHECK(state->audio_calls[0].size() == 4 * sizeof(int16_t));
  TEST_CHECK(std::memcmp(state->audio_calls[0].data(), storage->data() + 1,
                         state->audio_calls[0].size()) == 0);
  TEST_CHECK(client->callbacks.empty());
  first.samples.reset();
  storage.reset();
  TEST_CHECK(storage_weak.expired());

  auto second_storage = std::make_shared<const std::vector<int16_t>>(
      std::vector<int16_t>{5, 6});
  BackendAudioFrame second = AudioFrame(4, 4, 2, second_storage);
  AudioSubmitResult blocked = backend->SubmitAudio(second);
  TEST_CHECK(blocked.status == AudioSubmitStatus::kBackpressured);
  TEST_CHECK(blocked.required_frames == 2);
  TEST_CHECK(blocked.writable_frames == 0);
  TEST_CHECK(state->audio_calls.size() == 1);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kWritable}));
  TEST_CHECK(client->last_writable_frames == 4);
  client->ClearCallbacks();
  TEST_CHECK(backend->SubmitAudio(second).status == AudioSubmitStatus::kAccepted);

  RecognitionContextUpdate update;
  update.update_id = 9;
  update.context.phrases.push_back({"speech backend", 3.0f});
  TEST_CHECK(backend->UpdateContext(update).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(state->context_calls.size() == 1);
  speech::soda::chrome::RecognitionContext soda_context;
  TEST_CHECK(soda_context.ParseFromString(state->context_calls[0]));
  TEST_CHECK(soda_context.context_size() == 1);
  TEST_CHECK(soda_context.context(0).phrases().phrase(0).phrase() ==
             "speech backend");
  TEST_CHECK(client->callbacks.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks == std::vector<CallbackKind>(
                                      {CallbackKind::kWritable,
                                       CallbackKind::kContext}));
  TEST_CHECK(client->context_results.back().update_id == 9);
  TEST_CHECK(client->context_results.back().status ==
             ContextUpdateStatus::kSubmitted);
  TEST_CHECK(!client->last_capabilities.supports_source_boundaries);
  TEST_CHECK(backend->SourceBoundaryBarrier(
                         {1, 6, SourceBoundaryReason::kReconnect})
                 .status == BackendCommandStatus::kUnsupported);

  auto unsupported_state = std::make_shared<FakeNativeState>();
  unsupported_state->context_supported = false;
  auto unsupported = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(unsupported_state));
  auto unsupported_client = std::make_shared<RecordingClient>();
  RecognitionBackendOptions initial_context_options = Options();
  initial_context_options.initial_context.phrases.push_back({"initial", 1.5f});
  TEST_CHECK(unsupported->Start(initial_context_options, {2, 1},
                                unsupported_client)
                 .status == BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(!unsupported_client->last_capabilities.supports_context_updates);
  TEST_CHECK(unsupported->UpdateContext(update).status ==
             BackendCommandStatus::kUnsupported);
  speech::soda::chrome::ExtendedSodaConfigMsg unsupported_config;
  TEST_CHECK(unsupported_config.ParseFromString(
      unsupported_state->serialized_config));
  TEST_CHECK(unsupported_config.has_recognition_context());
  return true;
}

bool NativeResultsLanguageAndEmptyHypothesesRemainPostedAndOrdered() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "fr-FR", "1.0"));
  auto state = std::make_shared<FakeNativeState>();
  SodaBackendSelection selection = Selection(temp_dir.GetPath(), 16000);
  selection.allow_multilingual = true;
  selection.enable_language_identification = true;
  auto backend = CreateSodaRecognitionBackendForTesting(
      selection, FakeFactory(state));
  auto client = std::make_shared<RecordingClient>();
  TEST_CHECK(backend->Start(Options(), {3, 2}, client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  auto samples = std::make_shared<const std::vector<int16_t>>(16000, 0);
  TEST_CHECK(backend->SubmitAudio(AudioFrame(0, 0, 16000, samples)).status ==
             AudioSubmitStatus::kAccepted);
  base::RunLoop().RunUntilIdle();
  client->ClearCallbacks();

  speech::soda::chrome::SodaResponse partial = RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::PARTIAL,
      {"best partial", "second", "ignored third"});
  auto* timing = partial.mutable_recognition_result()->mutable_timing_metrics();
  timing->set_audio_start_time_usec(0);
  timing->set_event_end_time_usec(500000);

  base::Thread callback_thread("soda-native-callback");
  TEST_CHECK(callback_thread.Start());
  base::WaitableEvent emitted(base::WaitableEvent::ResetPolicy::MANUAL,
                              base::WaitableEvent::InitialState::NOT_SIGNALED);
  TEST_CHECK(callback_thread.task_runner()->PostTask(
      FROM_HERE, base::BindOnce(
                     [](std::shared_ptr<FakeNativeState> state,
                        speech::soda::chrome::SodaResponse response,
                        base::WaitableEvent* emitted) {
                       state->EmitResponse(response);
                       emitted->Signal();
                     },
                     state, partial, &emitted)));
  emitted.Wait();

  speech::soda::chrome::SodaResponse language;
  language.set_soda_type(speech::soda::chrome::SodaResponse::LANGID);
  language.mutable_langid_event()->set_language("fr-FR");
  language.mutable_langid_event()->set_confidence_level(2);
  language.mutable_langid_event()->set_asr_switch_result(
      speech::soda::chrome::SodaLangIdEvent::SWITCH_SUCCEEDED);
  TEST_CHECK(state->EmitResponse(language));
  TEST_CHECK(state->EmitResponse(RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::PARTIAL, {})));
  TEST_CHECK(state->EmitResponse(RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::FINAL, {})));
  TEST_CHECK(client->callbacks.empty());
  base::RunLoop().RunUntilIdle();

  TEST_CHECK(client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kResults,
                                        CallbackKind::kLanguage}));
  TEST_CHECK(client->result_callbacks.size() == 1);
  TEST_CHECK(client->result_callbacks[0].size() == 1);
  const BackendRecognitionResult& result = client->result_callbacks[0][0];
  TEST_CHECK(!result.is_final);
  TEST_CHECK(result.hypotheses.size() == 1);
  TEST_CHECK(result.hypotheses[0].text == "best partial");
  TEST_CHECK(!result.hypotheses[0].confidence.has_value());
  TEST_CHECK(result.audio_start_frame == 0);
  TEST_CHECK(result.audio_end_frame == 8000);
  TEST_CHECK(result.source_ranges.size() == 1);
  TEST_CHECK(result.source_ranges[0].source_epoch == 1);
  TEST_CHECK(result.source_ranges[0].first_epoch_frame == 0);
  TEST_CHECK(result.source_ranges[0].end_epoch_frame == 8000);
  TEST_CHECK(result.source_ranges[0].first_session_frame == 0);
  TEST_CHECK(result.source_ranges[0].end_session_frame == 8000);
  TEST_CHECK(client->languages.size() == 1);
  TEST_CHECK(client->languages[0].language == "fr-FR");
  TEST_CHECK(client->languages[0].application_status ==
             LanguageApplicationStatus::kApplied);
  TEST_CHECK(!client->languages[0].confidence.has_value());
  TEST_CHECK(client->languages[0].confidence_level.has_value());
  TEST_CHECK(*client->languages[0].confidence_level ==
             LanguageConfidenceLevel::kMedium);
  TEST_CHECK(client->no_matches.empty());
  return true;
}

bool EndOfAudioAndNativeTerminalEventsRemainDistinct() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));

  auto drained_state = std::make_shared<FakeNativeState>();
  auto drained = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(drained_state));
  auto drained_client = std::make_shared<RecordingClient>();
  TEST_CHECK(drained->Start(Options(), {1, 1}, drained_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  drained_client->ClearCallbacks();
  TEST_CHECK(drained->EndOfAudio().status == EndOfAudioStatus::kAccepted);
  TEST_CHECK(drained_state->mark_done_count == 1);
  TEST_CHECK(drained_client->callbacks.empty());
  TEST_CHECK(drained_state->EmitResponse(RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::FINAL, {"final"})));
  TEST_CHECK(drained_state->EmitResponse(StopResponse()));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(drained_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kResults,
                                        CallbackKind::kStopped}));
  TEST_CHECK(drained_client->result_callbacks.back()[0].is_final);
  TEST_CHECK(drained_client->stops.back().reason ==
             BackendStopReason::kEndOfAudio);
  TEST_CHECK(drained_client->stops.back().endpoint_reason ==
             BackendEndpointReason::kExplicitEndOfAudio);
  TEST_CHECK(drained_state->shutdown_count == 1);

  auto unexpected_state = std::make_shared<FakeNativeState>();
  auto unexpected = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(unexpected_state));
  auto unexpected_client = std::make_shared<RecordingClient>();
  TEST_CHECK(unexpected->Start(Options(), {2, 1}, unexpected_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  unexpected_client->ClearCallbacks();
  TEST_CHECK(unexpected_state->EmitResponse(StopResponse()));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(unexpected_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kStopped}));
  TEST_CHECK(unexpected_client->stops.back().reason ==
             BackendStopReason::kStreamTerminal);
  TEST_CHECK(unexpected_client->stops.back().endpoint_reason ==
             BackendEndpointReason::kNone);

  auto shutdown_state = std::make_shared<FakeNativeState>();
  auto shutdown = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(shutdown_state));
  auto shutdown_client = std::make_shared<RecordingClient>();
  TEST_CHECK(shutdown->Start(Options(), {3, 1}, shutdown_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  shutdown_client->ClearCallbacks();
  TEST_CHECK(shutdown_state->EmitResponse(ShutdownResponse()));
  TEST_CHECK(shutdown_state->EmitResponse(ControlResponse(
      speech::soda::chrome::SodaResponse::UNKNOWN)));
  TEST_CHECK(shutdown_state->EmitResponse(ControlResponse(
      speech::soda::chrome::SodaResponse::ENDPOINT)));
  TEST_CHECK(shutdown_state->EmitResponse(ControlResponse(
      speech::soda::chrome::SodaResponse::AUDIO_LEVEL)));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(shutdown_client->callbacks.empty());
  shutdown->Abort();
  return true;
}

bool StartupCallbacksAreQueuedAndOverflowRemainsBounded() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));

  auto startup_state = std::make_shared<FakeNativeState>();
  startup_state->event_during_initialize =
      ControlResponse(speech::soda::chrome::SodaResponse::START)
          .SerializeAsString();
  auto startup = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(startup_state));
  auto startup_client = std::make_shared<RecordingClient>();
  TEST_CHECK(startup->Start(Options(), {1, 1}, startup_client).status ==
             BackendStartStatus::kPending);
  TEST_CHECK(startup_client->callbacks.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(startup_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kReady}));

  auto early_result_state = std::make_shared<FakeNativeState>();
  early_result_state->event_during_initialize =
      RecognitionResponse(speech::soda::chrome::SodaRecognitionResult::PARTIAL,
                          {"too early"})
          .SerializeAsString();
  auto early_result = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(early_result_state));
  auto early_result_client = std::make_shared<RecordingClient>();
  TEST_CHECK(early_result->Start(Options(), {5, 1}, early_result_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(early_result_state->start_count == 1);
  TEST_CHECK(early_result_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kReady,
                                        CallbackKind::kResults}));

  auto early_language_state = std::make_shared<FakeNativeState>();
  early_language_state->event_during_initialize =
      LanguageResponse(
          "fr-FR",
          speech::soda::chrome::SodaLangIdEvent::SWITCH_SUCCEEDED)
          .SerializeAsString();
  SodaBackendSelection early_language_selection = Selection(temp_dir.GetPath());
  early_language_selection.enable_language_identification = true;
  auto early_language = CreateSodaRecognitionBackendForTesting(
      early_language_selection, FakeFactory(early_language_state));
  auto early_language_client = std::make_shared<RecordingClient>();
  TEST_CHECK(early_language->Start(Options(), {6, 1}, early_language_client)
                 .status == BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(early_language_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kReady,
                                        CallbackKind::kLanguage}));

  auto early_stop_state = std::make_shared<FakeNativeState>();
  early_stop_state->event_during_start = StopResponse().SerializeAsString();
  auto early_stop = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(early_stop_state));
  auto early_stop_client = std::make_shared<RecordingClient>();
  TEST_CHECK(early_stop->Start(Options(), {7, 1}, early_stop_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(early_stop_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kReady,
                                        CallbackKind::kStopped}));

  auto malformed_start_state = std::make_shared<FakeNativeState>();
  malformed_start_state->malformed_during_initialize = true;
  auto malformed_start = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(malformed_start_state));
  auto malformed_start_client = std::make_shared<RecordingClient>();
  TEST_CHECK(malformed_start->Start(Options(), {2, 1}, malformed_start_client)
                 .status == BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(malformed_start_state->start_count == 1);
  TEST_CHECK(malformed_start_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kReady}));

  auto malformed_state = std::make_shared<FakeNativeState>();
  auto malformed = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(malformed_state));
  auto malformed_client = std::make_shared<RecordingClient>();
  TEST_CHECK(malformed->Start(Options(), {3, 1}, malformed_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  malformed_client->ClearCallbacks();
  TEST_CHECK(malformed_state->EmitMalformed(nullptr, -1));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(malformed_client->callbacks.empty());

  auto ignored_state = std::make_shared<FakeNativeState>();
  SodaBackendSelection ignored_selection = Selection(temp_dir.GetPath());
  ignored_selection.max_native_callback_events = 1;
  auto ignored = CreateSodaRecognitionBackendForTesting(
      ignored_selection, FakeFactory(ignored_state));
  auto ignored_client = std::make_shared<RecordingClient>();
  TEST_CHECK(ignored->Start(Options(), {8, 1}, ignored_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  ignored_client->ClearCallbacks();
  for (size_t index = 0; index < 256; ++index) {
    TEST_CHECK(ignored_state->EmitResponse(ControlResponse(
        speech::soda::chrome::SodaResponse::AUDIO_LEVEL)));
    TEST_CHECK(ignored_state->EmitResponse(
        ControlResponse(speech::soda::chrome::SodaResponse::ENDPOINT)));
  }
  TEST_CHECK(ignored_state->EmitResponse(RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::PARTIAL, {"projected"})));
  TEST_CHECK(ignored_client->callbacks.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(ignored_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kResults}));
  TEST_CHECK(ignored_client->result_callbacks.back()[0]
                 .hypotheses[0]
                 .text == "projected");

  auto overflow_state = std::make_shared<FakeNativeState>();
  SodaBackendSelection overflow_selection = Selection(temp_dir.GetPath());
  overflow_selection.max_native_callback_events = 1;
  auto overflow = CreateSodaRecognitionBackendForTesting(
      overflow_selection, FakeFactory(overflow_state));
  auto overflow_client = std::make_shared<RecordingClient>();
  TEST_CHECK(overflow->Start(Options(), {4, 1}, overflow_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  overflow_client->ClearCallbacks();
  const speech::soda::chrome::SodaResponse first = RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::PARTIAL, {"one"});
  const speech::soda::chrome::SodaResponse second = RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::PARTIAL, {"two"});
  TEST_CHECK(overflow_state->EmitResponse(first));
  TEST_CHECK(overflow_state->EmitResponse(second));
  TEST_CHECK(overflow_client->callbacks.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(overflow_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kResults,
                                        CallbackKind::kError}));
  TEST_CHECK(overflow_client->errors.back().code ==
             ErrorCode::kBackendCallbackOverflow);
  return true;
}

bool LongZeroPcmIsSubmittedWithoutWallClockDropping() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));

  constexpr uint64_t kFrames = 160001;
  auto state = std::make_shared<FakeNativeState>();
  auto backend = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath(), kFrames), FakeFactory(state));
  auto client = std::make_shared<RecordingClient>();
  TEST_CHECK(backend->Start(Options(), {1, 1}, client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  auto silence = std::make_shared<const std::vector<int16_t>>(kFrames, 0);
  TEST_CHECK(backend->SubmitAudio(AudioFrame(0, 0, kFrames, silence)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(state->audio_calls.size() == 1);
  TEST_CHECK(state->audio_calls[0].size() == kFrames * sizeof(int16_t));
  backend->Abort();
  return true;
}

bool UnsupportedOptionsAndContextBoundsFailBeforeNativeStartup() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));
  auto client = std::make_shared<RecordingClient>();

  auto pcm_state = std::make_shared<FakeNativeState>();
  auto pcm_backend = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(pcm_state));
  RecognitionBackendOptions stereo = Options();
  stereo.pcm = {PcmSampleFormat::kS16Le, 16000, 2,
                PcmChannelLayout::kStereo};
  TEST_CHECK(pcm_backend->Start(stereo, {1, 1}, client).status ==
             BackendStartStatus::kUnsupported);
  TEST_CHECK(pcm_state->initialize_count == 0);

  auto alternatives_state = std::make_shared<FakeNativeState>();
  auto alternatives_backend = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(alternatives_state));
  RecognitionBackendOptions alternatives = Options();
  alternatives.max_alternatives = std::numeric_limits<uint32_t>::max();
  TEST_CHECK(alternatives_backend->Start(alternatives, {2, 1}, client).status ==
             BackendStartStatus::kUnsupported);
  TEST_CHECK(alternatives_state->initialize_count == 0);

  auto phrase_count_state = std::make_shared<FakeNativeState>();
  auto phrase_count_backend = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(phrase_count_state));
  RecognitionBackendOptions too_many_phrases = Options();
  for (size_t index = 0; index < 1025; ++index) {
    too_many_phrases.initial_context.phrases.push_back({"phrase", 1.0f});
  }
  TEST_CHECK(phrase_count_backend
                 ->Start(too_many_phrases, {3, 1}, client)
                 .status == BackendStartStatus::kUnsupported);
  TEST_CHECK(phrase_count_state->initialize_count == 0);

  auto context_bytes_state = std::make_shared<FakeNativeState>();
  auto context_bytes_backend = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(context_bytes_state));
  RecognitionBackendOptions large_context = Options();
  large_context.initial_context.phrases.push_back(
      {std::string(64 * 1024 + 1, 'x'), 1.0f});
  TEST_CHECK(context_bytes_backend->Start(large_context, {4, 1}, client).status ==
             BackendStartStatus::kUnsupported);
  TEST_CHECK(context_bytes_state->initialize_count == 0);
  return true;
}

bool OptionalTimingAndEndpointMetadataDoNotTerminateResults() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));

  auto timing_state = std::make_shared<FakeNativeState>();
  auto timing_backend = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath(), 8), FakeFactory(timing_state));
  auto timing_client = std::make_shared<RecordingClient>();
  TEST_CHECK(timing_backend->Start(Options(), {1, 1}, timing_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  auto samples = std::make_shared<const std::vector<int16_t>>(8, 0);
  TEST_CHECK(timing_backend->SubmitAudio(AudioFrame(0, 0, 8, samples)).status ==
             AudioSubmitStatus::kAccepted);
  base::RunLoop().RunUntilIdle();
  timing_client->ClearCallbacks();
  speech::soda::chrome::SodaResponse incomplete = RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::PARTIAL, {"partial"});
  incomplete.mutable_recognition_result()
      ->mutable_timing_metrics()
      ->set_audio_start_time_usec(0);
  TEST_CHECK(timing_state->EmitResponse(incomplete));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(timing_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kResults}));
  TEST_CHECK(timing_client->result_callbacks.size() == 1);
  TEST_CHECK(!timing_client->result_callbacks[0][0].audio_start_frame);
  TEST_CHECK(!timing_client->result_callbacks[0][0].audio_end_frame);

  auto endpoint_state = std::make_shared<FakeNativeState>();
  auto endpoint_backend = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(endpoint_state));
  auto endpoint_client = std::make_shared<RecordingClient>();
  TEST_CHECK(endpoint_backend->Start(Options(), {2, 1}, endpoint_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  endpoint_client->ClearCallbacks();
  speech::soda::chrome::SodaResponse endpoint_error = RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::FINAL, {"final"});
  endpoint_error.mutable_recognition_result()->set_endpoint_reason(
      speech::soda::chrome::SodaRecognitionResult::ENDPOINT_ASR_ERROR);
  TEST_CHECK(endpoint_state->EmitResponse(endpoint_error));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(endpoint_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kResults}));
  TEST_CHECK(endpoint_client->result_callbacks.back()[0].is_final);

  auto text_state = std::make_shared<FakeNativeState>();
  auto text_backend = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(text_state));
  auto text_client = std::make_shared<RecordingClient>();
  TEST_CHECK(text_backend->Start(Options(), {3, 1}, text_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  text_client->ClearCallbacks();
  TEST_CHECK(text_state->EmitResponse(RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::PARTIAL,
      {std::string("\xC3\x28", 2)})));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(text_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kError}));
  TEST_CHECK(text_client->errors.back().code ==
             ErrorCode::kBackendTextEncoding);
  return true;
}

bool LanguageSwitchesAndContextFailuresMapExactly() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "es-ES", "1.0"));
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "fr-FR", "1.0"));
  auto state = std::make_shared<FakeNativeState>();
  SodaBackendSelection selection = Selection(temp_dir.GetPath());
  selection.allow_multilingual = true;
  selection.enable_language_identification = true;
  auto backend = CreateSodaRecognitionBackendForTesting(
      selection, FakeFactory(state));
  auto client = std::make_shared<RecordingClient>();
  TEST_CHECK(backend->Start(Options(), {1, 1}, client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  client->ClearCallbacks();

  TEST_CHECK(state->EmitResponse(LanguageResponse(
      "en-US", speech::soda::chrome::SodaLangIdEvent::DEFAULT_NO_SWITCH)));
  TEST_CHECK(state->EmitResponse(LanguageResponse(
      "fr-FR", speech::soda::chrome::SodaLangIdEvent::SWITCH_SUCCEEDED)));
  TEST_CHECK(state->EmitResponse(LanguageResponse(
      "de-DE", speech::soda::chrome::SodaLangIdEvent::SWITCH_FAILED)));
  TEST_CHECK(state->EmitResponse(LanguageResponse(
      "es-ES", speech::soda::chrome::SodaLangIdEvent::SWITCH_SKIPPED_NO_LP)));
  TEST_CHECK(state->EmitResponse(LanguageResponse(
      "es-US", speech::soda::chrome::SodaLangIdEvent::SWITCH_SUCCEEDED)));
  TEST_CHECK(state->EmitResponse(RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::PARTIAL,
      {"after foreign switch"})));
  TEST_CHECK(state->EmitResponse(LanguageResponse(
      "sk-SK", speech::soda::chrome::SodaLangIdEvent::SWITCH_SUCCEEDED)));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->languages.size() == 6);
  TEST_CHECK(client->languages[0].application_status ==
             LanguageApplicationStatus::kNotRequested);
  TEST_CHECK(client->languages[1].application_status ==
             LanguageApplicationStatus::kApplied);
  TEST_CHECK(client->languages[2].application_status ==
             LanguageApplicationStatus::kRejected);
  TEST_CHECK(client->languages[3].application_status ==
             LanguageApplicationStatus::kUnavailable);
  TEST_CHECK(client->languages[4].language == "es-US");
  TEST_CHECK(client->languages[4].application_status ==
             LanguageApplicationStatus::kApplied);
  TEST_CHECK(client->result_callbacks.size() == 1);
  TEST_CHECK(client->result_callbacks[0][0].hypotheses[0].text ==
             "after foreign switch");
  TEST_CHECK(client->languages[5].language == "sk-SK");
  TEST_CHECK(client->languages[5].application_status ==
             LanguageApplicationStatus::kUnavailable);

  RecognitionContextUpdate first_update;
  first_update.update_id = 1;
  first_update.context.phrases.push_back({"first", 1.0f});
  RecognitionContextUpdate second_update;
  second_update.update_id = 2;
  second_update.context.phrases.push_back({"second", 2.0f});
  TEST_CHECK(backend->UpdateContext(first_update).status ==
             BackendCommandStatus::kAccepted);
  TEST_CHECK(backend->UpdateContext(second_update).status ==
             BackendCommandStatus::kProtocolError);
  TEST_CHECK(state->context_update_count == 1);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->context_results.back().update_id == 1);
  state->context_update_succeeds = false;
  TEST_CHECK(backend->UpdateContext(second_update).status ==
             BackendCommandStatus::kClosed);
  TEST_CHECK(state->shutdown_count == 1);
  return true;
}

bool SynchronousNativeCallbacksAndByteOverflowRemainPosted() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));

  auto state = std::make_shared<FakeNativeState>();
  state->event_during_add_audio =
      RecognitionResponse(speech::soda::chrome::SodaRecognitionResult::PARTIAL,
                          {"during audio"})
          .SerializeAsString();
  state->events_during_mark_done.push_back(
      RecognitionResponse(speech::soda::chrome::SodaRecognitionResult::FINAL,
                          {"final"})
          .SerializeAsString());
  state->events_during_mark_done.push_back(StopResponse().SerializeAsString());
  auto backend = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(state));
  auto client = std::make_shared<RecordingClient>();
  TEST_CHECK(backend->Start(Options(), {1, 1}, client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  client->ClearCallbacks();
  auto samples = std::make_shared<const std::vector<int16_t>>(
      std::vector<int16_t>{1, 2});
  TEST_CHECK(backend->SubmitAudio(AudioFrame(0, 0, 2, samples)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(client->callbacks.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kResults,
                                        CallbackKind::kWritable}));
  client->ClearCallbacks();
  TEST_CHECK(backend->EndOfAudio().status == EndOfAudioStatus::kAccepted);
  TEST_CHECK(client->callbacks.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kResults,
                                        CallbackKind::kStopped}));

  auto overflow_state = std::make_shared<FakeNativeState>();
  SodaBackendSelection overflow_selection = Selection(temp_dir.GetPath());
  overflow_selection.max_native_callback_bytes = 64;
  auto overflow = CreateSodaRecognitionBackendForTesting(
      overflow_selection, FakeFactory(overflow_state));
  auto overflow_client = std::make_shared<RecordingClient>();
  TEST_CHECK(overflow->Start(Options(), {2, 1}, overflow_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  overflow_client->ClearCallbacks();
  TEST_CHECK(overflow_state->EmitResponse(RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::PARTIAL,
      {std::string(1024, 'x')})));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(overflow_client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kError}));
  TEST_CHECK(overflow_client->errors.back().code ==
             ErrorCode::kBackendCallbackOverflow);
  return true;
}

bool ClientCallbacksMayDestroyBackendWithoutReentrancy() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));

  auto ready_state = std::make_shared<FakeNativeState>();
  auto ready_client = std::make_shared<RecordingClient>();
  std::unique_ptr<RecognitionBackend> ready_backend =
      CreateSodaRecognitionBackendForTesting(Selection(temp_dir.GetPath()),
                                             FakeFactory(ready_state));
  ready_client->ready_hook = base::BindRepeating(
      [](std::unique_ptr<RecognitionBackend>* backend) { backend->reset(); },
      base::Unretained(&ready_backend));
  TEST_CHECK(ready_backend->Start(Options(), {1, 1}, ready_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(!ready_backend);
  TEST_CHECK(ready_state->shutdown_count == 1);

  auto result_state = std::make_shared<FakeNativeState>();
  auto result_client = std::make_shared<RecordingClient>();
  std::unique_ptr<RecognitionBackend> result_backend =
      CreateSodaRecognitionBackendForTesting(Selection(temp_dir.GetPath()),
                                             FakeFactory(result_state));
  TEST_CHECK(result_backend->Start(Options(), {2, 1}, result_client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  result_client->ClearCallbacks();
  result_client->results_hook = base::BindRepeating(
      [](std::unique_ptr<RecognitionBackend>* backend) { backend->reset(); },
      base::Unretained(&result_backend));
  TEST_CHECK(result_state->EmitResponse(RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::PARTIAL, {"destroy"})));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(!result_backend);
  TEST_CHECK(result_state->shutdown_count == 1);
  return true;
}

bool AbortAndDestructionInvalidateNativeRegistryOwnership() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));
  auto state = std::make_shared<FakeNativeState>();
  auto client = std::make_shared<RecordingClient>();
  auto backend = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(state));
  TEST_CHECK(backend->Start(Options(), {8, 1}, client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  client->ClearCallbacks();

  const speech::soda::chrome::SodaResponse late = RecognitionResponse(
      speech::soda::chrome::SodaRecognitionResult::PARTIAL, {"late"});
  TEST_CHECK(state->EmitResponse(late));
  backend->Abort();
  TEST_CHECK(state->shutdown_count == 1);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks.empty());
  TEST_CHECK(state->EmitResponse(late));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks.empty());
  backend.reset();
  TEST_CHECK(state->shutdown_count == 1);
  TEST_CHECK(state->EmitResponse(late));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks.empty());
  return true;
}

bool LocalStateReadyPathsOverrideDirectoryFallback() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.9", "en-US", "1.9"));
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.10", "en-US", "1.10"));
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.10", "fr-FR", "2.0"));

  const base::FilePath library =
      temp_dir.GetPath()
          .AppendASCII("SODA/1.10/SODAFiles/libsoda.so");
  const base::FilePath english =
      temp_dir.GetPath()
          .AppendASCII("SODALanguagePacks/en-US/1.10/SODAModels");
  const base::FilePath french =
      temp_dir.GetPath()
          .AppendASCII("SODALanguagePacks/fr-FR/2.0/SODAModels");
  std::string local_state =
      "{\"accessibility\":{\"captions\":{";
  local_state += "\"soda_binary_path\":\"" + library.AsUTF8Unsafe() + "\",";
  local_state += "\"soda_en_us_config_path\":\"" +
                 english.AsUTF8Unsafe() + "\",";
  local_state += "\"soda_fr_fr_config_path\":\"" +
                 french.AsUTF8Unsafe() + "\",";
  local_state +=
      "\"soda_registered_language_packs\":[\"en-US\",\"fr-FR\"]}}}";
  TEST_CHECK(base::WriteFile(temp_dir.GetPath().AppendASCII("Local State"),
                             local_state));

  auto state = std::make_shared<FakeNativeState>();
  auto backend = CreateSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), FakeFactory(state));
  auto client = std::make_shared<RecordingClient>();
  RecognitionBackendOptions options = Options();
  options.primary_language = "en-GB";
  TEST_CHECK(backend->Start(options, {1, 1}, client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(state->loaded_library_path == library);
  speech::soda::chrome::ExtendedSodaConfigMsg config;
  TEST_CHECK(config.ParseFromString(state->serialized_config));
  TEST_CHECK(config.language_pack_directory() == english.AsUTF8Unsafe());
  const auto& paths =
      config.multilang_config().multilang_language_pack_directory();
  TEST_CHECK(paths.at("en-us") == english.AsUTF8Unsafe());
  TEST_CHECK(paths.at("fr-fr") == french.AsUTF8Unsafe());

  base::ScopedTempDir malformed_dir;
  TEST_CHECK(malformed_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(malformed_dir.GetPath(), "9", "en-US", "9"));
  TEST_CHECK(base::WriteFile(malformed_dir.GetPath().AppendASCII("Local State"),
                             "not json"));
  auto malformed_state = std::make_shared<FakeNativeState>();
  auto malformed = CreateSodaRecognitionBackendForTesting(
      Selection(malformed_dir.GetPath()), FakeFactory(malformed_state));
  TEST_CHECK(malformed->Start(Options(), {2, 1}, client).status ==
             BackendStartStatus::kRejected);
  TEST_CHECK(malformed_state->initialize_count == 0);
  return true;
}

bool GasrFlatRootUsesPythonCompatibleConfig() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateGasrInstall(temp_dir.GetPath()));

  SodaBackendSelection selection = Selection(temp_dir.GetPath());
  selection.runtime = SodaRuntimeKind::kGasrChromeOs;
  selection.api_key = "dummy_api_key";
  selection.allow_multilingual = false;
  auto state = std::make_shared<FakeNativeState>();
  auto backend = CreateSodaRecognitionBackendForTesting(
      selection, FakeFactory(state));
  auto client = std::make_shared<RecordingClient>();
  RecognitionBackendOptions options = Options();
  options.quality = RecognitionQuality::kConversation;
  options.enable_formatting = false;
  options.mask_offensive_words = true;
  TEST_CHECK(backend->Start(options, {9, 1}, client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(state->loaded_library_path ==
             temp_dir.GetPath().AppendASCII("libsoda.so"));

  speech::soda::chrome::ExtendedSodaConfigMsg config;
  TEST_CHECK(config.ParseFromString(state->serialized_config));
  TEST_CHECK(config.channel_count() == 1);
  TEST_CHECK(config.sample_rate() == 16000);
  TEST_CHECK(config.api_key() == "dummy_api_key");
  TEST_CHECK(config.language_pack_directory() ==
             temp_dir.GetPath().AppendASCII("SODAModels").AsUTF8Unsafe());
  TEST_CHECK(config.recognition_mode() ==
             speech::soda::chrome::ExtendedSodaConfigMsg::IME);
  TEST_CHECK(!config.has_recognition_mode());
  TEST_CHECK(!config.has_simulate_realtime_testonly());
  TEST_CHECK(!config.has_enable_lang_id());
  TEST_CHECK(!config.has_enable_formatting());
  TEST_CHECK(!config.has_enable_speaker_change_detection());
  TEST_CHECK(!config.has_mask_offensive_words());
  TEST_CHECK(!config.has_multilang_config());
  TEST_CHECK(!config.has_recognition_context());

  TEST_CHECK(state->EmitResponse(ShutdownResponse()));
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->errors.size() == 1);
  TEST_CHECK(client->errors[0].code == ErrorCode::kBackendDisconnected);
  TEST_CHECK(state->shutdown_count == 1);

  auto rate_state = std::make_shared<FakeNativeState>();
  auto rate_backend = CreateSodaRecognitionBackendForTesting(
      selection, FakeFactory(rate_state));
  RecognitionBackendOptions rate_options = Options();
  rate_options.pcm.sample_rate_hz = 48000;
  TEST_CHECK(rate_backend->Start(rate_options, {10, 1}, client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  speech::soda::chrome::ExtendedSodaConfigMsg rate_config;
  TEST_CHECK(rate_config.ParseFromString(rate_state->serialized_config));
  TEST_CHECK(rate_config.sample_rate() == 48000);

  selection.config_template_path = temp_dir.GetPath().AppendASCII("config.pb");
  TypeValidationResult template_result =
      PreflightSodaRecognitionBackendForTesting(
          selection, "en-US", FakeFactory(rate_state));
  TEST_CHECK(!template_result.ok());
  return true;
}

bool GasrMultilingualConfigEnablesIdentificationAndRewind() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateGasrInstall(temp_dir.GetPath(), true));

  SodaBackendSelection selection = Selection(temp_dir.GetPath());
  selection.runtime = SodaRuntimeKind::kGasrChromeOs;
  selection.api_key = "dummy_api_key";
  selection.allow_multilingual = true;
  selection.enable_language_identification = true;
  auto state = std::make_shared<FakeNativeState>();
  auto backend = CreateSodaRecognitionBackendForTesting(
      selection, FakeFactory(state));
  auto client = std::make_shared<RecordingClient>();
  TEST_CHECK(backend->Start(Options(), {13, 1}, client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();

  speech::soda::chrome::ExtendedSodaConfigMsg config;
  TEST_CHECK(config.ParseFromString(state->serialized_config));
  TEST_CHECK(config.enable_lang_id());
  TEST_CHECK(config.has_multilang_config());
  TEST_CHECK(config.multilang_config().rewind_when_switching_language());
  const auto& paths =
      config.multilang_config().multilang_language_pack_directory();
  TEST_CHECK(paths.size() == 5);
  TEST_CHECK(paths.at("en-us") ==
             temp_dir.GetPath().AppendASCII("SODAModels").AsUTF8Unsafe());
  TEST_CHECK(paths.at("ja-jp") ==
             temp_dir.GetPath()
                 .AppendASCII("SODAMultilangModels")
                 .AppendASCII("ja-JP")
                 .AsUTF8Unsafe());
  TEST_CHECK(paths.at("es-es") ==
             temp_dir.GetPath()
                 .AppendASCII("SODAMultilangModels")
                 .AppendASCII("es-ES")
                 .AsUTF8Unsafe());
  TEST_CHECK(paths.at("fr-fr") ==
             temp_dir.GetPath()
                 .AppendASCII("SODAMultilangModels")
                 .AppendASCII("fr-FR")
                 .AsUTF8Unsafe());
  TEST_CHECK(paths.at("ko-kr") ==
             temp_dir.GetPath()
                 .AppendASCII("SODAMultilangModels")
                 .AppendASCII("ko-KR")
                 .AsUTF8Unsafe());

  TEST_CHECK(base::DeletePathRecursively(
      temp_dir.GetPath()
          .AppendASCII("SODAMultilangModels")
          .AppendASCII("ko-KR")));
  auto missing_state = std::make_shared<FakeNativeState>();
  TypeValidationResult missing = PreflightSodaRecognitionBackendForTesting(
      selection, "en-US", FakeFactory(missing_state));
  TEST_CHECK(!missing.ok());
  TEST_CHECK(missing_state->loaded_library_path.empty());
  return true;
}

bool ZeroSubmissionCreditDelayRemainsPostedAndBounded() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateGasrInstall(temp_dir.GetPath()));

  SodaBackendSelection selection = Selection(temp_dir.GetPath());
  selection.runtime = SodaRuntimeKind::kGasrChromeOs;
  selection.allow_multilingual = false;
  selection.submission_credit_delay = base::TimeDelta();
  auto state = std::make_shared<FakeNativeState>();
  auto backend = CreateSodaRecognitionBackendForTesting(
      selection, FakeFactory(state));
  auto client = std::make_shared<RecordingClient>();
  TEST_CHECK(backend->Start(Options(), {11, 1}, client).status ==
             BackendStartStatus::kPending);
  base::RunLoop().RunUntilIdle();
  client->ClearCallbacks();

  auto first_samples = std::make_shared<const std::vector<int16_t>>(
      std::vector<int16_t>{1, 2, 3, 4});
  TEST_CHECK(backend->SubmitAudio(AudioFrame(0, 0, 4, first_samples)).status ==
             AudioSubmitStatus::kAccepted);
  auto second_samples = std::make_shared<const std::vector<int16_t>>(
      std::vector<int16_t>{5});
  AudioSubmitResult blocked =
      backend->SubmitAudio(AudioFrame(4, 4, 1, second_samples));
  TEST_CHECK(blocked.status == AudioSubmitStatus::kBackpressured);
  TEST_CHECK(client->callbacks.empty());
  base::RunLoop().RunUntilIdle();
  TEST_CHECK(client->callbacks ==
             std::vector<CallbackKind>({CallbackKind::kWritable}));
  TEST_CHECK(client->last_writable_frames == 4);
  TEST_CHECK(backend->SubmitAudio(AudioFrame(4, 4, 1, second_samples)).status ==
             AudioSubmitStatus::kAccepted);
  TEST_CHECK(state->audio_calls.size() == 2);

  selection.submission_credit_delay = base::Milliseconds(-1);
  auto invalid = CreateSodaRecognitionBackendForTesting(
      selection, FakeFactory(std::make_shared<FakeNativeState>()));
  TEST_CHECK(invalid->Start(Options(), {12, 1}, client).status ==
             BackendStartStatus::kRejected);
  return true;
}

bool PreflightLoadsAbiWithoutStartingRecognition() {
  base::ScopedTempDir temp_dir;
  TEST_CHECK(temp_dir.CreateUniqueTempDir());
  TEST_CHECK(CreateSodaInstall(temp_dir.GetPath(), "1.0", "en-US", "1.0"));

  auto state = std::make_shared<FakeNativeState>();
  TypeValidationResult valid = PreflightSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), "en-US", FakeFactory(state));
  TEST_CHECK(valid.ok());
  TEST_CHECK(!state->loaded_library_path.empty());
  TEST_CHECK(state->initialize_count == 0);
  TEST_CHECK(state->start_count == 0);
  TEST_CHECK(state->callback == nullptr);

  state = std::make_shared<FakeNativeState>();
  state->loaded = false;
  TypeValidationResult unloaded = PreflightSodaRecognitionBackendForTesting(
      Selection(temp_dir.GetPath()), "en-US", FakeFactory(state));
  TEST_CHECK(!unloaded.ok());
  TEST_CHECK(state->initialize_count == 0);
  TEST_CHECK(state->start_count == 0);
  TEST_CHECK(state->callback == nullptr);

  base::ScopedTempDir missing_dir;
  TEST_CHECK(missing_dir.CreateUniqueTempDir());
  state = std::make_shared<FakeNativeState>();
  TypeValidationResult missing = PreflightSodaRecognitionBackendForTesting(
      Selection(missing_dir.GetPath()), "en-US", FakeFactory(state));
  TEST_CHECK(!missing.ok());
  TEST_CHECK(state->loaded_library_path.empty());
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"PreflightLoadsAbiWithoutStartingRecognition",
       &PreflightLoadsAbiWithoutStartingRecognition},
      {"LocalStateReadyPathsOverrideDirectoryFallback",
       &LocalStateReadyPathsOverrideDirectoryFallback},
      {"GasrFlatRootUsesPythonCompatibleConfig",
       &GasrFlatRootUsesPythonCompatibleConfig},
      {"GasrMultilingualConfigEnablesIdentificationAndRewind",
       &GasrMultilingualConfigEnablesIdentificationAndRewind},
      {"ZeroSubmissionCreditDelayRemainsPostedAndBounded",
       &ZeroSubmissionCreditDelayRemainsPostedAndBounded},
      {"ConfigTranslationAndResourceDiscoveryAreBackendPrivate",
       &ConfigTranslationAndResourceDiscoveryAreBackendPrivate},
      {"MultilingualDiscoveryUsesDesktopCanonicalLanguageSet",
       &MultilingualDiscoveryUsesDesktopCanonicalLanguageSet},
      {"PcmCreditAndOptionalContextAbiRemainFiniteAndAsynchronous",
       &PcmCreditAndOptionalContextAbiRemainFiniteAndAsynchronous},
      {"NativeResultsLanguageAndEmptyHypothesesRemainPostedAndOrdered",
       &NativeResultsLanguageAndEmptyHypothesesRemainPostedAndOrdered},
      {"EndOfAudioAndNativeTerminalEventsRemainDistinct",
       &EndOfAudioAndNativeTerminalEventsRemainDistinct},
      {"StartupCallbacksAreQueuedAndOverflowRemainsBounded",
       &StartupCallbacksAreQueuedAndOverflowRemainsBounded},
      {"LongZeroPcmIsSubmittedWithoutWallClockDropping",
       &LongZeroPcmIsSubmittedWithoutWallClockDropping},
      {"UnsupportedOptionsAndContextBoundsFailBeforeNativeStartup",
       &UnsupportedOptionsAndContextBoundsFailBeforeNativeStartup},
      {"OptionalTimingAndEndpointMetadataDoNotTerminateResults",
       &OptionalTimingAndEndpointMetadataDoNotTerminateResults},
      {"LanguageSwitchesAndContextFailuresMapExactly",
       &LanguageSwitchesAndContextFailuresMapExactly},
      {"SynchronousNativeCallbacksAndByteOverflowRemainPosted",
       &SynchronousNativeCallbacksAndByteOverflowRemainPosted},
      {"ClientCallbacksMayDestroyBackendWithoutReentrancy",
       &ClientCallbacksMayDestroyBackendWithoutReentrancy},
      {"AbortAndDestructionInvalidateNativeRegistryOwnership",
       &AbortAndDestructionInvalidateNativeRegistryOwnership},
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
              << " SODA recognition backend tests." << std::endl;
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace
}  // namespace speech_harness

int main() {
  base::SingleThreadTaskExecutor task_executor;
  return speech_harness::RunTests();
}
