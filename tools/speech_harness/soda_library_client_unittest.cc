#include "tools/speech_harness/soda_library_client.h"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include <unistd.h>

#include "base/files/file_path.h"
#include "base/files/scoped_temp_dir.h"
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

struct CallbackRecorder {
  std::mutex lock;
  std::condition_variable changed;
  std::vector<std::string> payloads;
};

void RecordCallback(const char* data, int size, void* handle) {
  auto* recorder = static_cast<CallbackRecorder*>(handle);
  if (!recorder || !data || size < 0) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(recorder->lock);
    recorder->payloads.emplace_back(data, static_cast<size_t>(size));
  }
  recorder->changed.notify_all();
}

bool WaitForPayloadCount(CallbackRecorder* recorder, size_t count) {
  std::unique_lock<std::mutex> lock(recorder->lock);
  return recorder->changed.wait_for(
      lock, std::chrono::seconds(2),
      [recorder, count] { return recorder->payloads.size() >= count; });
}

size_t PayloadCount(CallbackRecorder* recorder) {
  std::lock_guard<std::mutex> lock(recorder->lock);
  return recorder->payloads.size();
}

bool WaitForResponse(
    CallbackRecorder* recorder,
    const std::function<bool(const speech::soda::chrome::SodaResponse&)>&
        predicate) {
  std::unique_lock<std::mutex> lock(recorder->lock);
  return recorder->changed.wait_for(
      lock, std::chrono::seconds(2), [recorder, &predicate] {
        for (const std::string& payload : recorder->payloads) {
          speech::soda::chrome::SodaResponse response;
          if (response.ParseFromString(payload) && predicate(response)) {
            return true;
          }
        }
        return false;
      });
}

bool WaitForNewResponse(
    CallbackRecorder* recorder,
    size_t first_response,
    const std::function<bool(const speech::soda::chrome::SodaResponse&)>&
        predicate) {
  std::unique_lock<std::mutex> lock(recorder->lock);
  return recorder->changed.wait_for(
      lock, std::chrono::seconds(2),
      [recorder, first_response, &predicate] {
        for (size_t index = first_response; index < recorder->payloads.size();
             ++index) {
          speech::soda::chrome::SodaResponse response;
          if (response.ParseFromString(recorder->payloads[index]) &&
              predicate(response)) {
            return true;
          }
        }
        return false;
      });
}

std::vector<speech::soda::chrome::SodaResponse> ParsedResponses(
    CallbackRecorder* recorder) {
  std::lock_guard<std::mutex> lock(recorder->lock);
  std::vector<speech::soda::chrome::SodaResponse> responses;
  for (const std::string& payload : recorder->payloads) {
    speech::soda::chrome::SodaResponse response;
    if (response.ParseFromString(payload)) {
      responses.push_back(std::move(response));
    }
  }
  return responses;
}

struct ReentrantShutdownRecorder {
  std::mutex lock;
  std::condition_variable changed;
  SodaLibraryClient* client = nullptr;
  bool shutdown_complete = false;
};

void ShutdownOnStarted(const char* data, int size, void* handle) {
  auto* recorder = static_cast<ReentrantShutdownRecorder*>(handle);
  if (!recorder || !data || size < 0 ||
      std::string_view(data, static_cast<size_t>(size)) != "started") {
    return;
  }
  recorder->client->Shutdown();
  {
    std::lock_guard<std::mutex> lock(recorder->lock);
    recorder->shutdown_complete = true;
  }
  recorder->changed.notify_all();
}

bool WaitForReentrantShutdown(ReentrantShutdownRecorder* recorder) {
  std::unique_lock<std::mutex> lock(recorder->lock);
  return recorder->changed.wait_for(
      lock, std::chrono::seconds(2),
      [recorder] { return recorder->shutdown_complete; });
}

base::FilePath LibraryPath(std::string_view name) {
  std::array<char, 4096> executable_path{};
  const ssize_t path_size =
      readlink("/proc/self/exe", executable_path.data(),
               executable_path.size() - 1);
  if (path_size <= 0) {
    return {};
  }
  executable_path[static_cast<size_t>(path_size)] = '\0';
  return base::FilePath(executable_path.data()).DirName().AppendASCII(name);
}

SerializedSodaConfig Config(std::string* serialized,
                            CallbackRecorder* recorder) {
  return SerializedSodaConfig{
      .soda_config = serialized->data(),
      .soda_config_size = static_cast<int>(serialized->size()),
      .callback = &RecordCallback,
      .callback_handle = recorder,
  };
}

bool RequiredAbiFunctionsRoundTripExactPayloads() {
  SodaLibraryClient client(
      LibraryPath("libfake_soda_native_library.so"));
  TEST_CHECK(client.is_loaded());
  TEST_CHECK(client.supports_context_updates());
  TEST_CHECK(!client.is_initialized());

  CallbackRecorder recorder;
  std::string config_bytes = "serialized-config";
  TEST_CHECK(client.Initialize(Config(&config_bytes, &recorder), 16000, 1));
  TEST_CHECK(client.is_initialized());
  TEST_CHECK(recorder.payloads == std::vector<std::string>({config_bytes}));
  TEST_CHECK(client.Start());
  TEST_CHECK(recorder.payloads.back() == "started");

  const std::string audio_bytes("\x01\x00\x02\x00", 4);
  TEST_CHECK(client.AddAudio(audio_bytes.data(),
                             static_cast<int>(audio_bytes.size())));
  TEST_CHECK(recorder.payloads.back() == audio_bytes);

  std::string context_bytes = "serialized-context";
  RecognitionContext context{
      .recognition_context = context_bytes.data(),
      .recognition_context_size = static_cast<int>(context_bytes.size()),
  };
  TEST_CHECK(client.UpdateRecognitionContext(context));
  TEST_CHECK(recorder.payloads.back() == context_bytes);
  TEST_CHECK(client.MarkDone());
  TEST_CHECK(recorder.payloads.back() == "done");

  client.Shutdown();
  TEST_CHECK(!client.is_initialized());
  TEST_CHECK(recorder.payloads.back() == "deleted");
  const size_t callback_count = recorder.payloads.size();
  client.Shutdown();
  TEST_CHECK(recorder.payloads.size() == callback_count);
  return true;
}

bool OptionalContextSymbolIsCapabilityGated() {
  SodaLibraryClient client(
      LibraryPath("libfake_soda_native_library_without_context.so"));
  TEST_CHECK(client.is_loaded());
  TEST_CHECK(!client.supports_context_updates());

  CallbackRecorder recorder;
  std::string config_bytes = "config";
  TEST_CHECK(client.Initialize(Config(&config_bytes, &recorder), 48000, 1));
  TEST_CHECK(client.Start());
  std::string context_bytes = "context";
  RecognitionContext context{
      .recognition_context = context_bytes.data(),
      .recognition_context_size = static_cast<int>(context_bytes.size()),
  };
  TEST_CHECK(!client.UpdateRecognitionContext(context));
  TEST_CHECK(recorder.payloads ==
             std::vector<std::string>({config_bytes, "started"}));
  return true;
}

bool MissingRequiredSymbolRejectsTheLibrary() {
  SodaLibraryClient client(
      LibraryPath("libfake_soda_native_library_missing_required.so"));
  TEST_CHECK(!client.is_loaded());
  TEST_CHECK(!client.is_initialized());
  TEST_CHECK(!client.supports_context_updates());
  TEST_CHECK(!client.Initialize({}, 16000, 1));
  return true;
}

bool GasrProcessBridgeRoundTripsExactPayloads() {
  base::ScopedTempDir root;
  TEST_CHECK(root.CreateUniqueTempDir());
  TEST_CHECK(symlink(LibraryPath("libfake_soda_native_library.so")
                         .value()
                         .c_str(),
                     root.GetPath().AppendASCII("libsoda.so").value().c_str()) ==
             0);
  TEST_CHECK(symlink("/lib64/ld-linux-x86-64.so.2",
                     root.GetPath().AppendASCII("ld-linux.so").value().c_str()) ==
             0);

  SodaLibraryClient client(root.GetPath().AppendASCII("libsoda.so"),
                           SodaLibraryLoadMode::kGasrLocal);
  TEST_CHECK(client.is_loaded());
  TEST_CHECK(!client.supports_context_updates());

  CallbackRecorder recorder;
  std::string config_bytes = "gasr-config";
  TEST_CHECK(client.Initialize(Config(&config_bytes, &recorder), 16000, 1));
  TEST_CHECK(WaitForPayloadCount(&recorder, 1));
  TEST_CHECK(recorder.payloads[0] == config_bytes);
  TEST_CHECK(client.Start());
  TEST_CHECK(WaitForPayloadCount(&recorder, 2));
  TEST_CHECK(recorder.payloads[1] == "started");
  const std::string audio_bytes("\x03\x00\x04\x00", 4);
  TEST_CHECK(client.AddAudio(audio_bytes.data(), audio_bytes.size()));
  TEST_CHECK(WaitForPayloadCount(&recorder, 3));
  TEST_CHECK(recorder.payloads[2] == audio_bytes);
  TEST_CHECK(client.MarkDone());
  TEST_CHECK(WaitForPayloadCount(&recorder, 4));
  TEST_CHECK(recorder.payloads[3] == "done");
  client.Shutdown();
  TEST_CHECK(recorder.payloads.size() == 4);

  SodaLibraryClient crashing_client(
      root.GetPath().AppendASCII("libsoda.so"),
      SodaLibraryLoadMode::kGasrLocal);
  CallbackRecorder crashing_recorder;
  std::string crashing_config = "gasr-crash-config";
  TEST_CHECK(crashing_client.Initialize(
      Config(&crashing_config, &crashing_recorder), 16000, 1));
  TEST_CHECK(WaitForPayloadCount(&crashing_recorder, 1));
  TEST_CHECK(crashing_client.Start());
  TEST_CHECK(WaitForPayloadCount(&crashing_recorder, 2));
  const std::string exit_audio("\x7f\x00\x7f\x00", 4);
  TEST_CHECK(crashing_client.AddAudio(exit_audio.data(), exit_audio.size()));
  TEST_CHECK(WaitForPayloadCount(&crashing_recorder, 3));
  TEST_CHECK(crashing_recorder.payloads[2] == std::string("\x08\x03", 2));
  crashing_client.Shutdown();

  SodaLibraryClient initialization_exit_client(
      root.GetPath().AppendASCII("libsoda.so"),
      SodaLibraryLoadMode::kGasrLocal);
  CallbackRecorder initialization_exit_recorder;
  std::string exit_config = "exit-helper";
  TEST_CHECK(!initialization_exit_client.Initialize(
      Config(&exit_config, &initialization_exit_recorder), 16000, 1));

  SodaLibraryClient reentrant_client(
      root.GetPath().AppendASCII("libsoda.so"),
      SodaLibraryLoadMode::kGasrLocal);
  ReentrantShutdownRecorder reentrant_recorder;
  reentrant_recorder.client = &reentrant_client;
  std::string reentrant_config = "reentrant-config";
  SerializedSodaConfig reentrant_raw_config{
      .soda_config = reentrant_config.data(),
      .soda_config_size = static_cast<int>(reentrant_config.size()),
      .callback = &ShutdownOnStarted,
      .callback_handle = &reentrant_recorder,
  };
  TEST_CHECK(reentrant_client.Initialize(reentrant_raw_config, 16000, 1));
  TEST_CHECK(reentrant_client.Start());
  TEST_CHECK(WaitForReentrantShutdown(&reentrant_recorder));
  TEST_CHECK(!reentrant_client.is_initialized());
  return true;
}

bool GasrWarmPoolRoutesOnlyTheDetectedLanguage() {
  TEST_CHECK(unsetenv("SPEECH_HARNESS_AMBERNET_LID_ROUTER") == 0);
  TEST_CHECK(unsetenv("SPEECH_HARNESS_AMBERNET_LID_SHADOW") == 0);
  TEST_CHECK(setenv("SPEECH_HARNESS_WARM_LANGUAGE_POOL", "1", 1) == 0);
  base::ScopedTempDir root;
  TEST_CHECK(root.CreateUniqueTempDir());
  TEST_CHECK(symlink(LibraryPath("libfake_soda_warm_pool_library.so")
                         .value()
                         .c_str(),
                     root.GetPath().AppendASCII("libsoda.so").value().c_str()) ==
             0);
  TEST_CHECK(symlink("/lib64/ld-linux-x86-64.so.2",
                     root.GetPath().AppendASCII("ld-linux.so").value().c_str()) ==
             0);

  SodaLibraryClient client(root.GetPath().AppendASCII("libsoda.so"),
                           SodaLibraryLoadMode::kGasrLocal);
  TEST_CHECK(client.is_loaded());
  CallbackRecorder recorder;
  speech::soda::chrome::ExtendedSodaConfigMsg config;
  config.set_channel_count(1);
  config.set_sample_rate(16000);
  config.set_api_key("dummy_api_key");
  config.set_language_pack_directory("/models/en");
  config.set_enable_lang_id(true);
  auto* languages = config.mutable_multilang_config()
                        ->mutable_multilang_language_pack_directory();
  (*languages)["en-us"] = "/models/en";
  (*languages)["es-es"] = "/models/es";
  (*languages)["fr-fr"] = "/models/fr";
  (*languages)["ja-jp"] = "/models/ja";
  (*languages)["ko-kr"] = "/models/ko";
  std::string serialized = config.SerializeAsString();
  TEST_CHECK(client.Initialize(Config(&serialized, &recorder), 16000, 1));
  TEST_CHECK(client.Start());

  const auto send_and_wait =
      [&client, &recorder](
          char value,
          const std::function<bool(
              const speech::soda::chrome::SodaResponse&)>& predicate) {
        const size_t first_response = PayloadCount(&recorder);
        const std::array<char, 2> sample = {value, 0};
        return client.AddAudio(sample.data(), sample.size()) &&
               WaitForNewResponse(&recorder, first_response, predicate);
      };
  const auto language = [](std::string expected, bool applied) {
    return [expected = std::move(expected), applied](const auto& response) {
      return response.soda_type() ==
                 speech::soda::chrome::SodaResponse::LANGID &&
             response.langid_event().language() == expected &&
             (response.langid_event().asr_switch_result() ==
              speech::soda::chrome::SodaLangIdEvent::SWITCH_SUCCEEDED) ==
                 applied;
    };
  };
  const auto recognition = [](std::string expected) {
    return [expected = std::move(expected)](const auto& response) {
      return response.soda_type() ==
                 speech::soda::chrome::SodaResponse::RECOGNITION &&
             response.recognition_result().hypothesis(0) == expected;
    };
  };
  const auto apply_language = [&send_and_wait, &language](
                                  char value, const std::string& expected) {
    for (size_t detection = 0; detection < 19; ++detection) {
      if (!send_and_wait(value, language(expected, false))) {
        return false;
      }
    }
    return send_and_wait(value, language(expected, true));
  };

  TEST_CHECK(send_and_wait(1, language("ja-jp", false)));
  TEST_CHECK(send_and_wait(0, recognition("/models/en")));
  TEST_CHECK(send_and_wait(0, recognition("/models/en")));
  TEST_CHECK(send_and_wait(0, recognition("/models/en")));
  TEST_CHECK(send_and_wait(0, recognition("/models/en")));
  TEST_CHECK(apply_language(1, "ja-jp"));
  TEST_CHECK(send_and_wait(1, recognition("/models/ja")));
  TEST_CHECK(send_and_wait(2, language("es-es", false)));
  TEST_CHECK(apply_language(0, "en-us"));
  TEST_CHECK(apply_language(1, "ja-jp"));
  TEST_CHECK(apply_language(0, "en-us"));
  TEST_CHECK(send_and_wait(0, recognition("/models/en")));
  TEST_CHECK(send_and_wait(0, recognition("/models/en")));
  TEST_CHECK(send_and_wait(0, recognition("/models/en")));
  TEST_CHECK(apply_language(2, "es-es"));
  TEST_CHECK(send_and_wait(2, recognition("/models/es")));
  TEST_CHECK(send_and_wait(3, recognition("/models/es")));

  TEST_CHECK(client.MarkDone());
  TEST_CHECK(WaitForResponse(&recorder, [](const auto& response) {
    return response.soda_type() == speech::soda::chrome::SodaResponse::STOP;
  }));
  const auto responses = ParsedResponses(&recorder);
  size_t stop_count = 0;
  std::string selected_language = "en";
  std::vector<std::string> applied_languages;
  for (const auto& response : responses) {
    if (response.soda_type() == speech::soda::chrome::SodaResponse::LANGID &&
        response.langid_event().asr_switch_result() ==
            speech::soda::chrome::SodaLangIdEvent::SWITCH_SUCCEEDED) {
      selected_language = response.langid_event().language().substr(0, 2);
      applied_languages.push_back(selected_language);
    }
    if (response.soda_type() ==
        speech::soda::chrome::SodaResponse::RECOGNITION) {
      TEST_CHECK(response.recognition_result().hypothesis(0) ==
                 "/models/" + selected_language);
    }
    if (response.soda_type() == speech::soda::chrome::SodaResponse::LANGID) {
      TEST_CHECK(response.langid_event().language() != "de-de");
    }
    if (response.soda_type() == speech::soda::chrome::SodaResponse::STOP) {
      ++stop_count;
    }
  }
  TEST_CHECK(applied_languages ==
             std::vector<std::string>({"ja", "en", "ja", "en", "es"}));
  TEST_CHECK(stop_count == 1);
  client.Shutdown();

  SodaLibraryClient invalid_pool(root.GetPath().AppendASCII("libsoda.so"),
                                 SodaLibraryLoadMode::kGasrLocal);
  CallbackRecorder invalid_recorder;
  speech::soda::chrome::ExtendedSodaConfigMsg invalid_config;
  invalid_config.set_language_pack_directory("/models/en");
  invalid_config.set_enable_lang_id(true);
  auto* invalid_languages =
      invalid_config.mutable_multilang_config()
          ->mutable_multilang_language_pack_directory();
  (*invalid_languages)["en-us"] = "/models/en";
  (*invalid_languages)["en-gb"] = "/models/en-gb";
  std::string invalid_serialized = invalid_config.SerializeAsString();
  TEST_CHECK(!invalid_pool.Initialize(
      Config(&invalid_serialized, &invalid_recorder), 16000, 1));
  TEST_CHECK(invalid_recorder.payloads.empty());
  TEST_CHECK(unsetenv("SPEECH_HARNESS_WARM_LANGUAGE_POOL") == 0);
  return true;
}

}  // namespace
}  // namespace speech_harness

int main() {
  const bool passed =
      speech_harness::GasrProcessBridgeRoundTripsExactPayloads() &&
      speech_harness::GasrWarmPoolRoutesOnlyTheDetectedLanguage() &&
      speech_harness::RequiredAbiFunctionsRoundTripExactPayloads() &&
      speech_harness::OptionalContextSymbolIsCapabilityGated() &&
      speech_harness::MissingRequiredSymbolRejectsTheLibrary();
  if (passed) {
    std::cout << "Passed 5 SODA native ABI tests." << std::endl;
  }
  return passed ? 0 : 1;
}
