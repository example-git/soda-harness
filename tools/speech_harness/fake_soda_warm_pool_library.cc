#include <new>
#include <string>

#include "tools/speech_harness/proto/soda_api.pb.h"
#include "tools/speech_harness/soda_library_abi.h"

namespace {

struct FakeSodaInstance {
  SerializedSodaEventHandler callback = nullptr;
  void* callback_handle = nullptr;
  std::string model_path;
  bool detector = false;
  bool started = false;
};

void Emit(FakeSodaInstance* instance,
          const speech::soda::chrome::SodaResponse& response) {
  if (!instance || !instance->callback) {
    return;
  }
  const std::string serialized = response.SerializeAsString();
  instance->callback(serialized.data(), static_cast<int>(serialized.size()),
                     instance->callback_handle);
}

speech::soda::chrome::SodaResponse Recognition(std::string text,
                                                bool is_final) {
  speech::soda::chrome::SodaResponse response;
  response.set_soda_type(speech::soda::chrome::SodaResponse::RECOGNITION);
  auto* result = response.mutable_recognition_result();
  result->set_result_type(
      is_final ? speech::soda::chrome::SodaRecognitionResult::FINAL
               : speech::soda::chrome::SodaRecognitionResult::PARTIAL);
  result->add_hypothesis(std::move(text));
  return response;
}

speech::soda::chrome::SodaResponse Language(
    std::string language,
    speech::soda::chrome::SodaLangIdEvent::AsrSwitchResult switch_result) {
  speech::soda::chrome::SodaResponse response;
  response.set_soda_type(speech::soda::chrome::SodaResponse::LANGID);
  auto* event = response.mutable_langid_event();
  event->set_language(std::move(language));
  event->set_confidence_level(3);
  event->set_asr_switch_result(switch_result);
  return response;
}

speech::soda::chrome::SodaResponse Control(
    speech::soda::chrome::SodaResponse::SodaMessageType type) {
  speech::soda::chrome::SodaResponse response;
  response.set_soda_type(type);
  return response;
}

}

#define FAKE_SODA_EXPORT \
  extern "C" __attribute__((visibility("default")))

FAKE_SODA_EXPORT void* CreateExtendedSodaAsync(SerializedSodaConfig config) {
  if (!config.soda_config || config.soda_config_size <= 0 || !config.callback) {
    return nullptr;
  }
  speech::soda::chrome::ExtendedSodaConfigMsg parsed;
  if (!parsed.ParseFromArray(config.soda_config, config.soda_config_size)) {
    return nullptr;
  }
  auto* instance = new (std::nothrow) FakeSodaInstance;
  if (!instance) {
    return nullptr;
  }
  instance->callback = config.callback;
  instance->callback_handle = config.callback_handle;
  instance->model_path = parsed.language_pack_directory();
  instance->detector =
      parsed.enable_lang_id() && parsed.has_multilang_config();
  if (!instance->detector &&
      (parsed.recognition_mode() !=
           speech::soda::chrome::ExtendedSodaConfigMsg::CAPTION ||
       !parsed.has_reset_on_final_result() ||
       !parsed.reset_on_final_result())) {
    delete instance;
    return nullptr;
  }
  return instance;
}

FAKE_SODA_EXPORT void DeleteExtendedSodaAsync(void* raw_instance) {
  delete static_cast<FakeSodaInstance*>(raw_instance);
}

FAKE_SODA_EXPORT void ExtendedAddAudio(void* raw_instance,
                                       const char* audio,
                                       int size) {
  auto* instance = static_cast<FakeSodaInstance*>(raw_instance);
  if (!instance || !instance->started || !audio || size <= 0) {
    return;
  }
  if (instance->detector) {
    std::string language = "en-us";
    if (audio[0] == 1 || audio[0] == 4) {
      language = "ja-jp";
    } else if (audio[0] == 2) {
      language = "es-es";
    } else if (audio[0] == 3) {
      language = "de-de";
    }
    Emit(instance, Language(
                       std::move(language),
                       audio[0] == 4
                           ? speech::soda::chrome::SodaLangIdEvent::
                                 DEFAULT_NO_SWITCH
                           : speech::soda::chrome::SodaLangIdEvent::
                                 SWITCH_SUCCEEDED));
    return;
  }
  Emit(instance, Recognition(instance->model_path, true));
}

FAKE_SODA_EXPORT void ExtendedSodaMarkDone(void* raw_instance) {
  auto* instance = static_cast<FakeSodaInstance*>(raw_instance);
  if (!instance || !instance->started) {
    return;
  }
  if (!instance->detector) {
    Emit(instance, Recognition(instance->model_path, true));
  }
  Emit(instance, Control(speech::soda::chrome::SodaResponse::STOP));
}

FAKE_SODA_EXPORT void ExtendedSodaStart(void* raw_instance) {
  auto* instance = static_cast<FakeSodaInstance*>(raw_instance);
  if (!instance) {
    return;
  }
  instance->started = true;
  Emit(instance, Control(speech::soda::chrome::SodaResponse::START));
}
