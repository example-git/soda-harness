#include "tools/speech_harness/soda_library_abi.h"

#include <cstring>
#include <new>

#include <unistd.h>

namespace {

struct FakeSodaInstance {
  SerializedSodaEventHandler callback = nullptr;
  void* callback_handle = nullptr;
  bool started = false;
};

void Emit(FakeSodaInstance* instance, const char* data, int size) {
  if (instance && instance->callback) {
    instance->callback(data, size, instance->callback_handle);
  }
}

}  // namespace

#define FAKE_SODA_EXPORT \
  extern "C" __attribute__((visibility("default")))

FAKE_SODA_EXPORT void* CreateExtendedSodaAsync(SerializedSodaConfig config) {
  constexpr char kExitHelper[] = "exit-helper";
  if (config.soda_config &&
      config.soda_config_size == static_cast<int>(sizeof(kExitHelper) - 1) &&
      memcmp(config.soda_config, kExitHelper, sizeof(kExitHelper) - 1) == 0) {
    _exit(42);
  }
  if (!config.soda_config || config.soda_config_size <= 0 || !config.callback) {
    return nullptr;
  }
  auto* instance = new (std::nothrow) FakeSodaInstance;
  if (!instance) {
    return nullptr;
  }
  instance->callback = config.callback;
  instance->callback_handle = config.callback_handle;
  Emit(instance, config.soda_config, config.soda_config_size);
  return instance;
}

FAKE_SODA_EXPORT void DeleteExtendedSodaAsync(void* raw_instance) {
  auto* instance = static_cast<FakeSodaInstance*>(raw_instance);
  constexpr char kDeleted[] = "deleted";
  Emit(instance, kDeleted, sizeof(kDeleted) - 1);
  delete instance;
}

FAKE_SODA_EXPORT void ExtendedAddAudio(void* raw_instance,
                                       const char* audio,
                                       int size) {
  auto* instance = static_cast<FakeSodaInstance*>(raw_instance);
  constexpr char kExitAudio[] = {'\x7f', '\x00', '\x7f', '\x00'};
  if (audio && size == static_cast<int>(sizeof(kExitAudio)) &&
      memcmp(audio, kExitAudio, sizeof(kExitAudio)) == 0) {
    if (fork() == 0) {
      for (;;) {
        pause();
      }
    }
    _exit(43);
  }
  if (instance && instance->started && audio && size > 0) {
    Emit(instance, audio, size);
  }
}

#if !defined(FAKE_SODA_OMIT_MARK_DONE)
FAKE_SODA_EXPORT void ExtendedSodaMarkDone(void* raw_instance) {
  auto* instance = static_cast<FakeSodaInstance*>(raw_instance);
  constexpr char kDone[] = "done";
  Emit(instance, kDone, sizeof(kDone) - 1);
}
#endif

FAKE_SODA_EXPORT void ExtendedSodaStart(void* raw_instance) {
  auto* instance = static_cast<FakeSodaInstance*>(raw_instance);
  if (!instance) {
    return;
  }
  instance->started = true;
  constexpr char kStarted[] = "started";
  Emit(instance, kStarted, sizeof(kStarted) - 1);
}

#if !defined(FAKE_SODA_OMIT_CONTEXT)
FAKE_SODA_EXPORT void UpdateRecognitionContext(
    void* raw_instance,
    RecognitionContext context) {
  auto* instance = static_cast<FakeSodaInstance*>(raw_instance);
  if (context.recognition_context && context.recognition_context_size >= 0) {
    Emit(instance, context.recognition_context,
         context.recognition_context_size);
  }
}
#endif
