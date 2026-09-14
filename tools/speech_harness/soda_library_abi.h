#ifndef TOOLS_SPEECH_HARNESS_SODA_LIBRARY_ABI_H_
#define TOOLS_SPEECH_HARNESS_SODA_LIBRARY_ABI_H_

// This ABI is owned by the SODA binary. Keep it backward-compatible with the
// corresponding Chromium and SODA definitions.
extern "C" {

typedef void (*SerializedSodaEventHandler)(const char*, int, void*);

typedef struct {
  const char* soda_config;
  int soda_config_size;
  SerializedSodaEventHandler callback;
  void* callback_handle;
} SerializedSodaConfig;

typedef struct {
  const char* recognition_context;
  int recognition_context_size;
} RecognitionContext;

}  // extern "C"

#endif  // TOOLS_SPEECH_HARNESS_SODA_LIBRARY_ABI_H_
