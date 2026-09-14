#ifndef TOOLS_SPEECH_HARNESS_NETWORK_WEB_SPEECH_RECOGNITION_BACKEND_H_
#define TOOLS_SPEECH_HARNESS_NETWORK_WEB_SPEECH_RECOGNITION_BACKEND_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "base/time/time.h"
#include "tools/speech_harness/recognition_backend.h"

namespace speech_harness {

// Process-local configuration for Chromium's paired full-duplex Web Speech
// network protocol. An explicit API key is primarily a test/integration
// override; normal runner builds use the machine-local credential compiled into
// the backend. Neither form is included in diagnostics or canonical output.
struct NetworkWebSpeechBackendSelection {
  std::string api_key;
  std::string origin_url = "http://localhost/";
  uint64_t max_submission_frames = 4096;
  uint64_t audio_capacity_frames = 4096;
  size_t max_encoded_audio_bytes = 1024 * 1024;
  size_t max_downstream_frame_bytes = 1024 * 1024;
  size_t max_downstream_buffer_bytes = 2 * 1024 * 1024;
  base::TimeDelta connect_timeout = base::Seconds(10);
};

// Validates process resources and bounded configuration without opening a
// recognition stream or sending credentials/audio.
TypeValidationResult PreflightNetworkWebSpeechRecognitionBackend(
    const NetworkWebSpeechBackendSelection& selection);

std::unique_ptr<RecognitionBackend>
CreateNetworkWebSpeechRecognitionBackend(
    NetworkWebSpeechBackendSelection selection);

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_NETWORK_WEB_SPEECH_RECOGNITION_BACKEND_H_
