#ifndef TOOLS_SPEECH_HARNESS_NETWORK_WEB_SPEECH_RESULT_COMPOSER_H_
#define TOOLS_SPEECH_HARNESS_NETWORK_WEB_SPEECH_RESULT_COMPOSER_H_

#include <cstdint>
#include <vector>

#include "tools/speech_harness/recognition_backend.h"

namespace speech_harness {

// The legacy full-duplex Web Speech service can divide one provisional
// transcript into several ordered result records (for example, a stable prefix
// followed by a low-stability tail). The backend-neutral coordinator supports
// one revisable provisional segment, so compose those records into one full
// replacement while preserving each final result as its own immutable segment.
// This operation is bounded by the parsed network event and does not wait for a
// later callback, utterance boundary, or end of audio.
TypeValidationResult ComposeNetworkWebSpeechEventResults(
    std::vector<BackendRecognitionResult> event_results,
    uint32_t max_alternatives,
    std::vector<BackendRecognitionResult>* composed_results);

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_NETWORK_WEB_SPEECH_RESULT_COMPOSER_H_
