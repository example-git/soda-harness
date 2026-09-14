#ifndef TOOLS_SPEECH_HARNESS_CANONICAL_EVENT_NDJSON_ENCODER_H_
#define TOOLS_SPEECH_HARNESS_CANONICAL_EVENT_NDJSON_ENCODER_H_

#include <string>

#include "tools/speech_harness/streaming_event.h"

namespace speech_harness {

// Encodes one current canonical event as a schema-version-1 JSON object plus
// one trailing LF. The encoder preserves every field represented by the
// canonical C++ model and rejects invalid UTF-8, non-finite confidence, kind /
// payload mismatches, and invalid envelope identifiers.
TypeValidationResult EncodeCanonicalEventNdjson(const CanonicalEvent& event,
                                                std::string* record);

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_CANONICAL_EVENT_NDJSON_ENCODER_H_
