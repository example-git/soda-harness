#ifndef TOOLS_SPEECH_HARNESS_EXTERNAL_PROCESS_TRANSLATOR_PROTOCOL_H_
#define TOOLS_SPEECH_HARNESS_EXTERNAL_PROCESS_TRANSLATOR_PROTOCOL_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "tools/speech_harness/translation_types.h"

namespace speech_harness {

inline constexpr uint8_t kExternalTranslatorProtocolVersion = 1;
inline constexpr size_t kExternalTranslatorFrameHeaderBytes = 4;

enum class ExternalTranslatorMessageType : uint8_t {
  kHello = 1,
  kReady = 2,
  kTranslate = 3,
  kCancel = 4,
  kSuccess = 5,
  kFailure = 6,
  kShutdown = 7,
};

struct ExternalTranslatorHello {
  uint32_t max_message_bytes = 0;
};

struct ExternalTranslatorReady {
  uint32_t max_message_bytes = 0;
};

struct ExternalTranslatorTranslate {
  uint64_t wire_request_id = 0;
  TranslationRequestToken token;
  bool is_final = false;
  uint64_t deadline_budget_ns = 0;
  uint32_t max_output_utf8_bytes = 0;
  std::string source_language;
  std::string target_language;
  std::string source_text;
};

struct ExternalTranslatorCancel {
  uint64_t wire_request_id = 0;
  TranslationRequestToken token;
};

struct ExternalTranslatorSuccess {
  uint64_t wire_request_id = 0;
  TranslationRequestToken token;
  std::string translated_text;
};

struct ExternalTranslatorFailure {
  uint64_t wire_request_id = 0;
  TranslationRequestToken token;
  TranslatorFailureCode code = TranslatorFailureCode::kInternal;
  bool retryable = false;
  std::string diagnostic;
};

struct ExternalTranslatorShutdown {};

using ExternalTranslatorWireMessage =
    std::variant<ExternalTranslatorHello, ExternalTranslatorReady,
                 ExternalTranslatorTranslate, ExternalTranslatorCancel,
                 ExternalTranslatorSuccess, ExternalTranslatorFailure,
                 ExternalTranslatorShutdown>;

enum class ExternalTranslatorDecodeStatus {
  kIncomplete,
  kDecoded,
  kMalformed,
};

struct ExternalTranslatorDecodeResult {
  ExternalTranslatorDecodeStatus status =
      ExternalTranslatorDecodeStatus::kIncomplete;
  std::optional<ExternalTranslatorWireMessage> message;
  std::string diagnostic;
};

// Encodes one complete big-endian length-prefixed protocol frame. Returns null
// when the message cannot be represented within max_message_bytes.
std::optional<std::vector<uint8_t>> EncodeExternalTranslatorMessage(
    const ExternalTranslatorWireMessage& message,
    size_t max_message_bytes);

// Decodes and removes at most one complete frame. Incomplete input is retained;
// malformed input is retained for diagnostics and the caller must close the
// provider rather than attempting resynchronization.
ExternalTranslatorDecodeResult DecodeExternalTranslatorMessage(
    std::vector<uint8_t>* buffer,
    size_t max_message_bytes);

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_EXTERNAL_PROCESS_TRANSLATOR_PROTOCOL_H_
