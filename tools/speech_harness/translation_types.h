#ifndef TOOLS_SPEECH_HARNESS_TRANSLATION_TYPES_H_
#define TOOLS_SPEECH_HARNESS_TRANSLATION_TYPES_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

#include "base/time/time.h"
#include "tools/speech_harness/streaming_types.h"

namespace speech_harness {

inline constexpr size_t kMaximumTranslationTextBytes = 1024 * 1024;
inline constexpr size_t kMaximumTranslatorDiagnosticBytes = 4 * 1024;

struct TranslationRequest {
  TranslationRequestToken token;
  TranslationRequestKey key;
  std::string source_text;
  bool is_final = false;
  // Process-monotonic absolute deadline. Translators must compare this only
  // with base::TimeTicks::Now(), never wall time or a transport clock.
  base::TimeTicks absolute_deadline;
  size_t max_output_utf8_bytes = 0;

  bool operator==(const TranslationRequest&) const = default;
};

enum class TranslatorFailureCode {
  kUnsupportedLanguagePair,
  kUnavailable,
  kRateLimited,
  kNetwork,
  kRejected,
  kTimeout,
  kInternal,
};

struct TranslatorFailure {
  TranslatorFailureCode code = TranslatorFailureCode::kInternal;
  bool retryable = false;
  std::string diagnostic;

  bool operator==(const TranslatorFailure&) const = default;
};

struct TranslationSuccess {
  std::string text;

  bool operator==(const TranslationSuccess&) const = default;
};

using TranslationResult =
    std::variant<TranslationSuccess, TranslatorFailure>;

enum class TranslationSubmitStatus {
  kAccepted,
  kUnsupported,
  kRejected,
  kClosed,
};

struct TranslationSubmitResult {
  TranslationSubmitStatus status = TranslationSubmitStatus::kRejected;
  std::optional<TranslatorFailure> failure;
};

Sha256Digest ComputeTranslationSourceDigest(std::string_view source_text);
TypeValidationResult ValidateTranslationRequest(
    const TranslationRequest& request);
TypeValidationResult ValidateTranslatorFailure(
    const TranslatorFailure& failure);
TypeValidationResult ValidateTranslationResult(const TranslationResult& result);
TypeValidationResult ValidateTranslationResultForRequest(
    const TranslationRequest& request,
    const TranslationResult& result);
TypeValidationResult ValidateTranslationSubmitResult(
    const TranslationSubmitResult& result);

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_TRANSLATION_TYPES_H_
