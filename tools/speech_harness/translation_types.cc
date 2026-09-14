#include "tools/speech_harness/translation_types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "base/strings/string_util.h"

namespace speech_harness {
namespace {

constexpr std::array<uint32_t, 64> kSha256RoundConstants = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

TypeValidationResult InvalidTranslation(std::string diagnostic) {
  return {TypeValidationStatus::kInvalidArgument, std::move(diagnostic)};
}

bool TranslationDigestsEqual(const Sha256Digest& left,
                             const Sha256Digest& right) {
  uint8_t difference = 0;
  for (size_t index = 0; index < left.size(); ++index) {
    difference |= left[index] ^ right[index];
  }
  return difference == 0;
}

void ProcessSha256Block(const uint8_t* block, std::array<uint32_t, 8>* state) {
  std::array<uint32_t, 64> words{};
  for (size_t index = 0; index < 16; ++index) {
    const size_t offset = index * 4;
    words[index] = (static_cast<uint32_t>(block[offset]) << 24) |
                   (static_cast<uint32_t>(block[offset + 1]) << 16) |
                   (static_cast<uint32_t>(block[offset + 2]) << 8) |
                   static_cast<uint32_t>(block[offset + 3]);
  }
  for (size_t index = 16; index < words.size(); ++index) {
    const uint32_t previous_15 = words[index - 15];
    const uint32_t previous_2 = words[index - 2];
    const uint32_t sigma_0 = std::rotr(previous_15, 7) ^
                             std::rotr(previous_15, 18) ^
                             (previous_15 >> 3);
    const uint32_t sigma_1 = std::rotr(previous_2, 17) ^
                             std::rotr(previous_2, 19) ^
                             (previous_2 >> 10);
    words[index] = words[index - 16] + sigma_0 + words[index - 7] + sigma_1;
  }

  uint32_t a = (*state)[0];
  uint32_t b = (*state)[1];
  uint32_t c = (*state)[2];
  uint32_t d = (*state)[3];
  uint32_t e = (*state)[4];
  uint32_t f = (*state)[5];
  uint32_t g = (*state)[6];
  uint32_t h = (*state)[7];
  for (size_t index = 0; index < words.size(); ++index) {
    const uint32_t sum_1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^
                           std::rotr(e, 25);
    const uint32_t choice = (e & f) ^ ((~e) & g);
    const uint32_t temporary_1 =
        h + sum_1 + choice + kSha256RoundConstants[index] + words[index];
    const uint32_t sum_0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^
                           std::rotr(a, 22);
    const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temporary_2 = sum_0 + majority;
    h = g;
    g = f;
    f = e;
    e = d + temporary_1;
    d = c;
    c = b;
    b = a;
    a = temporary_1 + temporary_2;
  }

  (*state)[0] += a;
  (*state)[1] += b;
  (*state)[2] += c;
  (*state)[3] += d;
  (*state)[4] += e;
  (*state)[5] += f;
  (*state)[6] += g;
  (*state)[7] += h;
}

}  // namespace

Sha256Digest ComputeTranslationSourceDigest(std::string_view source_text) {
  std::array<uint32_t, 8> state = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  size_t offset = 0;
  while (source_text.size() - offset >= 64) {
    ProcessSha256Block(
        reinterpret_cast<const uint8_t*>(source_text.data() + offset), &state);
    offset += 64;
  }

  std::array<uint8_t, 128> tail{};
  const size_t remainder = source_text.size() - offset;
  std::copy_n(reinterpret_cast<const uint8_t*>(source_text.data() + offset),
              remainder, tail.begin());
  tail[remainder] = 0x80u;
  const size_t padded_bytes = remainder < 56 ? 64 : 128;
  const uint64_t bit_length = static_cast<uint64_t>(source_text.size()) * 8u;
  for (size_t index = 0; index < 8; ++index) {
    tail[padded_bytes - 1 - index] =
        static_cast<uint8_t>(bit_length >> (index * 8));
  }
  ProcessSha256Block(tail.data(), &state);
  if (padded_bytes == 128) {
    ProcessSha256Block(tail.data() + 64, &state);
  }

  Sha256Digest digest{};
  for (size_t index = 0; index < state.size(); ++index) {
    digest[index * 4] = static_cast<uint8_t>(state[index] >> 24);
    digest[index * 4 + 1] = static_cast<uint8_t>(state[index] >> 16);
    digest[index * 4 + 2] = static_cast<uint8_t>(state[index] >> 8);
    digest[index * 4 + 3] = static_cast<uint8_t>(state[index]);
  }
  return digest;
}

TypeValidationResult ValidateTranslationRequest(
    const TranslationRequest& request) {
  if (request.token.request_id == 0 || request.key.surface_id == 0 ||
      request.key.translated_segment_id == 0 ||
      request.key.translation_generation == 0 ||
      request.key.source_language_generation == 0 ||
      request.key.target_language_generation == 0 ||
      request.key.source_caption_event_id == 0 ||
      request.key.source_caption_segment_id == 0 ||
      request.key.source_caption_revision == 0) {
    return InvalidTranslation(
        "Translation request identifiers and generations must be nonzero.");
  }
  TypeValidationResult source_language =
      ValidateLanguageTag(request.key.source_language);
  if (!source_language.ok()) {
    return InvalidTranslation("Translation source language is invalid.");
  }
  TypeValidationResult target_language =
      ValidateLanguageTag(request.key.target_language);
  if (!target_language.ok()) {
    return InvalidTranslation("Translation target language is invalid.");
  }
  if (request.source_text.empty() ||
      !base::IsStringUTF8(request.source_text)) {
    return InvalidTranslation(
        "Translation source text must be nonempty valid UTF-8.");
  }
  if (request.source_text.size() > kMaximumTranslationTextBytes) {
    return InvalidTranslation(
        "Translation source text exceeds the finite interface limit.");
  }
  if (!TranslationDigestsEqual(
          request.key.source_text_sha256,
          ComputeTranslationSourceDigest(request.source_text))) {
    return InvalidTranslation(
        "Translation source digest does not match the exact source text.");
  }
  if (request.absolute_deadline.is_null()) {
    return InvalidTranslation(
        "Translation request requires a process-monotonic absolute deadline.");
  }
  if (request.max_output_utf8_bytes == 0 ||
      request.max_output_utf8_bytes > kMaximumTranslationTextBytes) {
    return InvalidTranslation(
        "Translation output limit must be positive and finite.");
  }
  return {};
}

TypeValidationResult ValidateTranslatorFailure(
    const TranslatorFailure& failure) {
  switch (failure.code) {
    case TranslatorFailureCode::kUnsupportedLanguagePair:
    case TranslatorFailureCode::kUnavailable:
    case TranslatorFailureCode::kRateLimited:
    case TranslatorFailureCode::kNetwork:
    case TranslatorFailureCode::kRejected:
    case TranslatorFailureCode::kTimeout:
    case TranslatorFailureCode::kInternal:
      break;
    default:
      return InvalidTranslation("Translator failure code is invalid.");
  }
  if (!base::IsStringUTF8(failure.diagnostic) ||
      failure.diagnostic.size() > kMaximumTranslatorDiagnosticBytes) {
    return InvalidTranslation(
        "Translator failure diagnostic must be bounded valid UTF-8.");
  }
  return {};
}

TypeValidationResult ValidateTranslationResult(const TranslationResult& result) {
  if (const auto* success = std::get_if<TranslationSuccess>(&result)) {
    if (success->text.empty() || !base::IsStringUTF8(success->text) ||
        success->text.size() > kMaximumTranslationTextBytes) {
      return InvalidTranslation(
          "Translated text must be nonempty bounded valid UTF-8.");
    }
    return {};
  }
  return ValidateTranslatorFailure(std::get<TranslatorFailure>(result));
}

TypeValidationResult ValidateTranslationResultForRequest(
    const TranslationRequest& request,
    const TranslationResult& result) {
  TypeValidationResult request_validation = ValidateTranslationRequest(request);
  if (!request_validation.ok()) {
    return request_validation;
  }
  TypeValidationResult result_validation = ValidateTranslationResult(result);
  if (!result_validation.ok()) {
    return result_validation;
  }
  const auto* success = std::get_if<TranslationSuccess>(&result);
  if (success && success->text.size() > request.max_output_utf8_bytes) {
    return InvalidTranslation(
        "Translated text exceeds the request-specific output limit.");
  }
  return {};
}

TypeValidationResult ValidateTranslationSubmitResult(
    const TranslationSubmitResult& result) {
  switch (result.status) {
    case TranslationSubmitStatus::kAccepted:
      if (result.failure.has_value()) {
        return InvalidTranslation(
            "An accepted translation submission cannot contain a failure.");
      }
      return {};
    case TranslationSubmitStatus::kUnsupported:
    case TranslationSubmitStatus::kRejected:
    case TranslationSubmitStatus::kClosed:
      if (!result.failure.has_value()) {
        return InvalidTranslation(
            "A rejected translation submission requires a typed failure.");
      }
      return ValidateTranslatorFailure(*result.failure);
    default:
      return InvalidTranslation("Translation submission status is invalid.");
  }
}

}  // namespace speech_harness
