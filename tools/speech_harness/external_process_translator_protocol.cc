#include "tools/speech_harness/external_process_translator_protocol.h"

#include <limits>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

namespace speech_harness {
namespace {

class WireWriter {
 public:
  void WriteU8(uint8_t value) { bytes_.push_back(value); }

  void WriteU32(uint32_t value) {
    bytes_.push_back(static_cast<uint8_t>(value >> 24));
    bytes_.push_back(static_cast<uint8_t>(value >> 16));
    bytes_.push_back(static_cast<uint8_t>(value >> 8));
    bytes_.push_back(static_cast<uint8_t>(value));
  }

  void WriteU64(uint64_t value) {
    for (int shift = 56; shift >= 0; shift -= 8) {
      bytes_.push_back(static_cast<uint8_t>(value >> shift));
    }
  }

  bool WriteString(std::string_view value) {
    if (value.size() > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    WriteU32(static_cast<uint32_t>(value.size()));
    bytes_.insert(bytes_.end(), value.begin(), value.end());
    return true;
  }

  std::vector<uint8_t> TakeBytes() { return std::move(bytes_); }

 private:
  std::vector<uint8_t> bytes_;
};

class WireReader {
 public:
  explicit WireReader(std::span<const uint8_t> bytes) : bytes_(bytes) {}

  bool ReadU8(uint8_t* value) {
    if (!value || Remaining() < 1) {
      return false;
    }
    *value = bytes_[offset_++];
    return true;
  }

  bool ReadU32(uint32_t* value) {
    if (!value || Remaining() < 4) {
      return false;
    }
    *value = (static_cast<uint32_t>(bytes_[offset_]) << 24) |
             (static_cast<uint32_t>(bytes_[offset_ + 1]) << 16) |
             (static_cast<uint32_t>(bytes_[offset_ + 2]) << 8) |
             static_cast<uint32_t>(bytes_[offset_ + 3]);
    offset_ += 4;
    return true;
  }

  bool ReadU64(uint64_t* value) {
    if (!value || Remaining() < 8) {
      return false;
    }
    uint64_t decoded = 0;
    for (size_t index = 0; index < 8; ++index) {
      decoded = (decoded << 8) | bytes_[offset_ + index];
    }
    offset_ += 8;
    *value = decoded;
    return true;
  }

  bool ReadString(std::string* value) {
    uint32_t size = 0;
    if (!value || !ReadU32(&size) || Remaining() < size) {
      return false;
    }
    value->assign(reinterpret_cast<const char*>(bytes_.data() + offset_), size);
    offset_ += size;
    return true;
  }

  bool empty() const { return offset_ == bytes_.size(); }

 private:
  size_t Remaining() const { return bytes_.size() - offset_; }

  const std::span<const uint8_t> bytes_;
  size_t offset_ = 0;
};

void WriteToken(WireWriter* writer, TranslationRequestToken token) {
  writer->WriteU64(token.request_id);
  writer->WriteU32(token.attempt);
}

bool ReadToken(WireReader* reader, TranslationRequestToken* token) {
  return reader->ReadU64(&token->request_id) &&
         reader->ReadU32(&token->attempt);
}

std::optional<std::vector<uint8_t>> EncodePayload(
    const ExternalTranslatorWireMessage& message) {
  WireWriter writer;
  writer.WriteU8(kExternalTranslatorProtocolVersion);
  const bool encoded = std::visit(
      [&writer](const auto& typed_message) {
        using Message = std::decay_t<decltype(typed_message)>;
        if constexpr (std::is_same_v<Message, ExternalTranslatorHello>) {
          writer.WriteU8(
              static_cast<uint8_t>(ExternalTranslatorMessageType::kHello));
          writer.WriteU32(typed_message.max_message_bytes);
        } else if constexpr (std::is_same_v<Message,
                                            ExternalTranslatorReady>) {
          writer.WriteU8(
              static_cast<uint8_t>(ExternalTranslatorMessageType::kReady));
          writer.WriteU32(typed_message.max_message_bytes);
        } else if constexpr (std::is_same_v<Message,
                                            ExternalTranslatorTranslate>) {
          writer.WriteU8(
              static_cast<uint8_t>(ExternalTranslatorMessageType::kTranslate));
          writer.WriteU64(typed_message.wire_request_id);
          WriteToken(&writer, typed_message.token);
          writer.WriteU8(typed_message.is_final ? 1 : 0);
          writer.WriteU64(typed_message.deadline_budget_ns);
          writer.WriteU32(typed_message.max_output_utf8_bytes);
          return writer.WriteString(typed_message.source_language) &&
                 writer.WriteString(typed_message.target_language) &&
                 writer.WriteString(typed_message.source_text);
        } else if constexpr (std::is_same_v<Message,
                                            ExternalTranslatorCancel>) {
          writer.WriteU8(
              static_cast<uint8_t>(ExternalTranslatorMessageType::kCancel));
          writer.WriteU64(typed_message.wire_request_id);
          WriteToken(&writer, typed_message.token);
        } else if constexpr (std::is_same_v<Message,
                                            ExternalTranslatorSuccess>) {
          writer.WriteU8(
              static_cast<uint8_t>(ExternalTranslatorMessageType::kSuccess));
          writer.WriteU64(typed_message.wire_request_id);
          WriteToken(&writer, typed_message.token);
          return writer.WriteString(typed_message.translated_text);
        } else if constexpr (std::is_same_v<Message,
                                            ExternalTranslatorFailure>) {
          writer.WriteU8(
              static_cast<uint8_t>(ExternalTranslatorMessageType::kFailure));
          writer.WriteU64(typed_message.wire_request_id);
          WriteToken(&writer, typed_message.token);
          writer.WriteU8(static_cast<uint8_t>(typed_message.code));
          writer.WriteU8(typed_message.retryable ? 1 : 0);
          return writer.WriteString(typed_message.diagnostic);
        } else {
          writer.WriteU8(
              static_cast<uint8_t>(ExternalTranslatorMessageType::kShutdown));
        }
        return true;
      },
      message);
  if (!encoded) {
    return std::nullopt;
  }
  return writer.TakeBytes();
}

ExternalTranslatorDecodeResult Malformed(std::string diagnostic) {
  return {ExternalTranslatorDecodeStatus::kMalformed, std::nullopt,
          std::move(diagnostic)};
}

ExternalTranslatorDecodeResult DecodePayload(std::span<const uint8_t> payload) {
  WireReader reader(payload);
  uint8_t version = 0;
  uint8_t type_value = 0;
  if (!reader.ReadU8(&version) || !reader.ReadU8(&type_value) ||
      version != kExternalTranslatorProtocolVersion) {
    return Malformed("External translator frame has an invalid version or type.");
  }

  const auto type = static_cast<ExternalTranslatorMessageType>(type_value);
  ExternalTranslatorWireMessage message;
  switch (type) {
    case ExternalTranslatorMessageType::kHello: {
      ExternalTranslatorHello hello;
      if (!reader.ReadU32(&hello.max_message_bytes) ||
          hello.max_message_bytes == 0) {
        return Malformed("External translator hello is malformed.");
      }
      message = hello;
      break;
    }
    case ExternalTranslatorMessageType::kReady: {
      ExternalTranslatorReady ready;
      if (!reader.ReadU32(&ready.max_message_bytes) ||
          ready.max_message_bytes == 0) {
        return Malformed("External translator ready response is malformed.");
      }
      message = ready;
      break;
    }
    case ExternalTranslatorMessageType::kTranslate: {
      ExternalTranslatorTranslate translate;
      uint8_t is_final = 0;
      if (!reader.ReadU64(&translate.wire_request_id) ||
          !ReadToken(&reader, &translate.token) || !reader.ReadU8(&is_final) ||
          is_final > 1 || !reader.ReadU64(&translate.deadline_budget_ns) ||
          !reader.ReadU32(&translate.max_output_utf8_bytes) ||
          !reader.ReadString(&translate.source_language) ||
          !reader.ReadString(&translate.target_language) ||
          !reader.ReadString(&translate.source_text)) {
        return Malformed("External translator request is malformed.");
      }
      translate.is_final = is_final != 0;
      message = std::move(translate);
      break;
    }
    case ExternalTranslatorMessageType::kCancel: {
      ExternalTranslatorCancel cancel;
      if (!reader.ReadU64(&cancel.wire_request_id) ||
          !ReadToken(&reader, &cancel.token)) {
        return Malformed("External translator cancellation is malformed.");
      }
      message = cancel;
      break;
    }
    case ExternalTranslatorMessageType::kSuccess: {
      ExternalTranslatorSuccess success;
      if (!reader.ReadU64(&success.wire_request_id) ||
          !ReadToken(&reader, &success.token) ||
          !reader.ReadString(&success.translated_text)) {
        return Malformed("External translator success response is malformed.");
      }
      message = std::move(success);
      break;
    }
    case ExternalTranslatorMessageType::kFailure: {
      ExternalTranslatorFailure failure;
      uint8_t code = 0;
      uint8_t retryable = 0;
      if (!reader.ReadU64(&failure.wire_request_id) ||
          !ReadToken(&reader, &failure.token) || !reader.ReadU8(&code) ||
          code > static_cast<uint8_t>(TranslatorFailureCode::kInternal) ||
          !reader.ReadU8(&retryable) || retryable > 1 ||
          !reader.ReadString(&failure.diagnostic)) {
        return Malformed("External translator failure response is malformed.");
      }
      failure.code = static_cast<TranslatorFailureCode>(code);
      failure.retryable = retryable != 0;
      message = std::move(failure);
      break;
    }
    case ExternalTranslatorMessageType::kShutdown:
      message = ExternalTranslatorShutdown{};
      break;
    default:
      return Malformed("External translator frame has an unknown message type.");
  }

  if (!reader.empty()) {
    return Malformed("External translator frame contains trailing bytes.");
  }
  return {ExternalTranslatorDecodeStatus::kDecoded, std::move(message), {}};
}

}  // namespace

std::optional<std::vector<uint8_t>> EncodeExternalTranslatorMessage(
    const ExternalTranslatorWireMessage& message,
    size_t max_message_bytes) {
  if (max_message_bytes == 0 ||
      max_message_bytes > std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }
  std::optional<std::vector<uint8_t>> payload = EncodePayload(message);
  if (!payload.has_value() || payload->empty() ||
      payload->size() > max_message_bytes) {
    return std::nullopt;
  }
  const uint32_t payload_size = static_cast<uint32_t>(payload->size());
  std::vector<uint8_t> frame;
  frame.reserve(kExternalTranslatorFrameHeaderBytes + payload->size());
  frame.push_back(static_cast<uint8_t>(payload_size >> 24));
  frame.push_back(static_cast<uint8_t>(payload_size >> 16));
  frame.push_back(static_cast<uint8_t>(payload_size >> 8));
  frame.push_back(static_cast<uint8_t>(payload_size));
  frame.insert(frame.end(), payload->begin(), payload->end());
  return frame;
}

ExternalTranslatorDecodeResult DecodeExternalTranslatorMessage(
    std::vector<uint8_t>* buffer,
    size_t max_message_bytes) {
  if (!buffer || max_message_bytes == 0 ||
      max_message_bytes > std::numeric_limits<uint32_t>::max()) {
    return Malformed("External translator decoder limits are invalid.");
  }
  if (buffer->size() < kExternalTranslatorFrameHeaderBytes) {
    return {};
  }
  const uint32_t payload_size =
      (static_cast<uint32_t>((*buffer)[0]) << 24) |
      (static_cast<uint32_t>((*buffer)[1]) << 16) |
      (static_cast<uint32_t>((*buffer)[2]) << 8) |
      static_cast<uint32_t>((*buffer)[3]);
  if (payload_size < 2 || payload_size > max_message_bytes) {
    return Malformed("External translator frame length is invalid.");
  }
  const size_t frame_size = kExternalTranslatorFrameHeaderBytes + payload_size;
  if (buffer->size() < frame_size) {
    return {};
  }
  ExternalTranslatorDecodeResult result = DecodePayload(std::span(
      buffer->data() + kExternalTranslatorFrameHeaderBytes, payload_size));
  if (result.status == ExternalTranslatorDecodeStatus::kDecoded) {
    buffer->erase(buffer->begin(), buffer->begin() + frame_size);
  }
  return result;
}

}  // namespace speech_harness
