#include "tools/speech_harness/pcm_byte_stream_decoder.h"

#include <algorithm>
#include <bit>
#include <utility>

#include "base/numerics/checked_math.h"

namespace speech_harness {

PcmByteStreamDecoder::PcmByteStreamDecoder(PcmStreamDescriptor descriptor)
    : descriptor_(std::move(descriptor)),
      descriptor_validation_(ValidatePcmDescriptorStructure(descriptor_)) {
  if (!descriptor_validation_.ok()) {
    return;
  }
  if (descriptor_.sample_format != PcmSampleFormat::kS16Le) {
    descriptor_validation_ = {TypeValidationStatus::kUnsupported,
                              "Byte decoder supports only s16le PCM."};
    return;
  }
  base::CheckedNumeric<size_t> bytes_per_frame(descriptor_.channel_count);
  bytes_per_frame *= sizeof(int16_t);
  if (!bytes_per_frame.IsValid()) {
    descriptor_validation_ = {TypeValidationStatus::kInvalidArgument,
                              "PCM bytes per frame overflow size_t."};
    return;
  }
  bytes_per_frame_ = bytes_per_frame.ValueOrDie();
  partial_frame_bytes_.reserve(bytes_per_frame_ - 1);
}

PcmByteStreamDecoder::~PcmByteStreamDecoder() = default;

PcmDecodeResult PcmByteStreamDecoder::Decode(
    std::span<const uint8_t> bytes,
    uint64_t max_output_frames) {
  if (!descriptor_validation_.ok()) {
    return {PcmDecodeStatus::kInvalid, 0, 0, {},
            descriptor_validation_.diagnostic};
  }
  if (max_output_frames == 0) {
    return {PcmDecodeStatus::kBackpressured, 0, 0, {},
            "No output-frame capacity is available."};
  }

  PcmDecodeResult result;
  result.status = PcmDecodeStatus::kNeedMoreData;

  if (!partial_frame_bytes_.empty()) {
    const size_t needed = bytes_per_frame_ - partial_frame_bytes_.size();
    const size_t taken = std::min(needed, bytes.size());
    partial_frame_bytes_.insert(partial_frame_bytes_.end(), bytes.begin(),
                                bytes.begin() + taken);
    result.bytes_consumed += taken;
    if (partial_frame_bytes_.size() != bytes_per_frame_) {
      return result;
    }
    DecodeFrame(partial_frame_bytes_, &result.samples);
    partial_frame_bytes_.clear();
    result.frame_count = 1;
  }

  const std::span<const uint8_t> remaining =
      bytes.subspan(result.bytes_consumed);
  const uint64_t available_frames = remaining.size() / bytes_per_frame_;
  const uint64_t output_capacity = max_output_frames - result.frame_count;
  const uint64_t direct_frames =
      std::min(available_frames, output_capacity);

  for (uint64_t i = 0; i < direct_frames; ++i) {
    const size_t offset = static_cast<size_t>(i) * bytes_per_frame_;
    DecodeFrame(remaining.subspan(offset, bytes_per_frame_), &result.samples);
  }
  const size_t direct_bytes =
      static_cast<size_t>(direct_frames) * bytes_per_frame_;
  result.bytes_consumed += direct_bytes;
  result.frame_count += direct_frames;

  if (result.frame_count < max_output_frames) {
    const std::span<const uint8_t> trailing = remaining.subspan(direct_bytes);
    if (trailing.size() >= bytes_per_frame_) {
      result.status = PcmDecodeStatus::kInvalid;
      result.diagnostic = "Decoder failed to consume available complete frames.";
      return result;
    }
    partial_frame_bytes_.insert(partial_frame_bytes_.end(), trailing.begin(),
                                trailing.end());
    result.bytes_consumed += trailing.size();
  }

  if (result.frame_count > 0) {
    result.status = PcmDecodeStatus::kDecoded;
  } else if (result.bytes_consumed == 0 && !bytes.empty()) {
    result.status = PcmDecodeStatus::kBackpressured;
  }
  return result;
}

TypeValidationResult PcmByteStreamDecoder::Finish() const {
  if (!descriptor_validation_.ok()) {
    return descriptor_validation_;
  }
  if (!partial_frame_bytes_.empty()) {
    return {TypeValidationStatus::kInvalidArgument,
            "PCM byte stream ended with an incomplete frame."};
  }
  return {};
}

void PcmByteStreamDecoder::DecodeFrame(
    std::span<const uint8_t> bytes,
    std::vector<int16_t>* samples) const {
  for (uint32_t channel = 0; channel < descriptor_.channel_count; ++channel) {
    const size_t offset = static_cast<size_t>(channel) * sizeof(int16_t);
    const uint16_t value = static_cast<uint16_t>(bytes[offset]) |
                           static_cast<uint16_t>(bytes[offset + 1]) << 8;
    samples->push_back(std::bit_cast<int16_t>(value));
  }
}

}  // namespace speech_harness
