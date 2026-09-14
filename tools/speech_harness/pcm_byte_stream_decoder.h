#ifndef TOOLS_SPEECH_HARNESS_PCM_BYTE_STREAM_DECODER_H_
#define TOOLS_SPEECH_HARNESS_PCM_BYTE_STREAM_DECODER_H_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "tools/speech_harness/streaming_types.h"

namespace speech_harness {

enum class PcmDecodeStatus {
  kDecoded,
  kNeedMoreData,
  kBackpressured,
  kInvalid,
};

struct PcmDecodeResult {
  PcmDecodeStatus status = PcmDecodeStatus::kInvalid;
  size_t bytes_consumed = 0;
  uint64_t frame_count = 0;
  std::vector<int16_t> samples;
  std::string diagnostic;
};

class PcmByteStreamDecoder {
 public:
  explicit PcmByteStreamDecoder(PcmStreamDescriptor descriptor);
  PcmByteStreamDecoder(const PcmByteStreamDecoder&) = delete;
  PcmByteStreamDecoder& operator=(const PcmByteStreamDecoder&) = delete;
  ~PcmByteStreamDecoder();

  PcmDecodeResult Decode(std::span<const uint8_t> bytes,
                         uint64_t max_output_frames);
  TypeValidationResult Finish() const;

  size_t partial_byte_count() const { return partial_frame_bytes_.size(); }
  size_t bytes_per_frame() const { return bytes_per_frame_; }

 private:
  void DecodeFrame(std::span<const uint8_t> bytes,
                   std::vector<int16_t>* samples) const;

  PcmStreamDescriptor descriptor_;
  size_t bytes_per_frame_ = 0;
  TypeValidationResult descriptor_validation_;
  std::vector<uint8_t> partial_frame_bytes_;
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_PCM_BYTE_STREAM_DECODER_H_
