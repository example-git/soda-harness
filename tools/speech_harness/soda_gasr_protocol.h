#ifndef TOOLS_SPEECH_HARNESS_SODA_GASR_PROTOCOL_H_
#define TOOLS_SPEECH_HARNESS_SODA_GASR_PROTOCOL_H_

#include <cstdint>

namespace speech_harness {

enum class GasrCommand : uint32_t {
  kInitialize = 1,
  kStart = 2,
  kAddAudio = 3,
  kMarkDone = 4,
  kDelete = 5,
};

enum class GasrResponse : uint32_t {
  kInitialized = 1,
  kEvent = 2,
};

struct GasrWireHeader {
  uint32_t type;
  uint32_t size;
};

constexpr uint32_t kMaximumGasrConfigBytes = 8 * 1024 * 1024;
constexpr uint32_t kMaximumGasrAudioBytes = 1024 * 1024;
constexpr uint32_t kMaximumGasrEventBytes = 8 * 1024 * 1024;

static_assert(sizeof(GasrWireHeader) == 8);

}

#endif
