#ifndef TOOLS_SPEECH_HARNESS_SODA_BACKEND_CONFIG_H_
#define TOOLS_SPEECH_HARNESS_SODA_BACKEND_CONFIG_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "base/containers/flat_map.h"
#include "base/files/file_path.h"
#include "base/time/time.h"

namespace speech_harness {

inline constexpr size_t kMaxSodaLanguageModelCount = 32;
inline constexpr size_t kMaxSodaResourcePathBytes = 64 * 1024;

enum class SodaRuntimeKind {
  kLinuxDesktop,
  kGasrChromeOs,
};

struct SodaBackendResources {
  base::FilePath library_path;
  base::flat_map<std::string, base::FilePath> language_model_paths;
  std::optional<base::FilePath> config_template_path;
};

struct SodaBackendSelection {
  base::FilePath component_root;
  SodaRuntimeKind runtime = SodaRuntimeKind::kLinuxDesktop;
  std::optional<base::FilePath> config_template_path;
  std::optional<std::string> api_key;
  uint64_t max_submission_frames = 4096;
  base::TimeDelta submission_credit_delay;
  size_t max_native_callback_events = 64;
  size_t max_native_callback_bytes = 256 * 1024;
  // Linux desktop Live Caption disables explicit language-identification
  // events while allowing SODA to use every registered desktop model.
  bool enable_language_identification = false;
  bool allow_multilingual = true;
  bool enable_speaker_change_detection = false;
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_SODA_BACKEND_CONFIG_H_
