#ifndef TOOLS_SPEECH_HARNESS_RUNNER_SURFACE_OPTIONS_H_
#define TOOLS_SPEECH_HARNESS_RUNNER_SURFACE_OPTIONS_H_

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/files/file_path.h"
#include "tools/speech_harness/streaming_types.h"

namespace speech_harness {

enum class RunnerSurfaceKind {
  kRaw,
  kCaption,
  kTranslatedCaption,
};

struct RunnerSurfaceOptions {
  std::vector<RunnerSurfaceKind> surfaces;
  std::optional<std::string> target_language;
  std::optional<base::FilePath> translator_program;
  std::optional<base::FilePath> translator_config;
};

struct RunnerSurfaceOptionsParseResult {
  TypeValidationResult validation;
  RunnerSurfaceOptions options;
};

// Parses only the text-surface and translator switches from raw argv tokens.
// Raw argv is required because base::CommandLine intentionally collapses
// repeated switch names, while --surface may be repeated. Other arguments are
// ignored and remain owned by the runner's existing backend/source parser.
RunnerSurfaceOptionsParseResult ParseRunnerSurfaceOptions(
    std::span<const std::string_view> arguments);

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_RUNNER_SURFACE_OPTIONS_H_
