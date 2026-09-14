#include "tools/speech_harness/runner_surface_options.h"

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "base/strings/string_util.h"

namespace speech_harness {
namespace {

constexpr std::string_view kSurfacePrefix = "--surface=";
constexpr std::string_view kTargetLanguagePrefix = "--target-language=";
constexpr std::string_view kTranslatorPrefix = "--translator=";
constexpr std::string_view kTranslatorProgramPrefix =
    "--translator-program=";
constexpr std::string_view kTranslatorConfigPrefix = "--translator-config=";

RunnerSurfaceOptionsParseResult Invalid(std::string diagnostic) {
  return {{TypeValidationStatus::kInvalidArgument, std::move(diagnostic)}, {}};
}

bool IsMalformedBareSwitch(std::string_view argument,
                           std::string_view switch_name) {
  const std::string bare = "--" + std::string(switch_name);
  return argument == bare;
}

bool SetSingleton(std::optional<std::string>* destination,
                  std::string_view value) {
  if (destination->has_value() || value.empty() ||
      !base::IsStringUTF8(value)) {
    return false;
  }
  *destination = std::string(value);
  return true;
}

std::optional<RunnerSurfaceKind> ParseSurfaceKind(std::string_view value) {
  if (value == "raw") {
    return RunnerSurfaceKind::kRaw;
  }
  if (value == "caption") {
    return RunnerSurfaceKind::kCaption;
  }
  if (value == "translated") {
    return RunnerSurfaceKind::kTranslatedCaption;
  }
  return std::nullopt;
}

bool HasSurface(const std::vector<RunnerSurfaceKind>& surfaces,
                RunnerSurfaceKind kind) {
  return std::ranges::find(surfaces, kind) != surfaces.end();
}

}  // namespace

RunnerSurfaceOptionsParseResult ParseRunnerSurfaceOptions(
    std::span<const std::string_view> arguments) {
  RunnerSurfaceOptions options;
  std::optional<std::string> target_language;
  std::optional<std::string> translator;
  std::optional<std::string> translator_program;
  std::optional<std::string> translator_config;

  for (std::string_view argument : arguments) {
    if (IsMalformedBareSwitch(argument, "surface") ||
        IsMalformedBareSwitch(argument, "target-language") ||
        IsMalformedBareSwitch(argument, "translator") ||
        IsMalformedBareSwitch(argument, "translator-program") ||
        IsMalformedBareSwitch(argument, "translator-config")) {
      return Invalid("Text-surface switches require a nonempty '=VALUE'.");
    }

    if (argument.starts_with(kSurfacePrefix)) {
      std::string_view remaining = argument.substr(kSurfacePrefix.size());
      if (remaining.empty()) {
        return Invalid("At least one nonempty text surface is required.");
      }
      while (true) {
        const size_t separator = remaining.find(',');
        const std::string_view token = remaining.substr(0, separator);
        const std::optional<RunnerSurfaceKind> kind = ParseSurfaceKind(token);
        if (!kind.has_value()) {
          return Invalid(
              "Text surface must be raw, caption, or translated.");
        }
        if (HasSurface(options.surfaces, *kind)) {
          return Invalid("Each text surface may be selected only once.");
        }
        options.surfaces.push_back(*kind);
        if (separator == std::string_view::npos) {
          break;
        }
        remaining.remove_prefix(separator + 1);
        if (remaining.empty()) {
          return Invalid("Text-surface lists cannot contain empty entries.");
        }
      }
      continue;
    }
    if (argument.starts_with(kTargetLanguagePrefix)) {
      if (!SetSingleton(&target_language,
                        argument.substr(kTargetLanguagePrefix.size()))) {
        return Invalid(
            "Target language must be one unique nonempty UTF-8 value.");
      }
      continue;
    }
    if (argument.starts_with(kTranslatorProgramPrefix)) {
      if (!SetSingleton(&translator_program,
                        argument.substr(kTranslatorProgramPrefix.size()))) {
        return Invalid(
            "Translator program must be one unique nonempty UTF-8 path.");
      }
      continue;
    }
    if (argument.starts_with(kTranslatorConfigPrefix)) {
      if (!SetSingleton(&translator_config,
                        argument.substr(kTranslatorConfigPrefix.size()))) {
        return Invalid(
            "Translator config must be one unique nonempty UTF-8 path.");
      }
      continue;
    }
    if (argument.starts_with(kTranslatorPrefix)) {
      if (!SetSingleton(&translator,
                        argument.substr(kTranslatorPrefix.size()))) {
        return Invalid(
            "Translator provider must be one unique nonempty value.");
      }
    }
  }

  if (options.surfaces.empty()) {
    options.surfaces.push_back(RunnerSurfaceKind::kRaw);
  }
  const bool translated =
      HasSurface(options.surfaces, RunnerSurfaceKind::kTranslatedCaption);
  if (!translated) {
    if (target_language.has_value() || translator.has_value() ||
        translator_program.has_value() || translator_config.has_value()) {
      return Invalid(
          "Translation options require the translated text surface.");
    }
    return {{}, std::move(options)};
  }

  if (!target_language.has_value() ||
      !ValidateLanguageTag(*target_language).ok()) {
    return Invalid(
        "Translated output requires a valid --target-language BCP 47 tag.");
  }
  if (!translator.has_value() || *translator != "process") {
    return Invalid(
        "Translated output requires --translator=process; identity "
        "translation is not supported.");
  }
  if (!translator_program.has_value()) {
    return Invalid(
        "Translated output requires an explicit translator program.");
  }

  base::FilePath program =
      base::FilePath::FromUTF8Unsafe(*translator_program);
  if (program.empty() || !program.IsAbsolute()) {
    return Invalid("Translator program must be an absolute path.");
  }
  options.translator_program = std::move(program);
  if (translator_config.has_value()) {
    base::FilePath config =
        base::FilePath::FromUTF8Unsafe(*translator_config);
    if (config.empty() || !config.IsAbsolute()) {
      return Invalid("Translator config must be an absolute path.");
    }
    options.translator_config = std::move(config);
  }
  options.target_language = std::move(target_language);
  return {{}, std::move(options)};
}

}  // namespace speech_harness
