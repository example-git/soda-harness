#include "tools/speech_harness/soda_profile_resources.h"

#include <algorithm>
#include <array>
#include <string_view>
#include <utility>

#include "base/containers/flat_set.h"
#include "base/files/file_enumerator.h"
#include "base/files/file_util.h"
#include "base/json/json_reader.h"
#include "base/strings/string_util.h"

namespace speech_harness {
namespace {

// This is the non-ChromeOS portion of components/soda/constants.h's
// kLanguageComponentConfigs, in the same order. Subtag matching deliberately
// returns the first desktop component for a language, just as Chromium does.
struct DesktopLanguageConfig {
  std::string_view language;
  std::string_view config_path_pref;
};

constexpr std::array<DesktopLanguageConfig, 17> kDesktopSodaLanguages = {{
    {"en-US", "accessibility.captions.soda_en_us_config_path"},
    {"de-DE", "accessibility.captions.soda_de_de_config_path"},
    {"es-ES", "accessibility.captions.soda_es_es_config_path"},
    {"fr-FR", "accessibility.captions.soda_fr_fr_config_path"},
    {"it-IT", "accessibility.captions.soda_it_it_config_path"},
    {"ja-JP", "accessibility.captions.soda_ja_jp_config_path"},
    {"hi-IN", "accessibility.captions.soda_hi_in_config_path"},
    {"pt-BR", "accessibility.captions.soda_pt_br_config_path"},
    {"id-ID", "accessibility.captions.soda_id_id_config_path"},
    {"ko-KR", "accessibility.captions.soda_ko_kr_config_path"},
    {"pl-PL", "accessibility.captions.soda_pl_pl_config_path"},
    {"ru-RU", "accessibility.captions.soda_ru_ru_config_path"},
    {"th-TH", "accessibility.captions.soda_th_th_config_path"},
    {"tr-TR", "accessibility.captions.soda_tr_tr_config_path"},
    {"vi-VN", "accessibility.captions.soda_vi_vn_config_path"},
    {"cmn-Hans-CN", "accessibility.captions.soda_zh_cn_config_path"},
    {"cmn-Hant-TW", "accessibility.captions.soda_zh_tw_config_path"},
}};

constexpr std::array<std::string_view, 5> kGasrSodaLanguages = {
    "en-US", "ja-JP", "es-ES", "fr-FR", "ko-KR"};

struct VersionedPath {
  std::string version;
  base::FilePath path;
};

bool ConsumeResourceBytes(std::string_view value, size_t* total_bytes) {
  if (value.size() > kMaxSodaResourcePathBytes - *total_bytes) {
    return false;
  }
  *total_bytes += value.size();
  return true;
}

bool ConsumeResourcePath(const base::FilePath& path, size_t* total_bytes) {
  return ConsumeResourceBytes(path.AsUTF8Unsafe(), total_bytes);
}

std::string LanguageSubtag(std::string_view language) {
  const size_t separator = language.find('-');
  return base::ToLowerASCII(language.substr(0, separator));
}

std::optional<std::string> CanonicalDesktopLanguage(
    std::string_view requested_language) {
  const std::string lowered = base::ToLowerASCII(requested_language);
  if (lowered == "zh-cn" || lowered == "zh-hans-cn" ||
      lowered == "cmn-hans-cn") {
    return std::string("cmn-Hans-CN");
  }
  if (lowered == "zh-tw" || lowered == "zh-hant-tw" ||
      lowered == "cmn-hant-tw") {
    return std::string("cmn-Hant-TW");
  }
  const std::string requested_subtag = LanguageSubtag(requested_language);
  if (requested_subtag == "cmn") {
    return std::nullopt;
  }

  for (const DesktopLanguageConfig& supported : kDesktopSodaLanguages) {
    if (LanguageSubtag(supported.language) == requested_subtag) {
      return std::string(supported.language);
    }
  }
  return std::nullopt;
}

std::optional<base::FilePath> FindLanguageDirectory(
    const base::FilePath& language_root,
    std::string_view canonical_language) {
  std::optional<base::FilePath> matching_path;
  base::FileEnumerator languages(language_root, false,
                                 base::FileEnumerator::DIRECTORIES);
  for (base::FilePath path = languages.Next(); !path.empty();
       path = languages.Next()) {
    if (!base::EqualsCaseInsensitiveASCII(path.BaseName().AsUTF8Unsafe(),
                                          canonical_language)) {
      continue;
    }
    if (matching_path.has_value()) {
      return std::nullopt;
    }
    matching_path = std::move(path);
  }
  return matching_path;
}

std::optional<VersionedPath> FindNewestVersionedDirectory(
    const base::FilePath& root,
    const base::FilePath& required_relative_path) {
  std::optional<VersionedPath> newest;
  base::FileEnumerator entries(root, false, base::FileEnumerator::DIRECTORIES);
  for (base::FilePath entry = entries.Next(); !entry.empty();
       entry = entries.Next()) {
    if (!base::PathExists(entry.Append(required_relative_path))) {
      continue;
    }
    // Chromium's component fallback helpers intentionally use lexicographic
    // FilePath order to mirror Component Updater, not semantic versions.
    if (!newest || newest->path < entry) {
      newest = VersionedPath{entry.BaseName().AsUTF8Unsafe(), std::move(entry)};
    }
  }
  return newest;
}

std::optional<DiscoveredSodaResources> DiscoverFromLocalState(
    const base::FilePath& component_root,
    std::string_view canonical_primary,
    bool include_other_languages,
    bool* local_state_present) {
  const base::FilePath local_state_path = component_root.AppendASCII("Local State");
  *local_state_present = base::PathExists(local_state_path);
  if (!*local_state_present) {
    return std::nullopt;
  }

  std::string serialized;
  if (!base::ReadFileToStringWithMaxSize(local_state_path, &serialized,
                                          4 * 1024 * 1024)) {
    return std::nullopt;
  }
  std::optional<base::DictValue> value =
      base::JSONReader::ReadDict(serialized, base::JSON_PARSE_RFC);
  if (!value) {
    return std::nullopt;
  }
  const base::DictValue& prefs = *value;
  const std::string* library_text = prefs.FindStringByDottedPath(
      "accessibility.captions.soda_binary_path");
  const base::ListValue* registered = prefs.FindListByDottedPath(
      "accessibility.captions.soda_registered_language_packs");
  if (!library_text || !registered) {
    return std::nullopt;
  }

  const base::FilePath library = base::FilePath::FromUTF8Unsafe(*library_text);
  if (!library.IsAbsolute() || !component_root.IsParent(library) ||
      !base::PathExists(library)) {
    return std::nullopt;
  }

  base::flat_set<std::string> registered_languages;
  for (const base::Value& entry : *registered) {
    if (!entry.is_string()) {
      return std::nullopt;
    }
    registered_languages.insert(base::ToLowerASCII(entry.GetString()));
  }

  DiscoveredSodaResources discovered;
  discovered.canonical_primary_language = std::string(canonical_primary);
  discovered.resources.library_path = library;
  discovered.library_version =
      library.DirName().DirName().BaseName().AsUTF8Unsafe();
  size_t resource_bytes = 0;
  if (!ConsumeResourcePath(library, &resource_bytes)) {
    return std::nullopt;
  }

  for (const DesktopLanguageConfig& config : kDesktopSodaLanguages) {
    if (!include_other_languages && !base::EqualsCaseInsensitiveASCII(
                                        config.language, canonical_primary)) {
      continue;
    }
    if (!registered_languages.contains(base::ToLowerASCII(config.language))) {
      continue;
    }
    const std::string* model_text =
        prefs.FindStringByDottedPath(config.config_path_pref);
    if (!model_text) {
      continue;
    }
    const base::FilePath model = base::FilePath::FromUTF8Unsafe(*model_text);
    if (!model.IsAbsolute() || !component_root.IsParent(model) ||
        !base::PathExists(model) ||
        !ConsumeResourceBytes(config.language, &resource_bytes) ||
        !ConsumeResourcePath(model, &resource_bytes)) {
      return std::nullopt;
    }
    discovered.resources.language_model_paths.emplace(
        std::string(config.language), model);
    if (base::EqualsCaseInsensitiveASCII(config.language,
                                         canonical_primary)) {
      discovered.language_pack_version =
          model.DirName().BaseName().AsUTF8Unsafe();
    }
  }

  if (!discovered.resources.language_model_paths.contains(
          std::string(canonical_primary))) {
    return std::nullopt;
  }
  return discovered;
}

}  // namespace

bool IsGasrSodaRoot(const base::FilePath& root) {
  return base::PathExists(root.AppendASCII("libsoda.so")) &&
         base::DirectoryExists(root.AppendASCII("SODAModels"));
}

std::optional<DiscoveredSodaResources> DiscoverSodaResourcesFromGasrRoot(
    const base::FilePath& gasr_root,
    const std::string& primary_language,
    bool include_other_languages) {
  const std::optional<std::string> canonical_primary =
      CanonicalDesktopLanguage(primary_language);
  if (!canonical_primary || !IsGasrSodaRoot(gasr_root) ||
      std::ranges::find(kGasrSodaLanguages, *canonical_primary) ==
          kGasrSodaLanguages.end()) {
    return std::nullopt;
  }

  const base::FilePath library_path = gasr_root.AppendASCII("libsoda.so");
  size_t resource_bytes = 0;
  if (!ConsumeResourcePath(library_path, &resource_bytes)) {
    return std::nullopt;
  }

  DiscoveredSodaResources discovered;
  discovered.canonical_primary_language = *canonical_primary;
  discovered.resources.library_path = library_path;
  for (std::string_view language : kGasrSodaLanguages) {
    if (!include_other_languages && language != *canonical_primary) {
      continue;
    }
    const base::FilePath model_path =
        language == "en-US"
            ? gasr_root.AppendASCII("SODAModels")
            : gasr_root.AppendASCII("SODAMultilangModels")
                  .AppendASCII(language);
    if (!base::DirectoryExists(model_path) ||
        !ConsumeResourceBytes(language, &resource_bytes) ||
        !ConsumeResourcePath(model_path, &resource_bytes)) {
      return std::nullopt;
    }
    discovered.resources.language_model_paths.emplace(std::string(language),
                                                       model_path);
  }
  discovered.library_version = "gasr";
  discovered.language_pack_version = "gasr";
  return discovered;
}

std::optional<DiscoveredSodaResources> DiscoverSodaResourcesFromComponentRoot(
    const base::FilePath& component_root,
    const std::string& primary_language,
    bool include_other_languages) {
  const std::optional<std::string> canonical_primary =
      CanonicalDesktopLanguage(primary_language);
  if (!canonical_primary) {
    return std::nullopt;
  }

  bool local_state_present = false;
  std::optional<DiscoveredSodaResources> local_state = DiscoverFromLocalState(
      component_root, *canonical_primary, include_other_languages,
      &local_state_present);
  if (local_state_present) {
    return local_state;
  }

  const auto library = FindNewestVersionedDirectory(
      component_root.AppendASCII("SODA"),
      base::FilePath(FILE_PATH_LITERAL("SODAFiles/libsoda.so")));
  const base::FilePath language_root =
      component_root.AppendASCII("SODALanguagePacks");
  const std::optional<base::FilePath> primary_language_path =
      FindLanguageDirectory(language_root, *canonical_primary);
  const auto primary_pack =
      primary_language_path
          ? FindNewestVersionedDirectory(
                *primary_language_path,
                base::FilePath(FILE_PATH_LITERAL("SODAModels")))
          : std::nullopt;
  if (!library || !primary_pack) {
    return std::nullopt;
  }

  DiscoveredSodaResources discovered;
  discovered.canonical_primary_language = *canonical_primary;
  discovered.resources.library_path =
      library->path.Append(FILE_PATH_LITERAL("SODAFiles/libsoda.so"));
  const base::FilePath primary_model_path =
      primary_pack->path.Append(FILE_PATH_LITERAL("SODAModels"));
  size_t resource_bytes = 0;
  if (!ConsumeResourcePath(discovered.resources.library_path, &resource_bytes) ||
      !ConsumeResourceBytes(*canonical_primary, &resource_bytes) ||
      !ConsumeResourcePath(primary_model_path, &resource_bytes)) {
    return std::nullopt;
  }
  discovered.resources.language_model_paths.emplace(*canonical_primary,
                                                     primary_model_path);
  discovered.library_version = library->version;
  discovered.language_pack_version = primary_pack->version;

  if (!include_other_languages) {
    return discovered;
  }

  base::flat_set<std::string> normalized_languages;
  normalized_languages.insert(base::ToLowerASCII(*canonical_primary));
  for (const DesktopLanguageConfig& config : kDesktopSodaLanguages) {
    const std::string_view supported = config.language;
    if (base::EqualsCaseInsensitiveASCII(supported, *canonical_primary)) {
      continue;
    }
    const std::optional<base::FilePath> language_path =
        FindLanguageDirectory(language_root, supported);
    if (!language_path) {
      continue;
    }
    const auto pack = FindNewestVersionedDirectory(
        *language_path, base::FilePath(FILE_PATH_LITERAL("SODAModels")));
    if (!pack) {
      continue;
    }
    const std::string language(supported);
    const std::string normalized_language = base::ToLowerASCII(language);
    if (!normalized_languages.insert(normalized_language).second ||
        discovered.resources.language_model_paths.size() >=
            kMaxSodaLanguageModelCount) {
      return std::nullopt;
    }
    const base::FilePath model_path =
        pack->path.Append(FILE_PATH_LITERAL("SODAModels"));
    if (!ConsumeResourceBytes(language, &resource_bytes) ||
        !ConsumeResourcePath(model_path, &resource_bytes)) {
      return std::nullopt;
    }
    discovered.resources.language_model_paths.emplace(language, model_path);
  }
  return discovered;
}

std::optional<DiscoveredSodaResources> DiscoverSodaResourcesFromProfile(
    const base::FilePath& component_root,
    const std::string& language) {
  return DiscoverSodaResourcesFromComponentRoot(
      component_root, language, /*include_other_languages=*/false);
}

}  // namespace speech_harness
