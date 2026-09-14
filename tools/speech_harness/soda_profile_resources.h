#ifndef TOOLS_SPEECH_HARNESS_SODA_PROFILE_RESOURCES_H_
#define TOOLS_SPEECH_HARNESS_SODA_PROFILE_RESOURCES_H_

#include <optional>
#include <string>

#include "base/files/file_path.h"
#include "tools/speech_harness/soda_backend_config.h"

namespace speech_harness {

struct DiscoveredSodaResources {
  SodaBackendResources resources;
  std::string canonical_primary_language;
  std::string library_version;
  std::string language_pack_version;
};

// Discovers the Linux desktop SODA component layout. Requested languages are
// canonicalized against Chromium's desktop language-pack set; ChromeOS-only
// packs and arbitrary BCP-47 directories are never advertised.
std::optional<DiscoveredSodaResources> DiscoverSodaResourcesFromComponentRoot(
    const base::FilePath& component_root,
    const std::string& primary_language,
    bool include_other_languages);

std::optional<DiscoveredSodaResources> DiscoverSodaResourcesFromGasrRoot(
    const base::FilePath& gasr_root,
    const std::string& primary_language,
    bool include_other_languages);

bool IsGasrSodaRoot(const base::FilePath& root);

// Legacy SODA-only compatibility alias. The path is a component root, not a
// Chrome profile subdirectory.
std::optional<DiscoveredSodaResources> DiscoverSodaResourcesFromProfile(
    const base::FilePath& component_root,
    const std::string& language);

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_SODA_PROFILE_RESOURCES_H_
