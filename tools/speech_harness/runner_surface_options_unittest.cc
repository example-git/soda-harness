#include "tools/speech_harness/runner_surface_options.h"

#include <array>
#include <iostream>
#include <span>
#include <string_view>

namespace speech_harness {
namespace {

#define TEST_CHECK(condition)                                                \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::cerr << __func__ << ":" << __LINE__ << ": check failed: "       \
                << #condition << std::endl;                                  \
      return false;                                                          \
    }                                                                        \
  } while (false)

bool DefaultRemainsRawOnly() {
  const std::array<std::string_view, 2> arguments = {
      "--backend=soda", "--pcm=/audio.pcm"};
  RunnerSurfaceOptionsParseResult result =
      ParseRunnerSurfaceOptions(arguments);
  TEST_CHECK(result.validation.ok());
  TEST_CHECK(result.options.surfaces.size() == 1);
  TEST_CHECK(result.options.surfaces[0] == RunnerSurfaceKind::kRaw);
  TEST_CHECK(!result.options.target_language.has_value());
  TEST_CHECK(!result.options.translator_program.has_value());
  return true;
}

bool RepeatedConcurrentSurfacesPreserveSelection() {
  const std::array<std::string_view, 7> arguments = {
      "--surface=raw",
      "--surface=caption",
      "--surface=translated",
      "--target-language=es",
      "--translator=process",
      "--translator-program=/opt/translator",
      "--translator-config=/etc/translator.conf",
  };
  RunnerSurfaceOptionsParseResult result =
      ParseRunnerSurfaceOptions(arguments);
  TEST_CHECK(result.validation.ok());
  TEST_CHECK(result.options.surfaces.size() == 3);
  TEST_CHECK(result.options.surfaces[0] == RunnerSurfaceKind::kRaw);
  TEST_CHECK(result.options.surfaces[1] == RunnerSurfaceKind::kCaption);
  TEST_CHECK(result.options.surfaces[2] ==
             RunnerSurfaceKind::kTranslatedCaption);
  TEST_CHECK(result.options.target_language == "es");
  TEST_CHECK(result.options.translator_program ==
             base::FilePath("/opt/translator"));
  TEST_CHECK(result.options.translator_config ==
             base::FilePath("/etc/translator.conf"));
  return true;
}

bool CommaSeparatedCaptionAndTranslatedAreAccepted() {
  const std::array<std::string_view, 4> arguments = {
      "--surface=caption,translated", "--target-language=de",
      "--translator=process", "--translator-program=/bin/provider"};
  RunnerSurfaceOptionsParseResult result =
      ParseRunnerSurfaceOptions(arguments);
  TEST_CHECK(result.validation.ok());
  TEST_CHECK(result.options.surfaces.size() == 2);
  TEST_CHECK(result.options.surfaces[0] == RunnerSurfaceKind::kCaption);
  TEST_CHECK(result.options.surfaces[1] ==
             RunnerSurfaceKind::kTranslatedCaption);
  return true;
}

bool SurfaceListsRejectMalformedOrDuplicateEntries() {
  const std::array<std::string_view, 5> malformed = {
      "--surface", "--surface=", "--surface=raw,",
      "--surface=unknown", "--surface=raw,raw"};
  for (std::string_view argument : malformed) {
    const std::array<std::string_view, 1> arguments = {argument};
    TEST_CHECK(!ParseRunnerSurfaceOptions(arguments).validation.ok());
  }
  return true;
}

bool TranslatedSurfaceRequiresTargetAndRealProvider() {
  const std::array<std::string_view, 1> missing_all = {
      "--surface=translated"};
  TEST_CHECK(!ParseRunnerSurfaceOptions(missing_all).validation.ok());

  const std::array<std::string_view, 4> identity = {
      "--surface=translated", "--target-language=es",
      "--translator=identity", "--translator-program=/bin/provider"};
  TEST_CHECK(!ParseRunnerSurfaceOptions(identity).validation.ok());

  const std::array<std::string_view, 3> missing_program = {
      "--surface=translated", "--target-language=es",
      "--translator=process"};
  TEST_CHECK(!ParseRunnerSurfaceOptions(missing_program).validation.ok());

  const std::array<std::string_view, 4> invalid_target = {
      "--surface=translated", "--target-language=not_a_language",
      "--translator=process", "--translator-program=/bin/provider"};
  TEST_CHECK(!ParseRunnerSurfaceOptions(invalid_target).validation.ok());

  const std::array<std::string_view, 4> relative_program = {
      "--surface=translated", "--target-language=es",
      "--translator=process", "--translator-program=provider"};
  TEST_CHECK(!ParseRunnerSurfaceOptions(relative_program).validation.ok());
  return true;
}

bool TranslationOptionsAreRejectedWithoutTranslatedSurface() {
  for (std::string_view option : {
           "--target-language=es",
           "--translator=process",
           "--translator-program=/bin/provider",
           "--translator-config=/etc/provider.conf",
       }) {
    const std::array<std::string_view, 2> arguments = {
        "--surface=caption", option};
    TEST_CHECK(!ParseRunnerSurfaceOptions(arguments).validation.ok());
  }
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"DefaultRemainsRawOnly", &DefaultRemainsRawOnly},
      {"RepeatedConcurrentSurfacesPreserveSelection",
       &RepeatedConcurrentSurfacesPreserveSelection},
      {"CommaSeparatedCaptionAndTranslatedAreAccepted",
       &CommaSeparatedCaptionAndTranslatedAreAccepted},
      {"SurfaceListsRejectMalformedOrDuplicateEntries",
       &SurfaceListsRejectMalformedOrDuplicateEntries},
      {"TranslatedSurfaceRequiresTargetAndRealProvider",
       &TranslatedSurfaceRequiresTargetAndRealProvider},
      {"TranslationOptionsAreRejectedWithoutTranslatedSurface",
       &TranslationOptionsAreRejectedWithoutTranslatedSurface},
  };
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      return 1;
    }
  }
  std::cout << "Passed " << std::size(tests)
            << " runner surface option tests." << std::endl;
  return 0;
}

}  // namespace
}  // namespace speech_harness

int main() {
  return speech_harness::RunTests();
}
