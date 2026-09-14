#ifndef TOOLS_SPEECH_HARNESS_SODA_RECOGNITION_BACKEND_H_
#define TOOLS_SPEECH_HARNESS_SODA_RECOGNITION_BACKEND_H_

#include <memory>
#include <string>

#include "base/functional/callback.h"
#include "tools/speech_harness/recognition_backend.h"
#include "tools/speech_harness/soda_backend_config.h"
#include "tools/speech_harness/soda_library_client.h"

namespace speech_harness {

using SodaNativeClientFactory =
    base::RepeatingCallback<std::unique_ptr<SodaNativeClient>(
        const base::FilePath& library_path)>;

TypeValidationResult PreflightSodaRecognitionBackend(
    const SodaBackendSelection& selection,
    const std::string& primary_language);

TypeValidationResult PreflightSodaRecognitionBackendForTesting(
    const SodaBackendSelection& selection,
    const std::string& primary_language,
    SodaNativeClientFactory native_client_factory);

std::unique_ptr<RecognitionBackend> CreateSodaRecognitionBackend(
    SodaBackendSelection selection);

std::unique_ptr<RecognitionBackend> CreateSodaRecognitionBackendForTesting(
    SodaBackendSelection selection,
    SodaNativeClientFactory native_client_factory);

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_SODA_RECOGNITION_BACKEND_H_
