#ifndef TOOLS_SPEECH_HARNESS_EXTERNAL_PROCESS_TRANSLATOR_H_
#define TOOLS_SPEECH_HARNESS_EXTERNAL_PROCESS_TRANSLATOR_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <string>

#include "base/files/file_path.h"
#include "base/functional/callback.h"
#include "base/memory/scoped_refptr.h"
#include "base/sequence_checker.h"
#include "base/time/time.h"
#include "tools/speech_harness/translator.h"

namespace base {
class SequencedTaskRunner;
}

namespace speech_harness {

struct ExternalProcessTranslatorOptions {
  base::FilePath program;
  std::optional<base::FilePath> config_path;
  size_t max_pending_requests = 32;
  size_t max_pending_bytes = 4 * 1024 * 1024;
  size_t max_wire_message_bytes = 2 * 1024 * 1024;
  size_t max_stderr_bytes = 16 * 1024;
  base::TimeDelta startup_timeout = base::Seconds(5);
  base::TimeDelta shutdown_timeout = base::Seconds(1);
  base::TimeDelta stale_response_timeout = base::Seconds(1);
};

enum class ExternalProcessTranslatorPrepareStatus {
  kPrepared,
  kInvalidOptions,
  kLaunchFailed,
  kHandshakeFailed,
  kCancelled,
};

struct ExternalProcessTranslatorPrepareResult {
  ExternalProcessTranslatorPrepareStatus status =
      ExternalProcessTranslatorPrepareStatus::kInvalidOptions;
  std::string diagnostic;

  bool ok() const {
    return status == ExternalProcessTranslatorPrepareStatus::kPrepared;
  }
};

TypeValidationResult ValidateExternalProcessTranslatorOptions(
    const ExternalProcessTranslatorOptions& options);

struct ExternalProcessTranslatorPrepareCompletion;
struct ExternalProcessTranslatorSharedState;
class ExternalProcessTranslatorWorkerProxy;

// A production Translator adapter for one explicitly configured, persistent
// provider process. The child speaks the bounded length-prefixed version 1
// protocol on stdin/stdout. Process launch, pipe I/O, and bounded shutdown run
// on io_task_runner. A single bounded process-wide reaper handles only the
// exceptional case where SIGKILL does not become waitable within that shutdown
// bound. Translate() and Cancel() remain nonblocking.
class ExternalProcessTranslator final : public Translator {
 public:
  using PrepareCallback =
      base::OnceCallback<void(ExternalProcessTranslatorPrepareResult)>;

  ExternalProcessTranslator(
      ExternalProcessTranslatorOptions options,
      scoped_refptr<base::SequencedTaskRunner> io_task_runner);
  ExternalProcessTranslator(const ExternalProcessTranslator&) = delete;
  ExternalProcessTranslator& operator=(const ExternalProcessTranslator&) =
      delete;
  ~ExternalProcessTranslator() override;

  TypeValidationResult configuration_validation() const;

  // Launches the provider and completes its version/capacity handshake before
  // reporting prepared. The callback is always posted back to the construction
  // sequence. Prepare may be called exactly once.
  void Prepare(PrepareCallback callback);

  TranslationSubmitResult Translate(
      TranslationRequest request,
      TranslationCallback callback) override;
  void Cancel(TranslationRequestToken token) override;

  size_t pending_request_count_for_testing() const;
  size_t retained_bytes_for_testing() const;

 private:
  const scoped_refptr<base::SequencedTaskRunner> owner_task_runner_;
  TypeValidationResult configuration_validation_;
  std::shared_ptr<ExternalProcessTranslatorPrepareCompletion>
      prepare_completion_;
  std::shared_ptr<ExternalProcessTranslatorSharedState> state_;
  std::unique_ptr<ExternalProcessTranslatorWorkerProxy> worker_;
  bool prepare_called_ = false;

  SEQUENCE_CHECKER(sequence_checker_);
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_EXTERNAL_PROCESS_TRANSLATOR_H_
