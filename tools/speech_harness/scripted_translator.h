#ifndef TOOLS_SPEECH_HARNESS_SCRIPTED_TRANSLATOR_H_
#define TOOLS_SPEECH_HARNESS_SCRIPTED_TRANSLATOR_H_

#include <memory>
#include <string>
#include <vector>

#include "base/memory/scoped_refptr.h"
#include "tools/speech_harness/translator.h"

namespace base {
class SequencedTaskRunner;
}

namespace speech_harness {

enum class ScriptedTranslationMatchMode {
  kExact,
  kAnyValid,
};

struct ScriptedTranslationExpectation {
  TranslationRequest expected_request;
  TranslationSubmitResult submit_result{TranslationSubmitStatus::kAccepted,
                                        std::nullopt};
  ScriptedTranslationMatchMode match_mode =
      ScriptedTranslationMatchMode::kExact;
};

struct ScriptedTranslatorScript {
  std::vector<ScriptedTranslationExpectation> expectations;
};

struct ScriptedTranslatorPair;

// Thread-safe deterministic controller. Tests choose callback completion order;
// callbacks are posted to the factory-supplied runner and never invoked inline.
// Once posted, a callback is delivered even if the Translator object is then
// destroyed, matching the interface's independently owned callback contract.
class ScriptedTranslatorController {
 public:
  struct State;

  ScriptedTranslatorController(const ScriptedTranslatorController&) = delete;
  ScriptedTranslatorController& operator=(const ScriptedTranslatorController&) =
      delete;
  ~ScriptedTranslatorController();

  bool PostSuccess(TranslationRequestToken token, std::string text);
  bool PostFailure(TranslationRequestToken token, TranslatorFailure failure);

  bool expectations_satisfied() const;
  bool failed() const;
  std::string diagnostic() const;
  size_t pending_request_count() const;
  std::vector<TranslationRequest> requests() const;
  std::vector<TranslationRequestToken> cancellations() const;

 private:
  explicit ScriptedTranslatorController(std::shared_ptr<State> state);

  bool PostResult(TranslationRequestToken token, TranslationResult result);

  const std::shared_ptr<State> state_;

  friend struct ScriptedTranslatorPair;
  friend ScriptedTranslatorPair CreateScriptedTranslator(
      ScriptedTranslatorScript,
      scoped_refptr<base::SequencedTaskRunner>);
};

struct ScriptedTranslatorPair {
  std::unique_ptr<Translator> translator;
  std::shared_ptr<ScriptedTranslatorController> controller;
};

ScriptedTranslatorPair CreateScriptedTranslator(
    ScriptedTranslatorScript script,
    scoped_refptr<base::SequencedTaskRunner> callback_task_runner);

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_SCRIPTED_TRANSLATOR_H_
