#ifndef TOOLS_SPEECH_HARNESS_TRANSLATOR_H_
#define TOOLS_SPEECH_HARNESS_TRANSLATOR_H_

#include "base/functional/callback.h"
#include "tools/speech_harness/translation_types.h"

namespace speech_harness {

using TranslationCallback =
    base::OnceCallback<void(TranslationRequestToken, TranslationResult)>;

// Backend-neutral asynchronous text translator. Translation is downstream of
// recognition and caption text: it receives no PCM and owns no recognition
// lifecycle authority.
class Translator {
 public:
  Translator() = default;
  Translator(const Translator&) = delete;
  Translator& operator=(const Translator&) = delete;
  virtual ~Translator() = default;

  // Nonblocking. For kAccepted, callback is invoked at most once and never
  // inline before Translate() returns. It may still run after Cancel() or
  // Translator destruction, so the callback target must have independent
  // lifetime safety and reject stale tokens and generations.
  virtual TranslationSubmitResult Translate(
      TranslationRequest request,
      TranslationCallback callback) = 0;

  // Advisory and nonblocking. Cancellation never grants recognition control,
  // and a translator is permitted to deliver an already-racing callback.
  virtual void Cancel(TranslationRequestToken token) = 0;
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_TRANSLATOR_H_
