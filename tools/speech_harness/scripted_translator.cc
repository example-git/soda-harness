#include "tools/speech_harness/scripted_translator.h"

#include <algorithm>
#include <utility>

#include "base/functional/bind.h"
#include "base/location.h"
#include "base/synchronization/lock.h"
#include "base/task/sequenced_task_runner.h"

namespace speech_harness {
namespace {

TranslatorFailure InternalFailure(std::string diagnostic) {
  return {TranslatorFailureCode::kInternal, false, std::move(diagnostic)};
}

TranslationSubmitResult Rejected(std::string diagnostic) {
  return {TranslationSubmitStatus::kRejected,
          InternalFailure(std::move(diagnostic))};
}

}  // namespace

struct ScriptedTranslatorController::State {
  struct PendingRequest {
    TranslationRequest request;
    TranslationCallback callback;
    bool cancelled = false;
  };

  struct PostedRequest {
    TranslationRequestToken token;
    bool cancelled = false;
    bool delivered = false;
  };

  State(ScriptedTranslatorScript script,
        scoped_refptr<base::SequencedTaskRunner> callback_task_runner)
      : script(std::move(script)),
        callback_task_runner(std::move(callback_task_runner)) {}

  void FailLocked(std::string message) EXCLUSIVE_LOCKS_REQUIRED(lock) {
    if (!failed) {
      failed = true;
      diagnostic = std::move(message);
    }
  }

  ScriptedTranslatorScript script;
  const scoped_refptr<base::SequencedTaskRunner> callback_task_runner;

  mutable base::Lock lock;
  size_t expectation_index GUARDED_BY(lock) = 0;
  std::vector<TranslationRequest> requests GUARDED_BY(lock);
  std::vector<TranslationRequestToken> cancellations GUARDED_BY(lock);
  std::vector<PendingRequest> pending_requests GUARDED_BY(lock);
  std::vector<PostedRequest> posted_requests GUARDED_BY(lock);
  bool translator_alive GUARDED_BY(lock) = true;
  bool failed GUARDED_BY(lock) = false;
  std::string diagnostic GUARDED_BY(lock);
};

namespace {

class ScriptedTranslator final : public Translator {
 public:
  using State = ScriptedTranslatorController::State;

  explicit ScriptedTranslator(
      std::shared_ptr<ScriptedTranslatorController::State> state)
      : state_(std::move(state)) {}

  ~ScriptedTranslator() override {
    base::AutoLock lock(state_->lock);
    state_->translator_alive = false;
    state_->pending_requests.clear();
  }

  TranslationSubmitResult Translate(
      TranslationRequest request,
      TranslationCallback callback) override {
    TypeValidationResult validation = ValidateTranslationRequest(request);
    if (!validation.ok() || !callback) {
      base::AutoLock lock(state_->lock);
      state_->FailLocked(
          validation.ok() ? "Scripted translation callback is missing."
                          : validation.diagnostic);
      return Rejected(state_->diagnostic);
    }

    base::AutoLock lock(state_->lock);
    if (!state_->translator_alive) {
      return {TranslationSubmitStatus::kClosed,
              TranslatorFailure{TranslatorFailureCode::kUnavailable, false,
                                "Scripted translator is closed."}};
    }
    if (state_->expectation_index >= state_->script.expectations.size()) {
      state_->FailLocked(
          "Translation request exceeded the scripted expectation count.");
      return Rejected(state_->diagnostic);
    }

    const ScriptedTranslationExpectation& expectation =
        state_->script.expectations[state_->expectation_index];
    TypeValidationResult result_validation =
        ValidateTranslationSubmitResult(expectation.submit_result);
    if (!result_validation.ok()) {
      state_->FailLocked(result_validation.diagnostic);
      return Rejected(state_->diagnostic);
    }
    if (expectation.match_mode == ScriptedTranslationMatchMode::kExact &&
        request != expectation.expected_request) {
      state_->FailLocked(
          "Translation request did not match the scripted expectation.");
      return Rejected(state_->diagnostic);
    }
    if (std::ranges::any_of(
            state_->requests,
            [&request](const TranslationRequest& previous) {
              return previous.token == request.token;
            })) {
      state_->FailLocked(
          "Translation request token was reused during this translator "
          "instance.");
      return Rejected(state_->diagnostic);
    }

    state_->requests.push_back(request);
    ++state_->expectation_index;
    if (expectation.submit_result.status ==
        TranslationSubmitStatus::kAccepted) {
      state_->pending_requests.push_back(
          {request, std::move(callback), false});
    }
    return expectation.submit_result;
  }

  void Cancel(TranslationRequestToken token) override {
    base::AutoLock lock(state_->lock);
    auto pending = std::ranges::find_if(
        state_->pending_requests,
        [&token](const State::PendingRequest& request) {
          return request.request.token == token;
        });
    if (pending != state_->pending_requests.end()) {
      if (pending->cancelled) {
        state_->FailLocked("Translation request was cancelled more than once.");
        return;
      }
      pending->cancelled = true;
      state_->cancellations.push_back(token);
      return;
    }
    auto posted = std::ranges::find_if(
        state_->posted_requests,
        [&token](const State::PostedRequest& request) {
          return request.token == token;
        });
    if (posted == state_->posted_requests.end()) {
      state_->FailLocked(
          "Cancellation did not match a pending or posted translation request.");
      return;
    }
    if (posted->cancelled) {
      state_->FailLocked("Translation request was cancelled more than once.");
      return;
    }
    // Cancellation is advisory and can race a callback that has already
    // entered its independently owned target. Retain a finite per-script
    // tombstone so that this valid ordering remains observable without
    // treating it as fixture misuse.
    posted->cancelled = true;
    state_->cancellations.push_back(token);
  }

 private:
  const std::shared_ptr<ScriptedTranslatorController::State> state_;
};

}  // namespace

ScriptedTranslatorController::ScriptedTranslatorController(
    std::shared_ptr<State> state)
    : state_(std::move(state)) {}

ScriptedTranslatorController::~ScriptedTranslatorController() = default;

bool ScriptedTranslatorController::PostSuccess(TranslationRequestToken token,
                                               std::string text) {
  return PostResult(token, TranslationSuccess{std::move(text)});
}

bool ScriptedTranslatorController::PostFailure(
    TranslationRequestToken token,
    TranslatorFailure failure) {
  return PostResult(token, std::move(failure));
}

bool ScriptedTranslatorController::PostResult(TranslationRequestToken token,
                                              TranslationResult result) {
  TypeValidationResult validation = ValidateTranslationResult(result);
  if (!validation.ok()) {
    base::AutoLock lock(state_->lock);
    state_->FailLocked(validation.diagnostic);
    return false;
  }

  TranslationCallback callback;
  bool already_cancelled = false;
  {
    base::AutoLock lock(state_->lock);
    auto pending = std::ranges::find_if(
        state_->pending_requests,
        [&token](const State::PendingRequest& request) {
          return request.request.token == token;
        });
    if (pending == state_->pending_requests.end()) {
      state_->FailLocked(
          "Translation result did not match a pending request token.");
      return false;
    }
    TypeValidationResult request_result_validation =
        ValidateTranslationResultForRequest(pending->request, result);
    if (!request_result_validation.ok()) {
      state_->FailLocked(request_result_validation.diagnostic);
      return false;
    }
    callback = std::move(pending->callback);
    already_cancelled = pending->cancelled;
    state_->pending_requests.erase(pending);
    state_->posted_requests.push_back({token, already_cancelled, false});
  }

  const bool posted = state_->callback_task_runner->PostTask(
      FROM_HERE,
      base::BindOnce(
          [](std::shared_ptr<State> state, TranslationRequestToken token,
             TranslationCallback callback, TranslationResult result) {
            std::move(callback).Run(token, std::move(result));
            base::AutoLock lock(state->lock);
            auto posted = std::ranges::find_if(
                state->posted_requests,
                [&token](const State::PostedRequest& request) {
                  return request.token == token;
                });
            if (posted == state->posted_requests.end()) {
              state->FailLocked(
                  "Delivered translation callback lost its posted record.");
              return;
            }
            if (posted->delivered) {
              state->FailLocked(
                  "Translation callback was delivered more than once.");
              return;
            }
            posted->delivered = true;
          },
          state_, token, std::move(callback), std::move(result)));
  if (!posted) {
    base::AutoLock lock(state_->lock);
    auto failed_post = std::ranges::find_if(
        state_->posted_requests,
        [&token](const State::PostedRequest& request) {
          return request.token == token;
        });
    if (failed_post != state_->posted_requests.end()) {
      state_->posted_requests.erase(failed_post);
    }
    state_->FailLocked("Failed to post a scripted translation result.");
  }
  return posted;
}

bool ScriptedTranslatorController::expectations_satisfied() const {
  base::AutoLock lock(state_->lock);
  return !state_->failed &&
         state_->expectation_index == state_->script.expectations.size();
}

bool ScriptedTranslatorController::failed() const {
  base::AutoLock lock(state_->lock);
  return state_->failed;
}

std::string ScriptedTranslatorController::diagnostic() const {
  base::AutoLock lock(state_->lock);
  return state_->diagnostic;
}

size_t ScriptedTranslatorController::pending_request_count() const {
  base::AutoLock lock(state_->lock);
  return state_->pending_requests.size() +
         static_cast<size_t>(std::count_if(
             state_->posted_requests.begin(), state_->posted_requests.end(),
             [](const State::PostedRequest& request) {
               return !request.delivered;
             }));
}

std::vector<TranslationRequest> ScriptedTranslatorController::requests() const {
  base::AutoLock lock(state_->lock);
  return state_->requests;
}

std::vector<TranslationRequestToken>
ScriptedTranslatorController::cancellations() const {
  base::AutoLock lock(state_->lock);
  return state_->cancellations;
}

ScriptedTranslatorPair CreateScriptedTranslator(
    ScriptedTranslatorScript script,
    scoped_refptr<base::SequencedTaskRunner> callback_task_runner) {
  auto state = std::make_shared<ScriptedTranslatorController::State>(
      std::move(script), std::move(callback_task_runner));
  return {std::make_unique<ScriptedTranslator>(state),
          std::shared_ptr<ScriptedTranslatorController>(
              new ScriptedTranslatorController(std::move(state)))};
}

}  // namespace speech_harness
