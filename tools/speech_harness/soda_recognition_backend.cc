#include "tools/speech_harness/soda_recognition_backend.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/check.h"
#include "base/containers/flat_set.h"
#include "base/containers/span.h"
#include "base/files/file_util.h"
#include "base/functional/bind.h"
#include "base/numerics/checked_math.h"
#include "base/no_destructor.h"
#include "base/strings/string_util.h"
#include "base/synchronization/lock.h"
#include "base/cpu.h"
#include "base/task/sequenced_task_runner.h"
#include "base/time/time.h"
#include "build/build_config.h"
#include "tools/speech_harness/proto/soda_api.pb.h"
#include "tools/speech_harness/soda_profile_resources.h"

namespace speech_harness {
namespace {

constexpr char kContextInputName[] = "android-speech-api-generic-phrases";
constexpr size_t kMaxSerializedSodaMessageBytes = 1024 * 1024;
constexpr size_t kMaxSodaContextPhrases = 1024;
constexpr size_t kMaxSodaContextTextBytes = 64 * 1024;
constexpr uint32_t kMaxSodaAlternatives = 1;

bool IsLinuxDesktopSodaSupported() {
#if BUILDFLAG(IS_LINUX) && defined(ARCH_CPU_X86_FAMILY)
  return base::CPU().has_sse41();
#else
  return false;
#endif
}

std::optional<std::string> ValidateSodaResourceBounds(
    const SodaBackendResources& resources) {
  if (resources.language_model_paths.empty() ||
      resources.language_model_paths.size() > kMaxSodaLanguageModelCount) {
    return "SODA discovered an invalid number of language models.";
  }
  size_t resource_bytes = resources.library_path.AsUTF8Unsafe().size();
  if (resource_bytes > kMaxSodaResourcePathBytes) {
    return "SODA resource paths exceed the configured byte bound.";
  }
  base::flat_set<std::string> normalized_languages;
  for (const auto& [language, path] : resources.language_model_paths) {
    if (!ValidateLanguageTag(language).ok() ||
        !normalized_languages.insert(base::ToLowerASCII(language)).second) {
      return "SODA language model identifiers are invalid or ambiguous.";
    }
    const size_t path_bytes = path.AsUTF8Unsafe().size();
    if (language.size() > kMaxSodaResourcePathBytes - resource_bytes) {
      return "SODA resource paths exceed the configured byte bound.";
    }
    resource_bytes += language.size();
    if (path_bytes > kMaxSodaResourcePathBytes - resource_bytes) {
      return "SODA resource paths exceed the configured byte bound.";
    }
    resource_bytes += path_bytes;
  }
  return std::nullopt;
}

enum class NativeQueueFailure {
  kNone,
  kOverflow,
};

struct NativeQueuedEvent {
  std::optional<std::string> serialized;
  size_t owned_bytes = 0;
};

bool IsProjectedNativeCallback(const char* data, int size) {
  if (!data || size <= 0) {
    return false;
  }
  speech::soda::chrome::SodaResponse response;
  if (!response.ParseFromArray(data, size)) {
    return false;
  }
  switch (response.soda_type()) {
    case speech::soda::chrome::SodaResponse::RECOGNITION:
    case speech::soda::chrome::SodaResponse::STOP:
    case speech::soda::chrome::SodaResponse::SHUTDOWN:
    case speech::soda::chrome::SodaResponse::LANGID:
      return true;
    case speech::soda::chrome::SodaResponse::UNKNOWN:
    case speech::soda::chrome::SodaResponse::START:
    case speech::soda::chrome::SodaResponse::ENDPOINT:
    case speech::soda::chrome::SodaResponse::AUDIO_LEVEL:
    case speech::soda::chrome::SodaResponse::LOGS_ONLY_ARTIFICIAL_MESSAGE:
      return false;
  }
  return false;
}

class SodaNativeCallbackEndpoint final
    : public std::enable_shared_from_this<SodaNativeCallbackEndpoint> {
 public:
  using DrainCallback = base::RepeatingCallback<void(
      std::vector<NativeQueuedEvent>, NativeQueueFailure)>;

  SodaNativeCallbackEndpoint(
      size_t max_events,
      size_t max_bytes,
      scoped_refptr<base::SequencedTaskRunner> owner_task_runner,
      DrainCallback drain_callback)
      : max_events_(max_events),
        max_bytes_(max_bytes),
        owner_task_runner_(std::move(owner_task_runner)),
        drain_callback_(std::move(drain_callback)) {}

  SodaNativeCallbackEndpoint(const SodaNativeCallbackEndpoint&) = delete;
  SodaNativeCallbackEndpoint& operator=(const SodaNativeCallbackEndpoint&) =
      delete;

  void Enqueue(const char* data, int size) {
    if (!IsProjectedNativeCallback(data, size)) {
      return;
    }

    base::AutoLock lock(lock_);
    if (closed_ || !accepting_) {
      return;
    }

    const size_t payload_size = static_cast<size_t>(size);
    base::CheckedNumeric<size_t> projected_events(charged_events_);
    ++projected_events;
    base::CheckedNumeric<size_t> projected_bytes(charged_bytes_);
    projected_bytes += sizeof(NativeQueuedEvent);
    projected_bytes += payload_size;
    if (!projected_events.IsValid() || !projected_bytes.IsValid() ||
        projected_events.ValueOrDie() > max_events_ ||
        projected_bytes.ValueOrDie() > max_bytes_) {
      accepting_ = false;
      failure_ = NativeQueueFailure::kOverflow;
      ScheduleDrainLocked();
      return;
    }

    std::string serialized(data, payload_size);
    base::CheckedNumeric<size_t> owned_bytes(sizeof(NativeQueuedEvent));
    owned_bytes += serialized.capacity();
    base::CheckedNumeric<size_t> actual_bytes(charged_bytes_);
    actual_bytes += owned_bytes;
    if (!owned_bytes.IsValid() || !actual_bytes.IsValid() ||
        actual_bytes.ValueOrDie() > max_bytes_) {
      accepting_ = false;
      failure_ = NativeQueueFailure::kOverflow;
      ScheduleDrainLocked();
      return;
    }
    queue_.push_back(
        NativeQueuedEvent{std::move(serialized), owned_bytes.ValueOrDie()});
    charged_events_ = projected_events.ValueOrDie();
    charged_bytes_ = actual_bytes.ValueOrDie();
    ScheduleDrainLocked();
  }

  bool TakeStartupEvents(std::vector<NativeQueuedEvent>* events,
                         NativeQueueFailure* failure) {
    base::AutoLock lock(lock_);
    return TakeStartupEventsLocked(events, failure, /*arm=*/false);
  }

  bool ArmAndTakeStartupEvents(std::vector<NativeQueuedEvent>* events,
                               NativeQueueFailure* failure) {
    base::AutoLock lock(lock_);
    return TakeStartupEventsLocked(events, failure, /*arm=*/true);
  }

  void Close() {
    base::AutoLock lock(lock_);
    closed_ = true;
    accepting_ = false;
    queue_.clear();
    charged_events_ = 0;
    charged_bytes_ = 0;
    drain_callback_.Reset();
  }

 private:
  bool TakeStartupEventsLocked(std::vector<NativeQueuedEvent>* events,
                               NativeQueueFailure* failure,
                               bool arm) EXCLUSIVE_LOCKS_REQUIRED(lock_) {
    if (closed_ || armed_) {
      return false;
    }
    events->reserve(events->size() + queue_.size());
    while (!queue_.empty()) {
      events->push_back(std::move(queue_.front()));
      queue_.pop_front();
    }
    charged_events_ = 0;
    charged_bytes_ = 0;
    *failure = failure_;
    failure_ = NativeQueueFailure::kNone;
    armed_ = arm;
    return true;
  }

  void ScheduleDrainLocked() EXCLUSIVE_LOCKS_REQUIRED(lock_) {
    if (!armed_ || drain_scheduled_ || closed_ ||
        (queue_.empty() && failure_ == NativeQueueFailure::kNone)) {
      return;
    }
    drain_scheduled_ = true;
    if (!owner_task_runner_->PostTask(
            FROM_HERE,
            base::BindOnce(&SodaNativeCallbackEndpoint::Drain,
                           shared_from_this()))) {
      closed_ = true;
      accepting_ = false;
      drain_scheduled_ = false;
      queue_.clear();
      charged_events_ = 0;
      charged_bytes_ = 0;
      drain_callback_.Reset();
    }
  }

  void Drain() {
    std::vector<NativeQueuedEvent> batch;
    size_t batch_events = 0;
    size_t batch_bytes = 0;
    NativeQueueFailure failure = NativeQueueFailure::kNone;
    DrainCallback callback;
    {
      base::AutoLock lock(lock_);
      if (closed_) {
        drain_scheduled_ = false;
        return;
      }
      batch.reserve(queue_.size());
      while (!queue_.empty()) {
        batch_bytes += queue_.front().owned_bytes;
        batch.push_back(std::move(queue_.front()));
        queue_.pop_front();
      }
      batch_events = batch.size();
      failure = failure_;
      failure_ = NativeQueueFailure::kNone;
      callback = drain_callback_;
    }

    if (callback) {
      callback.Run(std::move(batch), failure);
    }

    base::AutoLock lock(lock_);
    if (closed_) {
      drain_scheduled_ = false;
      return;
    }
    CHECK_LE(batch_events, charged_events_);
    CHECK_LE(batch_bytes, charged_bytes_);
    charged_events_ -= batch_events;
    charged_bytes_ -= batch_bytes;
    drain_scheduled_ = false;
    ScheduleDrainLocked();
  }

  const size_t max_events_;
  const size_t max_bytes_;
  const scoped_refptr<base::SequencedTaskRunner> owner_task_runner_;

  mutable base::Lock lock_;
  DrainCallback drain_callback_ GUARDED_BY(lock_);
  std::deque<NativeQueuedEvent> queue_ GUARDED_BY(lock_);
  size_t charged_events_ GUARDED_BY(lock_) = 0;
  size_t charged_bytes_ GUARDED_BY(lock_) = 0;
  NativeQueueFailure failure_ GUARDED_BY(lock_) = NativeQueueFailure::kNone;
  bool accepting_ GUARDED_BY(lock_) = true;
  bool armed_ GUARDED_BY(lock_) = false;
  bool drain_scheduled_ GUARDED_BY(lock_) = false;
  bool closed_ GUARDED_BY(lock_) = false;
};

class SodaCallbackRegistry {
 public:
  static SodaCallbackRegistry& Get() {
    static base::NoDestructor<SodaCallbackRegistry> instance;
    return *instance;
  }

  uint32_t Register(
      const std::shared_ptr<SodaNativeCallbackEndpoint>& endpoint) {
    base::AutoLock lock(lock_);
    if (!endpoint || endpoints_.size() >=
                         static_cast<size_t>(std::numeric_limits<uint32_t>::max() -
                                             1)) {
      return 0;
    }
    for (uint64_t attempts = 0;
         attempts < std::numeric_limits<uint32_t>::max(); ++attempts) {
      ++next_id_;
      if (next_id_ == 0) {
        ++next_id_;
      }
      auto it = endpoints_.find(next_id_);
      if (it == endpoints_.end() || it->second.expired()) {
        endpoints_.insert_or_assign(next_id_, endpoint);
        return next_id_;
      }
    }
    return 0;
  }

  void Unregister(uint32_t id) {
    base::AutoLock lock(lock_);
    endpoints_.erase(id);
  }

  void Run(uint32_t id, const char* data, int size) {
    std::shared_ptr<SodaNativeCallbackEndpoint> endpoint;
    {
      base::AutoLock lock(lock_);
      auto it = endpoints_.find(id);
      if (it == endpoints_.end()) {
        return;
      }
      endpoint = it->second.lock();
      if (!endpoint) {
        endpoints_.erase(it);
        return;
      }
    }
    endpoint->Enqueue(data, size);
  }

 private:
  friend class base::NoDestructor<SodaCallbackRegistry>;
  SodaCallbackRegistry() = default;

  base::Lock lock_;
  uint32_t next_id_ GUARDED_BY(lock_) = 0;
  base::flat_map<uint32_t, std::weak_ptr<SodaNativeCallbackEndpoint>> endpoints_
      GUARDED_BY(lock_);
};

void OnSerializedSodaEvent(const char* data, int size, void* callback_handle) {
  const uint32_t id =
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(callback_handle));
  if (id != 0) {
    SodaCallbackRegistry::Get().Run(id, data, size);
  }
}

bool IsValidQuality(RecognitionQuality quality) {
  switch (quality) {
    case RecognitionQuality::kCommand:
    case RecognitionQuality::kDictation:
    case RecognitionQuality::kConversation:
      return true;
  }
  return false;
}

bool IsValidOnDevicePreference(OnDevicePreference preference) {
  switch (preference) {
    case OnDevicePreference::kNoPreference:
    case OnDevicePreference::kPreferOnDevice:
    case OnDevicePreference::kRequireOnDevice:
      return true;
  }
  return false;
}

TypeValidationResult ValidateSodaRecognitionContext(
    const RecognitionContext& context) {
  TypeValidationResult validation = ValidateRecognitionContext(context);
  if (!validation.ok()) {
    return validation;
  }
  if (context.phrases.size() > kMaxSodaContextPhrases) {
    return {TypeValidationStatus::kUnsupported,
            "SODA recognition context contains too many phrases."};
  }
  base::CheckedNumeric<size_t> text_bytes;
  for (const RecognitionPhrase& phrase : context.phrases) {
    text_bytes += phrase.text.size();
  }
  if (!text_bytes.IsValid() ||
      text_bytes.ValueOrDie() > kMaxSodaContextTextBytes) {
    return {TypeValidationStatus::kUnsupported,
            "SODA recognition context text exceeds its finite bound."};
  }
  return {};
}

bool IsValidSourceBoundaryReason(SourceBoundaryReason reason) {
  switch (reason) {
    case SourceBoundaryReason::kCleanEof:
    case SourceBoundaryReason::kReconnect:
    case SourceBoundaryReason::kDiscontinuity:
    case SourceBoundaryReason::kSourceError:
      return true;
  }
  return false;
}

speech::soda::chrome::ExtendedSodaConfigMsg::RecognitionMode
ToSodaRecognitionMode(RecognitionQuality quality) {
  switch (quality) {
    case RecognitionQuality::kCommand:
    case RecognitionQuality::kDictation:
      return speech::soda::chrome::ExtendedSodaConfigMsg::IME;
    case RecognitionQuality::kConversation:
      return speech::soda::chrome::ExtendedSodaConfigMsg::CAPTION;
  }
  return speech::soda::chrome::ExtendedSodaConfigMsg::UNKNOWN;
}

std::optional<SessionFrameIndex> MicrosecondsToFrames(int64_t microseconds,
                                                      uint32_t sample_rate,
                                                      bool round_up) {
  if (microseconds < 0) {
    return std::nullopt;
  }
  base::CheckedNumeric<uint64_t> numerator(
      static_cast<uint64_t>(microseconds));
  numerator *= sample_rate;
  if (round_up && microseconds != 0) {
    numerator += 999999;
  }
  if (!numerator.IsValid()) {
    return std::nullopt;
  }
  const uint64_t scaled =
      static_cast<uint64_t>(numerator.ValueOrDie<uint64_t>());
  return scaled / uint64_t{1000000};
}

std::optional<DiscoveredSodaResources> DiscoverSodaResources(
    const SodaBackendSelection& selection,
    const std::string& primary_language) {
  switch (selection.runtime) {
    case SodaRuntimeKind::kLinuxDesktop:
      return DiscoverSodaResourcesFromComponentRoot(
          selection.component_root, primary_language,
          selection.allow_multilingual);
    case SodaRuntimeKind::kGasrChromeOs:
      return DiscoverSodaResourcesFromGasrRoot(
          selection.component_root, primary_language,
          selection.allow_multilingual);
  }
  return std::nullopt;
}

SodaLibraryLoadMode LibraryLoadMode(SodaRuntimeKind runtime) {
  return runtime == SodaRuntimeKind::kGasrChromeOs
             ? SodaLibraryLoadMode::kGasrLocal
             : SodaLibraryLoadMode::kDesktopGlobal;
}

class SodaRecognitionBackend final : public RecognitionBackend {
 public:
  SodaRecognitionBackend(SodaBackendSelection selection,
                         SodaNativeClientFactory native_client_factory)
      : selection_(std::move(selection)),
        native_client_factory_(std::move(native_client_factory)) {}

  ~SodaRecognitionBackend() override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    state_ = State::kTerminal;
    CloseNative();
  }

  BackendStartResult Start(
      const RecognitionBackendOptions& options,
      BackendStreamToken token,
      std::weak_ptr<RecognitionBackendClient> client) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != State::kCreated) {
      return FinishRejectedStart(
          BackendStartStatus::kRejected,
          "SODA recognition backend can start only once.");
    }
    TypeValidationResult validation = ValidateStart(options, token, client);
    if (!validation.ok()) {
      return FinishRejectedStart(
          validation.status == TypeValidationStatus::kUnsupported
              ? BackendStartStatus::kUnsupported
              : BackendStartStatus::kRejected,
          std::move(validation.diagnostic));
    }

    task_runner_ = base::SequencedTaskRunner::GetCurrentDefault();
    options_ = options;
    token_ = token;
    client_ = std::move(client);
    const auto discovered =
        DiscoverSodaResources(selection_, options.primary_language);
    if (!discovered) {
      return FinishRejectedStart(
          BackendStartStatus::kRejected,
          "SODA library or requested language model is not installed.");
    }
    resources_ = discovered->resources;
    canonical_primary_language_ = discovered->canonical_primary_language;
    applied_language_primary_ =
        NormalizedPrimaryLanguage(canonical_primary_language_);
    resources_->config_template_path = selection_.config_template_path;
    if (std::optional<std::string> resource_error =
            ValidateSodaResourceBounds(*resources_)) {
      return FinishRejectedStart(BackendStartStatus::kRejected,
                                 std::move(*resource_error));
    }

    native_client_ =
        native_client_factory_.Run(resources_->library_path);
    if (!native_client_ || !native_client_->is_loaded()) {
      return FinishRejectedStart(
          BackendStartStatus::kRejected,
          "Unable to load the SODA library or required ABI.");
    }

    native_endpoint_ = std::make_shared<SodaNativeCallbackEndpoint>(
        selection_.max_native_callback_events,
        selection_.max_native_callback_bytes, task_runner_,
        base::BindRepeating(&SodaRecognitionBackend::OnNativeBatch,
                            weak_factory_.GetWeakPtr()));
    callback_id_ = SodaCallbackRegistry::Get().Register(native_endpoint_);
    if (callback_id_ == 0) {
      return FinishRejectedStart(
          BackendStartStatus::kRejected,
          "Unable to allocate a SODA callback registry ID.");
    }

    std::string config_diagnostic;
    std::optional<std::string> serialized_config =
        BuildSerializedConfig(&config_diagnostic);
    if (!serialized_config.has_value()) {
      return FinishRejectedStart(BackendStartStatus::kRejected,
                                 std::move(config_diagnostic));
    }
    SerializedSodaConfig raw_config{
        .soda_config = serialized_config->data(),
        .soda_config_size = static_cast<int>(serialized_config->size()),
        .callback = &OnSerializedSodaEvent,
        .callback_handle =
            reinterpret_cast<void*>(static_cast<uintptr_t>(callback_id_)),
    };
    if (!native_client_->Initialize(
            raw_config, static_cast<int>(options_.pcm.sample_rate_hz),
            static_cast<int>(options_.pcm.channel_count))) {
      return FinishRejectedStart(
          BackendStartStatus::kRejected,
          "Unable to create the native SODA session.");
    }

    state_ = State::kStarting;
    if (!task_runner_->PostTask(
            FROM_HERE,
            base::BindOnce(&SodaRecognitionBackend::CompleteStart,
                           weak_factory_.GetWeakPtr()))) {
      return FinishRejectedStart(
          BackendStartStatus::kRejected,
          "Unable to post SODA startup completion.");
    }
    return {BackendStartStatus::kPending, {}};
  }

  AudioSubmitResult SubmitAudio(const BackendAudioFrame& frame) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != State::kReady) {
      return {AudioSubmitStatus::kClosed, frame.frame_count, 0,
              "SODA is not accepting audio."};
    }
    const std::optional<int> byte_count = ValidateAudioFrame(frame);
    if (!byte_count.has_value()) {
      return {AudioSubmitStatus::kProtocolError, frame.frame_count,
              selection_.max_submission_frames,
              "SODA received an invalid neutral PCM view."};
    }
    if (frame.frame_count > writable_frames_) {
      return {AudioSubmitStatus::kBackpressured, frame.frame_count,
              writable_frames_, "SODA adapter credit is exhausted."};
    }
    const int16_t* samples = frame.samples->data() + frame.first_sample;
    if (!native_client_->AddAudio(reinterpret_cast<const char*>(samples),
                                  *byte_count)) {
      state_ = State::kTerminal;
      CloseNative();
      return {AudioSubmitStatus::kClosed, frame.frame_count, 0,
              "The SODA adapter rejected audio in its local lifecycle state."};
    }
    if (!source_epoch_.has_value()) {
      source_epoch_ = frame.source_epoch;
      first_source_epoch_frame_ = frame.first_epoch_frame;
    }
    base::CheckedNumeric<SessionFrameIndex> submitted_end(submitted_frames_);
    submitted_end += frame.frame_count;
    CHECK(submitted_end.IsValid());
    submitted_frames_ = submitted_end.ValueOrDie();
    writable_frames_ -= frame.frame_count;
    ScheduleWritable();
    return {AudioSubmitStatus::kAccepted, 0, 0, {}};
  }

  BackendCommandResult UpdateContext(
      RecognitionContextUpdate update) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != State::kReady) {
      return {BackendCommandStatus::kClosed,
              "SODA cannot update context after audio closure."};
    }
    if (!native_client_->supports_context_updates()) {
      return {BackendCommandStatus::kUnsupported,
              "This SODA library has no runtime context-update symbol."};
    }
    if (pending_context_update_.has_value() || update.update_id == 0) {
      return {BackendCommandStatus::kProtocolError,
              "SODA received an invalid or overlapping context update."};
    }
    TypeValidationResult context_validation =
        ValidateSodaRecognitionContext(update.context);
    if (!context_validation.ok()) {
      return {context_validation.status == TypeValidationStatus::kUnsupported
                  ? BackendCommandStatus::kUnsupported
                  : BackendCommandStatus::kProtocolError,
              std::move(context_validation.diagnostic)};
    }

    speech::soda::chrome::RecognitionContext soda_context;
    PopulateRecognitionContext(update.context, &soda_context);
    const std::string serialized = soda_context.SerializeAsString();
    if (serialized.size() > kMaxSerializedSodaMessageBytes ||
        serialized.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
      return {BackendCommandStatus::kProtocolError,
              "Serialized SODA recognition context is too large."};
    }
    ::RecognitionContext raw_context{
        .recognition_context = serialized.data(),
        .recognition_context_size = static_cast<int>(serialized.size()),
    };
    if (!native_client_->UpdateRecognitionContext(raw_context)) {
      state_ = State::kTerminal;
      CloseNative();
      return {BackendCommandStatus::kClosed,
              "The SODA adapter rejected the context update locally."};
    }
    pending_context_update_ = update.update_id;
    if (!task_runner_->PostTask(
            FROM_HERE,
            base::BindOnce(&SodaRecognitionBackend::DeliverContextResult,
                           weak_factory_.GetWeakPtr(), update.update_id))) {
      state_ = State::kTerminal;
      CloseNative();
      return {BackendCommandStatus::kClosed,
              "Unable to post SODA context-update completion."};
    }
    return {BackendCommandStatus::kAccepted, {}};
  }

  BackendCommandResult SourceBoundaryBarrier(
      SourceBoundary boundary) override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != State::kReady) {
      return {BackendCommandStatus::kClosed,
              "SODA cannot accept a source boundary after audio closure."};
    }
    if (boundary.ending_epoch == 0 ||
        boundary.next_session_frame != submitted_frames_ ||
        !IsValidSourceBoundaryReason(boundary.reason)) {
      return {BackendCommandStatus::kProtocolError,
              "SODA received an invalid or out-of-order source boundary."};
    }
    return {BackendCommandStatus::kUnsupported,
            "The native SODA ABI has no source-boundary operation."};
  }

  EndOfAudioResult EndOfAudio() override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != State::kReady) {
      return {EndOfAudioStatus::kClosed,
              "SODA end-of-audio was already requested or the backend closed."};
    }
    if (!native_client_->MarkDone()) {
      state_ = State::kTerminal;
      CloseNative();
      return {EndOfAudioStatus::kClosed,
              "The SODA adapter rejected end-of-audio locally."};
    }
    state_ = State::kDraining;
    return {EndOfAudioStatus::kAccepted, {}};
  }

  void Abort() override {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ == State::kAborted || state_ == State::kTerminal) {
      return;
    }
    state_ = State::kAborted;
    CloseNative();
  }

 private:
  enum class State {
    kCreated,
    kStarting,
    kReady,
    kDraining,
    kAborted,
    kTerminal,
  };

  TypeValidationResult ValidateStart(
      const RecognitionBackendOptions& options,
      BackendStreamToken token,
      const std::weak_ptr<RecognitionBackendClient>& client) const {
    TypeValidationResult pcm = ValidateV1PcmCapabilities(options.pcm);
    if (!pcm.ok()) {
      return pcm;
    }
    if (!IsLinuxDesktopSodaSupported()) {
      return {TypeValidationStatus::kUnsupported,
              "SODA requires an x86 CPU with SSE4.1."};
    }
    if (selection_.runtime == SodaRuntimeKind::kGasrChromeOs &&
        selection_.config_template_path.has_value()) {
      return {TypeValidationStatus::kInvalidArgument,
              "The gasr SODA runtime does not accept config templates."};
    }
    if (selection_.component_root.empty() ||
        selection_.max_submission_frames == 0 ||
        selection_.submission_credit_delay.is_negative() ||
        selection_.submission_credit_delay.is_inf() ||
        selection_.max_native_callback_events == 0 ||
        selection_.max_native_callback_bytes < sizeof(NativeQueuedEvent)) {
      return {TypeValidationStatus::kInvalidArgument,
              "SODA selection has an invalid component root or finite bound."};
    }
    base::CheckedNumeric<uint64_t> submission_bytes(
        selection_.max_submission_frames);
    submission_bytes *= options.pcm.channel_count;
    submission_bytes *= sizeof(int16_t);
    if (!submission_bytes.IsValid() ||
        submission_bytes.ValueOrDie() >
            static_cast<uint64_t>(std::numeric_limits<int>::max())) {
      return {TypeValidationStatus::kInvalidArgument,
              "SODA maximum submission does not fit the native ABI."};
    }
    TypeValidationResult context_validation =
        ValidateSodaRecognitionContext(options.initial_context);
    if (!context_validation.ok()) {
      return context_validation;
    }
    if (selection_.runtime == SodaRuntimeKind::kGasrChromeOs &&
        !options.initial_context.phrases.empty()) {
      return {TypeValidationStatus::kUnsupported,
              "The gasr SODA runtime does not support recognition context."};
    }
    if (!ValidateLanguageTag(options.primary_language).ok() ||
        options.max_alternatives == 0 || !IsValidQuality(options.quality) ||
        !IsValidOnDevicePreference(options.on_device) || token.stream_id == 0 ||
        token.generation == 0 || client.expired()) {
      return {TypeValidationStatus::kInvalidArgument,
              "SODA received invalid neutral recognition options."};
    }
    if (options.max_alternatives > kMaxSodaAlternatives) {
      return {TypeValidationStatus::kUnsupported,
              "Linux desktop SODA exposes only the first hypothesis."};
    }
    return {};
  }

  BackendStartResult FinishRejectedStart(BackendStartStatus status,
                                         std::string diagnostic) {
    CHECK(status == BackendStartStatus::kRejected ||
          status == BackendStartStatus::kUnsupported);
    state_ = State::kTerminal;
    CloseNative();
    return {status, std::move(diagnostic)};
  }

  std::optional<std::string> BuildSerializedConfig(
      std::string* diagnostic) const {
    CHECK(resources_.has_value());
    speech::soda::chrome::ExtendedSodaConfigMsg config;
    if (resources_->config_template_path.has_value()) {
      std::string serialized_template;
      if (!base::ReadFileToStringWithMaxSize(
              *resources_->config_template_path, &serialized_template,
              kMaxSerializedSodaMessageBytes) ||
          !config.ParseFromString(serialized_template)) {
        *diagnostic =
            "Unable to read the bounded binary SODA config template.";
        return std::nullopt;
      }
    }

    const auto primary =
        resources_->language_model_paths.find(canonical_primary_language_);
    if (primary == resources_->language_model_paths.end()) {
      *diagnostic = "No SODA model matches the requested primary language.";
      return std::nullopt;
    }
    config.set_channel_count(static_cast<int>(options_.pcm.channel_count));
    config.set_sample_rate(static_cast<int>(options_.pcm.sample_rate_hz));
    config.set_language_pack_directory(primary->second.AsUTF8Unsafe());
    if (selection_.api_key.has_value()) {
      config.set_api_key(*selection_.api_key);
    }

    if (selection_.runtime == SodaRuntimeKind::kLinuxDesktop) {
      config.set_simulate_realtime_testonly(false);
      config.set_enable_lang_id(selection_.enable_language_identification);
      config.set_recognition_mode(ToSodaRecognitionMode(options_.quality));
      config.set_enable_formatting(options_.enable_formatting);
      config.set_enable_speaker_change_detection(
          selection_.enable_speaker_change_detection);
      config.set_mask_offensive_words(options_.mask_offensive_words);

      config.clear_recognition_context();
      if (!options_.initial_context.phrases.empty()) {
        PopulateRecognitionContext(options_.initial_context,
                                   config.mutable_recognition_context());
      }
    } else if (selection_.enable_language_identification) {
      config.set_enable_lang_id(true);
    }

    if (selection_.allow_multilingual &&
        !resources_->language_model_paths.empty()) {
      auto* multilingual = config.mutable_multilang_config();
      multilingual->set_rewind_when_switching_language(true);
      auto* directories =
          multilingual->mutable_multilang_language_pack_directory();
      directories->clear();
      for (const auto& [language, path] : resources_->language_model_paths) {
        (*directories)[base::ToLowerASCII(language)] = path.AsUTF8Unsafe();
      }
    } else {
      config.clear_multilang_config();
    }
    std::string serialized = config.SerializeAsString();
    if (serialized.empty() ||
        serialized.size() > kMaxSerializedSodaMessageBytes ||
        serialized.size() >
            static_cast<size_t>(std::numeric_limits<int>::max())) {
      *diagnostic = "Serialized SODA configuration is empty or too large.";
      return std::nullopt;
    }
    return serialized;
  }

  static void PopulateRecognitionContext(
      const speech_harness::RecognitionContext& context,
      speech::soda::chrome::RecognitionContext* soda_context) {
    auto* input = soda_context->add_context();
    input->set_name(kContextInputName);
    for (const RecognitionPhrase& phrase : context.phrases) {
      auto* item = input->mutable_phrases()->add_phrase();
      item->set_phrase(phrase.text);
      item->set_boost(phrase.boost);
    }
  }

  std::optional<BackendError> ValidateStartupFailure(
      NativeQueueFailure failure) const {
    if (failure != NativeQueueFailure::kNone) {
      return BackendError{
          ErrorCode::kBackendCallbackOverflow,
          "Native SODA exceeded its callback bound during startup."};
    }
    return std::nullopt;
  }

  void CompleteStart() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != State::kStarting) {
      return;
    }

    std::vector<NativeQueuedEvent> startup_events;
    NativeQueueFailure startup_failure = NativeQueueFailure::kNone;
    if (!native_endpoint_->TakeStartupEvents(&startup_events,
                                             &startup_failure)) {
      FailBeforeReady(ErrorCode::kBackendStartupFailed,
                      "Native SODA callback startup state is closed.");
      return;
    }
    if (std::optional<BackendError> error =
            ValidateStartupFailure(startup_failure)) {
      FailBeforeReady(error->code, std::move(error->diagnostic));
      return;
    }

    if (!native_client_->Start()) {
      FailBeforeReady(ErrorCode::kBackendStartupFailed,
                      "Unable to start the native SODA session.");
      return;
    }
    std::vector<NativeQueuedEvent> start_events;
    NativeQueueFailure start_failure = NativeQueueFailure::kNone;
    if (!native_endpoint_->ArmAndTakeStartupEvents(&start_events,
                                                   &start_failure)) {
      FailBeforeReady(ErrorCode::kBackendStartupFailed,
                      "Native SODA callback startup state could not arm.");
      return;
    }
    if (std::optional<BackendError> error =
            ValidateStartupFailure(start_failure)) {
      FailBeforeReady(error->code, std::move(error->diagnostic));
      return;
    }
    startup_events.insert(startup_events.end(),
                          std::make_move_iterator(start_events.begin()),
                          std::make_move_iterator(start_events.end()));

    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    if (!client) {
      state_ = State::kTerminal;
      CloseNative();
      return;
    }
    state_ = State::kReady;
    BackendCapabilities capabilities;
    capabilities.max_submission_frames = selection_.max_submission_frames;
    capabilities.audio_capacity_frames = selection_.max_submission_frames;
    capabilities.initial_writable_frames = selection_.max_submission_frames;
    capabilities.supports_context_updates =
        native_client_->supports_context_updates();
    capabilities.supports_source_boundaries = false;
    capabilities.reports_result_timing = true;
    capabilities.reports_language =
        selection_.enable_language_identification;
    capabilities.reports_speech_activity = false;
    capabilities.max_alternatives = 1;
    writable_frames_ = selection_.max_submission_frames;
    client->OnBackendReady(token_, std::move(capabilities));
    if (state_ == State::kReady && !startup_events.empty()) {
      OnNativeBatch(std::move(startup_events), NativeQueueFailure::kNone);
    }
  }

  void FailBeforeReady(ErrorCode code, std::string diagnostic) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    state_ = State::kTerminal;
    CloseNative();
    if (client) {
      client->OnBackendError(token_, BackendError{code, std::move(diagnostic)});
    }
  }

  std::optional<int> ValidateAudioFrame(const BackendAudioFrame& frame) const {
    if (!frame.samples || frame.source_epoch == 0 || frame.frame_count == 0 ||
        frame.frame_count > selection_.max_submission_frames ||
        frame.first_session_frame != submitted_frames_ ||
        frame.first_sample % options_.pcm.channel_count != 0 ||
        frame.first_sample > frame.samples->size()) {
      return std::nullopt;
    }
    base::CheckedNumeric<uint64_t> epoch_end(frame.first_epoch_frame);
    epoch_end += frame.frame_count;
    if (!epoch_end.IsValid()) {
      return std::nullopt;
    }
    if (source_epoch_.has_value()) {
      base::CheckedNumeric<uint64_t> expected_epoch_frame(
          first_source_epoch_frame_);
      expected_epoch_frame += submitted_frames_;
      if (!expected_epoch_frame.IsValid() ||
          frame.source_epoch != *source_epoch_ ||
          frame.first_epoch_frame != expected_epoch_frame.ValueOrDie()) {
        return std::nullopt;
      }
    }
    base::CheckedNumeric<size_t> sample_count(frame.frame_count);
    sample_count *= options_.pcm.channel_count;
    base::CheckedNumeric<size_t> sample_end(frame.first_sample);
    sample_end += sample_count;
    base::CheckedNumeric<size_t> byte_count(sample_count);
    byte_count *= sizeof(int16_t);
    if (!sample_count.IsValid() || !sample_end.IsValid() ||
        !byte_count.IsValid() ||
        sample_end.ValueOrDie() > frame.samples->size() ||
        byte_count.ValueOrDie() >
            static_cast<size_t>(std::numeric_limits<int>::max())) {
      return std::nullopt;
    }
    return byte_count.ValueOrDie<int>();
  }

  void ScheduleWritable() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (writable_callback_pending_) {
      return;
    }
    writable_callback_pending_ = true;
    task_runner_->PostDelayedTask(
        FROM_HERE,
        base::BindOnce(&SodaRecognitionBackend::DeliverWritable,
                       weak_factory_.GetWeakPtr()),
        selection_.submission_credit_delay);
  }

  void DeliverWritable() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    writable_callback_pending_ = false;
    if (state_ != State::kReady) {
      return;
    }
    writable_frames_ = selection_.max_submission_frames;
    if (std::shared_ptr<RecognitionBackendClient> client = client_.lock()) {
      client->OnBackendWritable(token_, writable_frames_);
    }
  }

  void DeliverContextResult(ContextUpdateId update_id) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != State::kReady || pending_context_update_ != update_id) {
      return;
    }
    pending_context_update_.reset();
    if (std::shared_ptr<RecognitionBackendClient> client = client_.lock()) {
      client->OnBackendContextUpdated(
          token_,
          ContextUpdateResult{
              update_id, ContextUpdateStatus::kSubmitted,
              "Submitted to native SODA; the desktop ABI has no application "
              "acknowledgement."});
    }
  }

  void OnNativeBatch(std::vector<NativeQueuedEvent> events,
                     NativeQueueFailure failure) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != State::kReady && state_ != State::kDraining) {
      return;
    }
    for (NativeQueuedEvent& event : events) {
      if (!event.serialized.has_value()) {
        continue;
      }
      speech::soda::chrome::SodaResponse response;
      if (!response.ParseFromString(*event.serialized)) {
        continue;
      }
      base::WeakPtr<SodaRecognitionBackend> weak_this =
          weak_factory_.GetWeakPtr();
      const bool continue_processing = HandleResponse(response);
      if (!weak_this || !continue_processing) {
        return;
      }
    }
    if (failure != NativeQueueFailure::kNone &&
        (state_ == State::kReady || state_ == State::kDraining)) {
      Fail(ErrorCode::kBackendCallbackOverflow,
           "Native SODA callback queue exceeded its finite bound.");
    }
  }

  bool HandleResponse(
      const speech::soda::chrome::SodaResponse& response) {
    switch (response.soda_type()) {
      case speech::soda::chrome::SodaResponse::RECOGNITION:
        return HandleRecognition(response.recognition_result());
      case speech::soda::chrome::SodaResponse::LANGID:
        return HandleLanguage(response.langid_event());
      case speech::soda::chrome::SodaResponse::STOP:
        HandleStop();
        return false;
      case speech::soda::chrome::SodaResponse::SHUTDOWN:
        if (selection_.runtime == SodaRuntimeKind::kGasrChromeOs) {
          Fail(ErrorCode::kBackendDisconnected,
               "The gasr SODA helper process disconnected.");
          return false;
        }
        return true;
      case speech::soda::chrome::SodaResponse::UNKNOWN:
      case speech::soda::chrome::SodaResponse::START:
      case speech::soda::chrome::SodaResponse::ENDPOINT:
      case speech::soda::chrome::SodaResponse::AUDIO_LEVEL:
      case speech::soda::chrome::SodaResponse::LOGS_ONLY_ARTIFICIAL_MESSAGE:
        return true;
    }
    // Linux desktop Chromium ignores native callback types that it does not
    // project onto the low-level recognizer client contract.
    return true;
  }

  struct ResultAttribution {
    std::optional<SessionFrameIndex> audio_start_frame;
    std::optional<SessionFrameIndex> audio_end_frame;
    std::vector<SourceRange> source_ranges;
  };

  ResultAttribution ParseResultAttribution(
      const speech::soda::chrome::SodaRecognitionResult& soda_result) const {
    ResultAttribution attribution;
    if (!soda_result.has_timing_metrics()) {
      return attribution;
    }
    const auto& timing = soda_result.timing_metrics();
    if (!timing.has_audio_start_time_usec() ||
        !timing.has_event_end_time_usec()) {
      return attribution;
    }
    const std::optional<SessionFrameIndex> start = MicrosecondsToFrames(
        timing.audio_start_time_usec(), options_.pcm.sample_rate_hz,
        /*round_up=*/false);
    const std::optional<SessionFrameIndex> end = MicrosecondsToFrames(
        timing.event_end_time_usec(), options_.pcm.sample_rate_hz,
        /*round_up=*/true);
    if (!start.has_value() || !end.has_value() || *start >= *end ||
        *end > submitted_frames_ || !source_epoch_.has_value()) {
      return attribution;
    }
    base::CheckedNumeric<uint64_t> first_epoch_frame(
        first_source_epoch_frame_);
    first_epoch_frame += *start;
    base::CheckedNumeric<uint64_t> end_epoch_frame(first_source_epoch_frame_);
    end_epoch_frame += *end;
    if (!first_epoch_frame.IsValid() || !end_epoch_frame.IsValid()) {
      return attribution;
    }

    attribution.audio_start_frame = start;
    attribution.audio_end_frame = end;
    SourceRange range;
    range.source_epoch = *source_epoch_;
    range.first_epoch_frame = first_epoch_frame.ValueOrDie();
    range.end_epoch_frame = end_epoch_frame.ValueOrDie();
    range.first_session_frame = *start;
    range.end_session_frame = *end;
    attribution.source_ranges.push_back(std::move(range));
    return attribution;
  }

  bool HandleRecognition(
      const speech::soda::chrome::SodaRecognitionResult& soda_result) {
    bool is_final = false;
    switch (soda_result.result_type()) {
      case speech::soda::chrome::SodaRecognitionResult::PARTIAL:
        if (!options_.interim_results) {
          return true;
        }
        break;
      case speech::soda::chrome::SodaRecognitionResult::FINAL:
        is_final = true;
        break;
      case speech::soda::chrome::SodaRecognitionResult::PREFETCH:
        return true;
      case speech::soda::chrome::SodaRecognitionResult::UNKNOWN:
        Fail(ErrorCode::kBackendResultProtocolError,
             "Native SODA recognition result has unknown finality.");
        return false;
      default:
        Fail(ErrorCode::kBackendResultProtocolError,
             "Native SODA recognition result has invalid finality.");
        return false;
    }

    ResultAttribution attribution = ParseResultAttribution(soda_result);

    if (soda_result.hypothesis_size() == 0 ||
        soda_result.hypothesis(0).empty()) {
      return true;
    }

    BackendRecognitionResult result;
    result.is_final = is_final;
    const std::string& text = soda_result.hypothesis(0);
    if (!base::IsStringUTF8(text)) {
      Fail(ErrorCode::kBackendTextEncoding,
           "Native SODA returned an invalid UTF-8 hypothesis.");
      return false;
    }
    result.hypotheses.push_back(RecognitionHypothesis{text, std::nullopt});
    result.audio_start_frame = attribution.audio_start_frame;
    result.audio_end_frame = attribution.audio_end_frame;
    result.source_ranges = std::move(attribution.source_ranges);

    if (std::shared_ptr<RecognitionBackendClient> client = client_.lock()) {
      std::vector<BackendRecognitionResult> results;
      results.push_back(std::move(result));
      client->OnBackendResults(token_, std::move(results));
    }
    return true;
  }

  static std::string NormalizedPrimaryLanguage(std::string_view language) {
    std::string normalized = base::ToLowerASCII(language);
    const size_t separator = normalized.find_first_of("-_");
    if (separator != std::string::npos) {
      normalized.resize(separator);
    }
    return normalized;
  }

  bool IsConfiguredLanguage(std::string_view language) const {
    const std::string primary = NormalizedPrimaryLanguage(language);
    return resources_.has_value() &&
           std::ranges::any_of(
               resources_->language_model_paths,
               [&primary](const auto& model) {
                 return NormalizedPrimaryLanguage(model.first) == primary;
               });
  }

  bool HandleLanguage(
      const speech::soda::chrome::SodaLangIdEvent& event) {
    if (!selection_.enable_language_identification) {
      return true;
    }
    if (!ValidateLanguageTag(event.language()).ok() ||
        event.confidence_level() < 0 || event.confidence_level() > 3 ||
        !speech::soda::chrome::SodaLangIdEvent::AsrSwitchResult_IsValid(
            event.asr_switch_result())) {
      Fail(ErrorCode::kBackendResultProtocolError,
           "Native SODA returned an invalid language event.");
      return false;
    }
    LanguageApplicationStatus application_status =
        LanguageApplicationStatus::kNotRequested;
    switch (event.asr_switch_result()) {
      case speech::soda::chrome::SodaLangIdEvent::DEFAULT_NO_SWITCH:
        break;
      case speech::soda::chrome::SodaLangIdEvent::SWITCH_SUCCEEDED: {
        if (!IsConfiguredLanguage(event.language())) {
          application_status = LanguageApplicationStatus::kUnavailable;
          break;
        }
        application_status = LanguageApplicationStatus::kApplied;
        applied_language_primary_ =
            NormalizedPrimaryLanguage(event.language());
        break;
      }
      case speech::soda::chrome::SodaLangIdEvent::SWITCH_FAILED:
        application_status = LanguageApplicationStatus::kRejected;
        break;
      case speech::soda::chrome::SodaLangIdEvent::SWITCH_SKIPPED_NO_LP:
        application_status = LanguageApplicationStatus::kUnavailable;
        break;
    }
    LanguageConfidenceLevel confidence_level =
        LanguageConfidenceLevel::kUnknown;
    switch (event.confidence_level()) {
      case 0:
        break;
      case 1:
        confidence_level = LanguageConfidenceLevel::kLow;
        break;
      case 2:
        confidence_level = LanguageConfidenceLevel::kMedium;
        break;
      case 3:
        confidence_level = LanguageConfidenceLevel::kHigh;
        break;
    }
    if (std::shared_ptr<RecognitionBackendClient> client = client_.lock()) {
      BackendLanguageUpdate update;
      update.language = event.language();
      update.confidence_level = confidence_level;
      update.application_status = application_status;
      client->OnBackendLanguage(token_, std::move(update));
    }
    return true;
  }

  void HandleStop() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    if (state_ != State::kReady && state_ != State::kDraining) {
      return;
    }
    const bool drained = state_ == State::kDraining;
    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    state_ = State::kTerminal;
    CloseNative();
    if (client) {
      client->OnBackendStopped(
          token_, BackendStopEvent{
                      drained ? BackendStopReason::kEndOfAudio
                              : BackendStopReason::kStreamTerminal,
                      drained ? BackendEndpointReason::kExplicitEndOfAudio
                              : BackendEndpointReason::kNone});
    }
  }

  void Fail(ErrorCode code, std::string diagnostic) {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    std::shared_ptr<RecognitionBackendClient> client = client_.lock();
    state_ = State::kTerminal;
    CloseNative();
    if (client) {
      client->OnBackendError(token_, BackendError{code, std::move(diagnostic)});
    }
  }

  void CloseNative() {
    DCHECK_CALLED_ON_VALID_SEQUENCE(sequence_checker_);
    writable_callback_pending_ = false;
    writable_frames_ = 0;
    pending_context_update_.reset();
    if (native_endpoint_) {
      native_endpoint_->Close();
    }
    if (callback_id_ != 0) {
      SodaCallbackRegistry::Get().Unregister(callback_id_);
      callback_id_ = 0;
    }
    if (native_client_) {
      native_client_->Shutdown();
      native_client_.reset();
    }
    native_endpoint_.reset();
  }

  const SodaBackendSelection selection_;
  const SodaNativeClientFactory native_client_factory_;

  scoped_refptr<base::SequencedTaskRunner> task_runner_;
  RecognitionBackendOptions options_;
  BackendStreamToken token_;
  std::weak_ptr<RecognitionBackendClient> client_;
  std::optional<SodaBackendResources> resources_;
  std::string canonical_primary_language_;
  std::string applied_language_primary_;
  std::unique_ptr<SodaNativeClient> native_client_;
  std::shared_ptr<SodaNativeCallbackEndpoint> native_endpoint_;
  uint32_t callback_id_ = 0;
  std::optional<SourceEpochId> source_epoch_;
  uint64_t first_source_epoch_frame_ = 0;
  SessionFrameIndex submitted_frames_ = 0;
  std::optional<ContextUpdateId> pending_context_update_;
  State state_ = State::kCreated;
  uint64_t writable_frames_ = 0;
  bool writable_callback_pending_ = false;

  SEQUENCE_CHECKER(sequence_checker_);
  base::WeakPtrFactory<SodaRecognitionBackend> weak_factory_{this};
};

}  // namespace

TypeValidationResult PreflightSodaRecognitionBackend(
    const SodaBackendSelection& selection,
    const std::string& primary_language) {
  return PreflightSodaRecognitionBackendForTesting(
      selection, primary_language,
      base::BindRepeating(
          [](SodaLibraryLoadMode load_mode,
             const base::FilePath& library_path)
              -> std::unique_ptr<SodaNativeClient> {
            return std::make_unique<SodaLibraryClient>(library_path, load_mode);
          },
          LibraryLoadMode(selection.runtime)));
}

TypeValidationResult PreflightSodaRecognitionBackendForTesting(
    const SodaBackendSelection& selection,
    const std::string& primary_language,
    SodaNativeClientFactory native_client_factory) {
  if (!IsLinuxDesktopSodaSupported()) {
    return {TypeValidationStatus::kUnsupported,
            "SODA requires an x86 CPU with SSE4.1."};
  }
  if (selection.runtime == SodaRuntimeKind::kGasrChromeOs &&
      selection.config_template_path.has_value()) {
    return {TypeValidationStatus::kInvalidArgument,
            "The gasr SODA runtime does not accept config templates."};
  }
  const auto discovered = DiscoverSodaResources(selection, primary_language);
  if (!discovered) {
    return {TypeValidationStatus::kInvalidArgument,
            "SODA library or requested language model is not installed."};
  }
  SodaBackendResources resources = discovered->resources;
  resources.config_template_path = selection.config_template_path;
  if (std::optional<std::string> resource_error =
          ValidateSodaResourceBounds(resources)) {
    return {TypeValidationStatus::kInvalidArgument,
            std::move(*resource_error)};
  }
  if (!native_client_factory) {
    return {TypeValidationStatus::kInvalidArgument,
            "SODA native client factory is missing."};
  }
  std::unique_ptr<SodaNativeClient> native_client =
      native_client_factory.Run(resources.library_path);
  if (!native_client || !native_client->is_loaded()) {
    return {TypeValidationStatus::kInvalidArgument,
            "Unable to load the SODA library or required ABI."};
  }
  return {};
}

std::unique_ptr<RecognitionBackend> CreateSodaRecognitionBackend(
    SodaBackendSelection selection) {
  const SodaLibraryLoadMode load_mode = LibraryLoadMode(selection.runtime);
  return CreateSodaRecognitionBackendForTesting(
      std::move(selection),
      base::BindRepeating(
          [](SodaLibraryLoadMode load_mode,
             const base::FilePath& library_path)
              -> std::unique_ptr<SodaNativeClient> {
            return std::make_unique<SodaLibraryClient>(library_path, load_mode);
          },
          load_mode));
}

std::unique_ptr<RecognitionBackend> CreateSodaRecognitionBackendForTesting(
    SodaBackendSelection selection,
    SodaNativeClientFactory native_client_factory) {
  return std::make_unique<SodaRecognitionBackend>(
      std::move(selection), std::move(native_client_factory));
}

}  // namespace speech_harness
