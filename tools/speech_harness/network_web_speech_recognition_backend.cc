#include "tools/speech_harness/network_web_speech_recognition_backend.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <curl/curl.h>

#include "base/functional/bind.h"
#include "base/location.h"
#include "base/memory/weak_ptr.h"
#include "base/numerics/checked_math.h"
#include "base/rand_util.h"
#include "base/strings/string_number_conversions.h"
#include "base/strings/string_util.h"
#include "base/task/sequenced_task_runner.h"
#include "base/threading/thread.h"
#include "third_party/flac/include/FLAC/stream_encoder.h"
#include "tools/speech_harness/network_web_speech_embedded_api_key.h"
#include "tools/speech_harness/network_web_speech_result_composer.h"

namespace speech_harness {
namespace {

constexpr char kWebServiceBaseUrl[] =
    "https://www.google.com/speech-api/full-duplex/v1";
constexpr char kDownstreamPath[] = "/down?";
constexpr char kUpstreamPath[] = "/up?";
constexpr char kApplicationParameter[] = "app=chromium";
constexpr char kOutputParameter[] = "output=pb";
constexpr uint32_t kMaxNetworkAlternatives = 30;
constexpr size_t kMaxResultsPerEvent = 64;
constexpr int kCurlPollMilliseconds = 50;

TypeValidationResult Valid() {
  return {TypeValidationStatus::kValid, {}};
}

TypeValidationResult Invalid(std::string diagnostic) {
  return {TypeValidationStatus::kInvalidArgument, std::move(diagnostic)};
}

TypeValidationResult Unsupported(std::string diagnostic) {
  return {TypeValidationStatus::kUnsupported, std::move(diagnostic)};
}

std::string_view EffectiveApiKey(
    const NetworkWebSpeechBackendSelection& selection) {
  return selection.api_key.empty()
             ? std::string_view(kEmbeddedNetworkWebSpeechApiKey)
             : std::string_view(selection.api_key);
}

NetworkWebSpeechBackendSelection ApplyEmbeddedApiKey(
    NetworkWebSpeechBackendSelection selection) {
  if (selection.api_key.empty()) {
    selection.api_key = kEmbeddedNetworkWebSpeechApiKey;
  }
  return selection;
}

bool EnsureCurlInitialized() {
  static const bool initialized = curl_global_init(CURL_GLOBAL_DEFAULT) == CURLE_OK;
  return initialized;
}

bool IsHttpOrigin(std::string_view origin) {
  return (base::StartsWith(origin, "https://") ||
          base::StartsWith(origin, "http://")) &&
         origin.find_first_of("\r\n") == std::string_view::npos;
}

class FlacEncoderDeleter {
 public:
  void operator()(FLAC__StreamEncoder* encoder) const {
    FLAC__stream_encoder_delete(encoder);
  }
};

class ProtoReader {
 public:
  explicit ProtoReader(std::span<const uint8_t> bytes) : bytes_(bytes) {}

  bool empty() const { return offset_ == bytes_.size(); }

  bool ReadTag(uint32_t* field_number, uint32_t* wire_type) {
    uint64_t tag = 0;
    if (!ReadVarint(&tag) || tag == 0 || tag > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    *field_number = static_cast<uint32_t>(tag >> 3);
    *wire_type = static_cast<uint32_t>(tag & 7);
    return *field_number != 0;
  }

  bool ReadVarint(uint64_t* value) {
    uint64_t parsed = 0;
    for (unsigned shift = 0; shift < 70; shift += 7) {
      if (offset_ == bytes_.size()) {
        return false;
      }
      const uint8_t byte = bytes_[offset_++];
      if (shift == 63 && (byte & 0xfe) != 0) {
        return false;
      }
      parsed |= static_cast<uint64_t>(byte & 0x7f) << shift;
      if ((byte & 0x80) == 0) {
        *value = parsed;
        return true;
      }
    }
    return false;
  }

  bool ReadFixed32(uint32_t* value) {
    if (bytes_.size() - offset_ < sizeof(uint32_t)) {
      return false;
    }
    *value = static_cast<uint32_t>(bytes_[offset_]) |
             (static_cast<uint32_t>(bytes_[offset_ + 1]) << 8) |
             (static_cast<uint32_t>(bytes_[offset_ + 2]) << 16) |
             (static_cast<uint32_t>(bytes_[offset_ + 3]) << 24);
    offset_ += sizeof(uint32_t);
    return true;
  }

  bool ReadBytes(std::span<const uint8_t>* value) {
    uint64_t size = 0;
    if (!ReadVarint(&size) || size > bytes_.size() - offset_) {
      return false;
    }
    *value = bytes_.subspan(offset_, static_cast<size_t>(size));
    offset_ += static_cast<size_t>(size);
    return true;
  }

  bool Skip(uint32_t wire_type) {
    uint64_t ignored = 0;
    uint32_t ignored32 = 0;
    std::span<const uint8_t> ignored_bytes;
    switch (wire_type) {
      case 0:
        return ReadVarint(&ignored);
      case 1:
        if (bytes_.size() - offset_ < sizeof(uint64_t)) {
          return false;
        }
        offset_ += sizeof(uint64_t);
        return true;
      case 2:
        return ReadBytes(&ignored_bytes);
      case 5:
        return ReadFixed32(&ignored32);
      default:
        return false;
    }
  }

 private:
  const std::span<const uint8_t> bytes_;
  size_t offset_ = 0;
};

struct ParsedNetworkEvent {
  int status = 0;
  bool has_status = false;
  std::vector<BackendRecognitionResult> results;
};

bool ParseAlternative(std::span<const uint8_t> bytes,
                      RecognitionHypothesis* hypothesis,
                      std::string* diagnostic) {
  ProtoReader reader(bytes);
  while (!reader.empty()) {
    uint32_t field = 0;
    uint32_t wire = 0;
    if (!reader.ReadTag(&field, &wire)) {
      *diagnostic = "Network speech alternative has a malformed protobuf tag.";
      return false;
    }
    if (field == 1 && wire == 2) {
      std::span<const uint8_t> transcript;
      if (!reader.ReadBytes(&transcript)) {
        *diagnostic = "Network speech transcript is truncated.";
        return false;
      }
      hypothesis->text.assign(reinterpret_cast<const char*>(transcript.data()),
                              transcript.size());
      if (!base::IsStringUTF8(hypothesis->text)) {
        *diagnostic = "Network speech transcript is not valid UTF-8.";
        return false;
      }
      continue;
    }
    if (field == 2 && wire == 5) {
      uint32_t encoded = 0;
      if (!reader.ReadFixed32(&encoded)) {
        *diagnostic = "Network speech confidence is truncated.";
        return false;
      }
      const float confidence = std::bit_cast<float>(encoded);
      if (std::isfinite(confidence) && confidence >= 0.0f && confidence <= 1.0f) {
        hypothesis->confidence = confidence;
      }
      continue;
    }
    if (!reader.Skip(wire)) {
      *diagnostic = "Network speech alternative has an unsupported protobuf field.";
      return false;
    }
  }
  return true;
}

bool ParseResult(std::span<const uint8_t> bytes,
                 uint32_t max_alternatives,
                 BackendRecognitionResult* result,
                 std::string* diagnostic) {
  ProtoReader reader(bytes);
  size_t alternative_count = 0;
  while (!reader.empty()) {
    uint32_t field = 0;
    uint32_t wire = 0;
    if (!reader.ReadTag(&field, &wire)) {
      *diagnostic = "Network speech result has a malformed protobuf tag.";
      return false;
    }
    if (field == 1 && wire == 2) {
      std::span<const uint8_t> alternative;
      if (!reader.ReadBytes(&alternative)) {
        *diagnostic = "Network speech alternative is truncated.";
        return false;
      }
      ++alternative_count;
      if (alternative_count <= max_alternatives) {
        RecognitionHypothesis hypothesis;
        if (!ParseAlternative(alternative, &hypothesis, diagnostic)) {
          return false;
        }
        result->hypotheses.push_back(std::move(hypothesis));
      }
      continue;
    }
    if (field == 2 && wire == 0) {
      uint64_t final = 0;
      if (!reader.ReadVarint(&final) || final > 1) {
        *diagnostic = "Network speech final flag is invalid.";
        return false;
      }
      result->is_final = final != 0;
      continue;
    }
    if (field == 3 && wire == 5) {
      uint32_t encoded = 0;
      if (!reader.ReadFixed32(&encoded)) {
        *diagnostic = "Network speech stability is truncated.";
        return false;
      }
      const float value = std::bit_cast<float>(encoded);
      if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
        *diagnostic = "Network speech stability is outside [0, 1].";
        return false;
      }
      // Stability predicts whether an interim chunk will change; it is not
      // recognition confidence and the canonical v1 result has no stability
      // field. Do not fabricate hypothesis confidence from it.
      continue;
    }
    if (!reader.Skip(wire)) {
      *diagnostic = "Network speech result has an unsupported protobuf field.";
      return false;
    }
  }
  return true;
}

bool ParseNetworkEvent(std::span<const uint8_t> bytes,
                       uint32_t max_alternatives,
                       ParsedNetworkEvent* event,
                       std::string* diagnostic) {
  ProtoReader reader(bytes);
  while (!reader.empty()) {
    uint32_t field = 0;
    uint32_t wire = 0;
    if (!reader.ReadTag(&field, &wire)) {
      *diagnostic = "Network speech event has a malformed protobuf tag.";
      return false;
    }
    if (field == 1 && wire == 0) {
      uint64_t status = 0;
      if (!reader.ReadVarint(&status) || status > 8) {
        *diagnostic = "Network speech event has an unknown status.";
        return false;
      }
      event->has_status = true;
      event->status = static_cast<int>(status);
      continue;
    }
    if (field == 2 && wire == 2) {
      if (event->results.size() == kMaxResultsPerEvent) {
        *diagnostic = "Network speech event contains too many results.";
        return false;
      }
      std::span<const uint8_t> result_bytes;
      if (!reader.ReadBytes(&result_bytes)) {
        *diagnostic = "Network speech result is truncated.";
        return false;
      }
      BackendRecognitionResult result;
      if (!ParseResult(result_bytes, max_alternatives, &result, diagnostic)) {
        return false;
      }
      event->results.push_back(std::move(result));
      continue;
    }
    if (field == 4 && wire == 0) {
      uint64_t endpoint = 0;
      if (!reader.ReadVarint(&endpoint) || endpoint > 3) {
        *diagnostic = "Network speech endpoint value is invalid.";
        return false;
      }
      continue;
    }
    if (!reader.Skip(wire)) {
      *diagnostic = "Network speech event has an unsupported protobuf field.";
      return false;
    }
  }
  return true;
}

ErrorCode ErrorCodeForNetworkStatus(int status) {
  switch (status) {
    case 1:
      return ErrorCode::kNoSpeech;
    case 2:
      return ErrorCode::kAborted;
    case 3:
      return ErrorCode::kAudioCapture;
    case 4:
      return ErrorCode::kNetwork;
    case 5:
      return ErrorCode::kNotAllowed;
    case 6:
      return ErrorCode::kServiceNotAllowed;
    case 7:
      return ErrorCode::kBadGrammar;
    case 8:
      return ErrorCode::kLanguageNotSupported;
    default:
      return ErrorCode::kBackendResultProtocolError;
  }
}

std::string EscapeQuery(CURL* easy, std::string_view value) {
  char* escaped = curl_easy_escape(easy, value.data(),
                                   static_cast<int>(value.size()));
  if (!escaped) {
    return {};
  }
  std::string result(escaped);
  curl_free(escaped);
  return result;
}

class NetworkWebSpeechRecognitionBackend final : public RecognitionBackend {
 public:
  explicit NetworkWebSpeechRecognitionBackend(
      NetworkWebSpeechBackendSelection selection)
      : selection_(ApplyEmbeddedApiKey(std::move(selection))),
        worker_thread_("web-speech-network") {}

  ~NetworkWebSpeechRecognitionBackend() override {
    SignalAbort();
    if (worker_thread_.IsRunning()) {
      worker_thread_.Stop();
    }
    std::fill(selection_.api_key.begin(), selection_.api_key.end(), '\0');
  }

  BackendStartResult Start(
      const RecognitionBackendOptions& options,
      BackendStreamToken token,
      std::weak_ptr<RecognitionBackendClient> client) override {
    Lifecycle expected = Lifecycle::kCreated;
    if (!lifecycle_.compare_exchange_strong(expected, Lifecycle::kStarting)) {
      return {BackendStartStatus::kRejected,
              "Network Web Speech backend can start only once."};
    }
    TypeValidationResult validation = ValidateStart(options, token, client);
    if (!validation.ok()) {
      lifecycle_.store(Lifecycle::kTerminal);
      return {validation.status == TypeValidationStatus::kUnsupported
                  ? BackendStartStatus::kUnsupported
                  : BackendStartStatus::kRejected,
              std::move(validation.diagnostic)};
    }

    options_ = options;
    token_ = token;
    client_ = std::move(client);
    callback_task_runner_ = base::SequencedTaskRunner::GetCurrentDefault();
    owner_weak_ = weak_factory_.GetWeakPtr();
    if (!worker_thread_.Start()) {
      lifecycle_.store(Lifecycle::kTerminal);
      return {BackendStartStatus::kRejected,
              "Unable to start the network Web Speech I/O sequence."};
    }
    if (!worker_thread_.task_runner()->PostTask(
            FROM_HERE,
            base::BindOnce(&NetworkWebSpeechRecognitionBackend::RunWorker,
                           base::Unretained(this)))) {
      SignalAbort();
      worker_thread_.Stop();
      lifecycle_.store(Lifecycle::kTerminal);
      return {BackendStartStatus::kRejected,
              "Unable to schedule network Web Speech startup."};
    }
    return {BackendStartStatus::kPending, {}};
  }

  AudioSubmitResult SubmitAudio(const BackendAudioFrame& frame) override {
    if (lifecycle_.load() != Lifecycle::kReady) {
      return {AudioSubmitStatus::kClosed, frame.frame_count, 0,
              "Network Web Speech is not accepting audio."};
    }
    std::optional<std::string> frame_error = ValidateAudioFrame(frame);
    if (frame_error.has_value()) {
      return {AudioSubmitStatus::kProtocolError, frame.frame_count, 0,
              std::move(*frame_error)};
    }
    if (frame.first_session_frame != accepted_session_frames_) {
      return {AudioSubmitStatus::kProtocolError, frame.frame_count, 0,
              "Network Web Speech received an out-of-order PCM range."};
    }

    uint64_t writable = 0;
    {
      std::lock_guard<std::mutex> guard(shared_.mutex);
      if (!shared_.accepting || shared_.abort_requested ||
          shared_.end_requested) {
        return {AudioSubmitStatus::kClosed, frame.frame_count, 0,
                "Network Web Speech audio admission is closed."};
      }
      writable = selection_.audio_capacity_frames - shared_.retained_frames;
      if (frame.frame_count > writable) {
        return {AudioSubmitStatus::kBackpressured, frame.frame_count, writable,
                "Network Web Speech adapter credit is exhausted."};
      }
      shared_.audio.push_back(frame);
      shared_.retained_frames += frame.frame_count;
      writable -= frame.frame_count;
    }
    accepted_session_frames_ += frame.frame_count;
    WakeWorker();
    return {AudioSubmitStatus::kAccepted, 0, writable, {}};
  }

  BackendCommandResult UpdateContext(
      RecognitionContextUpdate update) override {
    if (lifecycle_.load() != Lifecycle::kReady) {
      return {BackendCommandStatus::kClosed,
              "Network Web Speech cannot update context after audio closure."};
    }
    return {BackendCommandStatus::kUnsupported,
            "Runtime phrase updates are not supported by the network Web "
            "Speech protocol."};
  }

  BackendCommandResult SourceBoundaryBarrier(SourceBoundary) override {
    if (lifecycle_.load() != Lifecycle::kReady) {
      return {BackendCommandStatus::kClosed,
              "Network Web Speech cannot accept a source boundary after audio "
              "closure."};
    }
    return {BackendCommandStatus::kUnsupported,
            "Network Web Speech cannot separate delayed recognition results "
            "across source reconnects."};
  }

  EndOfAudioResult EndOfAudio() override {
    {
      // Serialize the end-of-audio linearization point with worker-side HTTP
      // completion checks. A transfer that closes before this lock records the
      // request must be reported as a network failure, not a successful drain.
      std::lock_guard<std::mutex> guard(shared_.mutex);
      Lifecycle expected = Lifecycle::kReady;
      if (!lifecycle_.compare_exchange_strong(expected, Lifecycle::kDraining) ||
          shared_.abort_requested || shared_.end_requested) {
        return {EndOfAudioStatus::kClosed,
                "Network Web Speech end-of-audio was already requested or the "
                "backend closed."};
      }
      shared_.accepting = false;
      shared_.end_requested = true;
    }
    WakeWorker();
    return {EndOfAudioStatus::kAccepted, {}};
  }

  void Abort() override {
    Lifecycle state = lifecycle_.load();
    while (state != Lifecycle::kAborted && state != Lifecycle::kTerminal) {
      if (lifecycle_.compare_exchange_weak(state, Lifecycle::kAborted)) {
        SignalAbort();
        return;
      }
    }
  }

 private:
  enum class Lifecycle {
    kCreated,
    kStarting,
    kReady,
    kDraining,
    kAborted,
    kTerminal,
  };

  struct SharedState {
    std::mutex mutex;
    std::deque<BackendAudioFrame> audio;
    uint64_t retained_frames = 0;
    bool accepting = false;
    bool end_requested = false;
    bool abort_requested = false;
    bool writable_notification_pending = false;
    CURLM* multi_handle = nullptr;
  };

  TypeValidationResult ValidateStart(
      const RecognitionBackendOptions& options,
      BackendStreamToken token,
      const std::weak_ptr<RecognitionBackendClient>& client) const {
    TypeValidationResult selection_validation =
        PreflightNetworkWebSpeechRecognitionBackend(selection_);
    if (!selection_validation.ok()) {
      return selection_validation;
    }
    TypeValidationResult pcm = ValidateV1PcmCapabilities(options.pcm);
    if (!pcm.ok()) {
      return pcm;
    }
    if (options.pcm.channel_count != 1 ||
        options.pcm.channel_layout != PcmChannelLayout::kMono) {
      return Unsupported("Network Web Speech currently accepts mono PCM only.");
    }
    if (options.pcm.sample_rate_hz < 8000 ||
        options.pcm.sample_rate_hz > 192000) {
      return Unsupported(
          "Network Web Speech sample rate is outside the supported FLAC range.");
    }
    if (!ValidateLanguageTag(options.primary_language).ok()) {
      return Invalid("Network Web Speech language must be a valid BCP 47 tag.");
    }
    if (options.max_alternatives == 0 ||
        options.max_alternatives > kMaxNetworkAlternatives) {
      return Unsupported(
          "Network Web Speech alternatives must be between 1 and 30.");
    }
    if (options.on_device == OnDevicePreference::kRequireOnDevice ||
        !options.allow_cloud_fallback) {
      return Unsupported(
          "Network Web Speech requires explicit cloud recognition permission.");
    }
    if (!options.initial_context.phrases.empty()) {
      return Unsupported(
          "Network Web Speech cannot map local phrase-bias context to URL "
          "grammars.");
    }
    if (token.stream_id == 0 || token.generation == 0 || client.expired()) {
      return Invalid("Network Web Speech received an invalid callback endpoint.");
    }
    return Valid();
  }

  std::optional<std::string> ValidateAudioFrame(
      const BackendAudioFrame& frame) const {
    if (!frame.samples || frame.frame_count == 0 ||
        frame.frame_count > selection_.max_submission_frames) {
      return "Network Web Speech received an invalid PCM view.";
    }
    base::CheckedNumeric<size_t> end(frame.first_sample);
    end += frame.frame_count;
    if (!end.IsValid() || end.ValueOrDie() > frame.samples->size()) {
      return "Network Web Speech PCM view exceeds its immutable storage.";
    }
    return std::nullopt;
  }

  void SignalAbort() {
    CURLM* multi = nullptr;
    {
      std::lock_guard<std::mutex> guard(shared_.mutex);
      shared_.abort_requested = true;
      shared_.accepting = false;
      shared_.audio.clear();
      shared_.retained_frames = 0;
      shared_.writable_notification_pending = false;
      multi = shared_.multi_handle;
    }
    if (multi) {
      curl_multi_wakeup(multi);
    }
  }

  void WakeWorker() {
    CURLM* multi = nullptr;
    {
      std::lock_guard<std::mutex> guard(shared_.mutex);
      multi = shared_.multi_handle;
    }
    if (multi) {
      curl_multi_wakeup(multi);
    }
  }

  bool AbortRequested() {
    std::lock_guard<std::mutex> guard(shared_.mutex);
    return shared_.abort_requested;
  }

  bool EndRequestedAndAudioEmpty() {
    std::lock_guard<std::mutex> guard(shared_.mutex);
    return shared_.end_requested && shared_.audio.empty();
  }

  std::optional<BackendAudioFrame> TakeAudio() {
    std::lock_guard<std::mutex> guard(shared_.mutex);
    if (shared_.audio.empty()) {
      return std::nullopt;
    }
    BackendAudioFrame frame = std::move(shared_.audio.front());
    shared_.audio.pop_front();
    return frame;
  }

  void ReleaseFrameCredit(uint64_t frames) {
    bool schedule = false;
    {
      std::lock_guard<std::mutex> guard(shared_.mutex);
      if (frames > shared_.retained_frames) {
        worker_error_ = "Network Web Speech PCM credit accounting underflowed.";
        return;
      }
      shared_.retained_frames -= frames;
      if (!shared_.abort_requested &&
          !shared_.writable_notification_pending) {
        shared_.writable_notification_pending = true;
        schedule = true;
      }
    }
    if (schedule &&
        !callback_task_runner_->PostTask(
            FROM_HERE,
            base::BindOnce(
                &NetworkWebSpeechRecognitionBackend::DeliverWritable,
                owner_weak_))) {
      std::lock_guard<std::mutex> guard(shared_.mutex);
      shared_.writable_notification_pending = false;
      worker_error_ =
          "Network Web Speech could not post writable capacity.";
    }
  }

  void DeliverWritable() {
    uint64_t writable = 0;
    {
      std::lock_guard<std::mutex> guard(shared_.mutex);
      shared_.writable_notification_pending = false;
      if (shared_.abort_requested) {
        return;
      }
      writable =
          selection_.audio_capacity_frames - shared_.retained_frames;
    }
    if (auto client = client_.lock()) {
      client->OnBackendWritable(token_, writable);
    }
  }

  static FLAC__StreamEncoderWriteStatus FlacWriteCallback(
      const FLAC__StreamEncoder*,
      const FLAC__byte buffer[],
      size_t bytes,
      unsigned,
      unsigned,
      void* client_data) {
    auto* self = static_cast<NetworkWebSpeechRecognitionBackend*>(client_data);
    return self->AppendEncodedAudio(buffer, bytes)
               ? FLAC__STREAM_ENCODER_WRITE_STATUS_OK
               : FLAC__STREAM_ENCODER_WRITE_STATUS_FATAL_ERROR;
  }

  bool AppendEncodedAudio(const uint8_t* bytes, size_t byte_count) {
    const size_t pending = upload_bytes_.size() - upload_offset_;
    if (byte_count > selection_.max_encoded_audio_bytes - pending) {
      worker_error_ = "Network Web Speech FLAC staging exceeded its byte bound.";
      return false;
    }
    if (upload_offset_ != 0) {
      std::move(upload_bytes_.begin() + upload_offset_, upload_bytes_.end(),
                upload_bytes_.begin());
      upload_bytes_.resize(pending);
      upload_offset_ = 0;
    }
    upload_bytes_.insert(upload_bytes_.end(), bytes, bytes + byte_count);
    return true;
  }

  static size_t UploadReadCallback(char* buffer,
                                   size_t item_size,
                                   size_t item_count,
                                   void* client_data) {
    auto* self = static_cast<NetworkWebSpeechRecognitionBackend*>(client_data);
    if (item_size != 0 &&
        item_count > std::numeric_limits<size_t>::max() / item_size) {
      self->worker_error_ = "Network Web Speech upload buffer size overflowed.";
      return CURL_READFUNC_ABORT;
    }
    return self->ReadUpload(buffer, item_size * item_count);
  }

  size_t ReadUpload(char* destination, size_t capacity) {
    if (AbortRequested()) {
      return CURL_READFUNC_ABORT;
    }
    const size_t available = upload_bytes_.size() - upload_offset_;
    if (available != 0) {
      const size_t copied = std::min(available, capacity);
      std::memcpy(destination, upload_bytes_.data() + upload_offset_, copied);
      upload_offset_ += copied;
      if (upload_offset_ == upload_bytes_.size()) {
        upload_bytes_.clear();
        upload_offset_ = 0;
      }
      return copied;
    }
    if (flac_finished_) {
      upload_eof_delivered_ = true;
      return 0;
    }
    upload_paused_ = true;
    return CURL_READFUNC_PAUSE;
  }

  static size_t DownstreamWriteCallback(char* data,
                                        size_t item_size,
                                        size_t item_count,
                                        void* client_data) {
    auto* self = static_cast<NetworkWebSpeechRecognitionBackend*>(client_data);
    if (item_size != 0 &&
        item_count > std::numeric_limits<size_t>::max() / item_size) {
      self->worker_error_ =
          "Network Web Speech downstream buffer size overflowed.";
      return 0;
    }
    const size_t bytes = item_size * item_count;
    return self->ConsumeDownstream(
               std::span<const uint8_t>(
              reinterpret_cast<const uint8_t*>(data), bytes))
               ? bytes
               : 0;
  }

  static size_t DiscardWriteCallback(char*,
                                     size_t item_size,
                                     size_t item_count,
                                     void*) {
    if (item_size != 0 &&
        item_count > std::numeric_limits<size_t>::max() / item_size) {
      return 0;
    }
    return item_size * item_count;
  }

  bool ConsumeDownstream(std::span<const uint8_t> bytes) {
    const size_t pending = downstream_bytes_.size() - downstream_offset_;
    if (bytes.size() > selection_.max_downstream_buffer_bytes - pending) {
      worker_error_ =
          "Network Web Speech downstream staging exceeded its byte bound.";
      return false;
    }
    if (downstream_offset_ != 0) {
      std::move(downstream_bytes_.begin() + downstream_offset_,
                downstream_bytes_.end(), downstream_bytes_.begin());
      downstream_bytes_.resize(pending);
      downstream_offset_ = 0;
    }
    downstream_bytes_.insert(downstream_bytes_.end(), bytes.begin(), bytes.end());

    while (downstream_bytes_.size() - downstream_offset_ >= 4) {
      const uint8_t* header = downstream_bytes_.data() + downstream_offset_;
      const uint32_t frame_size =
          (static_cast<uint32_t>(header[0]) << 24) |
          (static_cast<uint32_t>(header[1]) << 16) |
          (static_cast<uint32_t>(header[2]) << 8) |
          static_cast<uint32_t>(header[3]);
      if (frame_size > selection_.max_downstream_frame_bytes) {
        worker_error_ = "Network Web Speech response frame exceeds its bound.";
        return false;
      }
      if (downstream_bytes_.size() - downstream_offset_ - 4 < frame_size) {
        break;
      }
      const std::span<const uint8_t> frame(
          downstream_bytes_.data() + downstream_offset_ + 4, frame_size);
      if (!ProcessNetworkEvent(frame)) {
        return false;
      }
      downstream_offset_ += 4 + frame_size;
    }
    if (downstream_offset_ == downstream_bytes_.size()) {
      downstream_bytes_.clear();
      downstream_offset_ = 0;
    }
    return true;
  }

  bool ProcessNetworkEvent(std::span<const uint8_t> bytes) {
    ParsedNetworkEvent event;
    if (!ParseNetworkEvent(bytes, options_.max_alternatives, &event,
                           &worker_error_)) {
      return false;
    }
    if (event.has_status && event.status != 0) {
      lifecycle_.store(Lifecycle::kTerminal);
      PostError({ErrorCodeForNetworkStatus(event.status),
                 "The network Web Speech service returned a recognition "
                 "error."});
      service_error_posted_ = true;
      return false;
    }
    if (event.results.empty()) {
      return true;
    }
    std::vector<BackendRecognitionResult> composed_results;
    TypeValidationResult composed = ComposeNetworkWebSpeechEventResults(
        std::move(event.results), options_.max_alternatives,
        &composed_results);
    if (!composed.ok()) {
      worker_error_ = std::move(composed.diagnostic);
      return false;
    }
    saw_recognition_outcome_ = true;
    PostResults(std::move(composed_results));
    return true;
  }

  bool EncodePendingAudio() {
    constexpr size_t kMaxFramesPerIteration = 8;
    size_t encoded = 0;
    while (encoded < kMaxFramesPerIteration) {
      std::optional<BackendAudioFrame> frame = TakeAudio();
      if (!frame.has_value()) {
        break;
      }
      flac_samples_.resize(frame->frame_count);
      const int16_t* samples = frame->samples->data() + frame->first_sample;
      for (size_t index = 0; index < flac_samples_.size(); ++index) {
        flac_samples_[index] = samples[index];
      }
      if (!FLAC__stream_encoder_process_interleaved(
              flac_encoder_.get(), flac_samples_.data(),
              static_cast<unsigned>(frame->frame_count))) {
        if (worker_error_.empty()) {
          worker_error_ = "Network Web Speech FLAC encoding failed.";
        }
        return false;
      }
      const uint64_t copied_frame_count = frame->frame_count;
      frame->samples.reset();
      ReleaseFrameCredit(copied_frame_count);
      ++encoded;
    }
    return true;
  }

  bool FinishFlacIfReady() {
    if (flac_finished_ || !EndRequestedAndAudioEmpty()) {
      return true;
    }
    if (!FLAC__stream_encoder_finish(flac_encoder_.get())) {
      if (worker_error_.empty()) {
        worker_error_ = "Network Web Speech could not finish the FLAC stream.";
      }
      return false;
    }
    flac_finished_ = true;
    return true;
  }

  bool ConfigureCommonCurlOptions(CURL* easy, char* error_buffer) {
    return curl_easy_setopt(easy, CURLOPT_NOSIGNAL, 1L) == CURLE_OK &&
           curl_easy_setopt(
               easy, CURLOPT_CONNECTTIMEOUT_MS,
               static_cast<long>(selection_.connect_timeout.InMilliseconds())) ==
               CURLE_OK &&
           curl_easy_setopt(easy, CURLOPT_TCP_KEEPALIVE, 1L) == CURLE_OK &&
           curl_easy_setopt(easy, CURLOPT_ACCEPT_ENCODING, "") == CURLE_OK &&
           curl_easy_setopt(easy, CURLOPT_REFERER,
                            selection_.origin_url.c_str()) == CURLE_OK &&
           curl_easy_setopt(easy, CURLOPT_ERRORBUFFER, error_buffer) == CURLE_OK;
  }

  bool SetupWorker() {
    flac_encoder_.reset(FLAC__stream_encoder_new());
    if (!flac_encoder_ ||
        !FLAC__stream_encoder_set_channels(flac_encoder_.get(), 1) ||
        !FLAC__stream_encoder_set_bits_per_sample(flac_encoder_.get(), 16) ||
        !FLAC__stream_encoder_set_sample_rate(flac_encoder_.get(),
                                               options_.pcm.sample_rate_hz) ||
        !FLAC__stream_encoder_set_compression_level(flac_encoder_.get(), 0)) {
      worker_error_ = "Unable to configure the network Web Speech FLAC encoder.";
      return false;
    }
    upload_bytes_.reserve(selection_.max_encoded_audio_bytes);
    downstream_bytes_.reserve(selection_.max_downstream_buffer_bytes);
    if (FLAC__stream_encoder_init_stream(flac_encoder_.get(), FlacWriteCallback,
                                         nullptr, nullptr, nullptr, this) !=
        FLAC__STREAM_ENCODER_INIT_STATUS_OK) {
      worker_error_ = "Unable to initialize the network Web Speech FLAC encoder.";
      return false;
    }

    multi_ = curl_multi_init();
    downstream_ = curl_easy_init();
    upstream_ = curl_easy_init();
    if (!multi_ || !downstream_ || !upstream_) {
      worker_error_ = "Unable to initialize network Web Speech HTTP handles.";
      return false;
    }

    const std::string request_key =
        base::HexEncode(base::RandBytesAsString(sizeof(uint64_t)));
    const std::string escaped_key = EscapeQuery(downstream_, selection_.api_key);
    const std::string escaped_language =
        EscapeQuery(upstream_, options_.primary_language);
    if (escaped_key.empty() || escaped_language.empty()) {
      worker_error_ = "Unable to encode network Web Speech request parameters.";
      return false;
    }
    downstream_url_ = std::string(kWebServiceBaseUrl) + kDownstreamPath +
                      "key=" + escaped_key + "&pair=" + request_key + "&" +
                      kOutputParameter;
    upstream_url_ = std::string(kWebServiceBaseUrl) + kUpstreamPath +
                    "key=" + escaped_key + "&pair=" + request_key + "&" +
                    kOutputParameter + "&lang=" + escaped_language +
                    (options_.mask_offensive_words ? "&pFilter=2"
                                                   : "&pFilter=0") +
                    "&maxAlternatives=" +
                    base::NumberToString(options_.max_alternatives) + "&" +
                    kApplicationParameter +
                    (options_.continuous ? "&continuous" : "&endpoint=1") +
                    (options_.interim_results ? "&interim" : "");

    if (!ConfigureCommonCurlOptions(downstream_, downstream_error_) ||
        !ConfigureCommonCurlOptions(upstream_, upstream_error_) ||
        curl_easy_setopt(downstream_, CURLOPT_URL, downstream_url_.c_str()) !=
            CURLE_OK ||
        curl_easy_setopt(downstream_, CURLOPT_WRITEFUNCTION,
                         DownstreamWriteCallback) != CURLE_OK ||
        curl_easy_setopt(downstream_, CURLOPT_WRITEDATA, this) != CURLE_OK ||
        curl_easy_setopt(upstream_, CURLOPT_URL, upstream_url_.c_str()) !=
            CURLE_OK ||
        curl_easy_setopt(upstream_, CURLOPT_UPLOAD, 1L) != CURLE_OK ||
        curl_easy_setopt(upstream_, CURLOPT_CUSTOMREQUEST, "POST") != CURLE_OK ||
        curl_easy_setopt(upstream_, CURLOPT_INFILESIZE_LARGE,
                         static_cast<curl_off_t>(-1)) != CURLE_OK ||
        curl_easy_setopt(upstream_, CURLOPT_READFUNCTION, UploadReadCallback) !=
            CURLE_OK ||
        curl_easy_setopt(upstream_, CURLOPT_READDATA, this) != CURLE_OK ||
        curl_easy_setopt(upstream_, CURLOPT_WRITEFUNCTION,
                         DiscardWriteCallback) != CURLE_OK ||
        curl_easy_setopt(upstream_, CURLOPT_WRITEDATA, this) != CURLE_OK) {
      worker_error_ = "Unable to configure network Web Speech HTTP requests.";
      return false;
    }

    const std::string content_type =
        "Content-Type: audio/x-flac; rate=" +
        base::NumberToString(options_.pcm.sample_rate_hz);
    upstream_headers_ = curl_slist_append(upstream_headers_, content_type.c_str());
    upstream_headers_ = curl_slist_append(upstream_headers_,
                                          "Transfer-Encoding: chunked");
    upstream_headers_ = curl_slist_append(upstream_headers_, "Expect:");
    if (!upstream_headers_ ||
        curl_easy_setopt(upstream_, CURLOPT_HTTPHEADER, upstream_headers_) !=
            CURLE_OK ||
        curl_multi_add_handle(multi_, downstream_) != CURLM_OK ||
        curl_multi_add_handle(multi_, upstream_) != CURLM_OK) {
      worker_error_ = "Unable to activate network Web Speech HTTP requests.";
      return false;
    }
    downstream_added_ = true;
    upstream_added_ = true;
    {
      std::lock_guard<std::mutex> guard(shared_.mutex);
      shared_.multi_handle = multi_;
      shared_.accepting = true;
    }
    return true;
  }

  bool EndOfAudioFullyUploaded() {
    {
      std::lock_guard<std::mutex> guard(shared_.mutex);
      if (!shared_.end_requested || !shared_.audio.empty() ||
          shared_.retained_frames != 0) {
        return false;
      }
    }
    return flac_finished_ && upload_eof_delivered_ &&
           upload_offset_ == upload_bytes_.size();
  }

  bool HandleCompletedTransfers() {
    bool transfer_completed = false;
    int messages_remaining = 0;
    while (CURLMsg* message = curl_multi_info_read(multi_, &messages_remaining)) {
      if (message->msg != CURLMSG_DONE) {
        continue;
      }
      CURL* easy = message->easy_handle;
      long response_code = 0;
      curl_easy_getinfo(easy, CURLINFO_RESPONSE_CODE, &response_code);
      if (easy == downstream_) {
        downstream_done_ = true;
        downstream_added_ = false;
      } else if (easy == upstream_) {
        upstream_done_ = true;
        upstream_added_ = false;
      } else {
        worker_error_ = "Network Web Speech completed an unknown HTTP request.";
        return false;
      }
      curl_multi_remove_handle(multi_, easy);
      transfer_completed = true;
      if (message->data.result != CURLE_OK || response_code != 200) {
        if (worker_error_.empty()) {
          worker_error_ =
              "Network Web Speech HTTP transport failed before completion.";
        }
        return false;
      }
    }
    if (transfer_completed && !EndOfAudioFullyUploaded()) {
      std::lock_guard<std::mutex> guard(shared_.mutex);
      // Stop admission immediately. A successful HTTP status does not make
      // early closure successful: after either half closes, the paired stream
      // cannot consume queued PCM or honor the continuous recognition
      // contract. End-of-audio is complete only after every accepted frame,
      // encoded byte, and upload EOF has reached libcurl.
      shared_.accepting = false;
      worker_error_ =
          "Network Web Speech HTTP stream closed before all accepted audio "
          "was uploaded.";
      return false;
    }
    return true;
  }

  void RunWorker() {
    if (!SetupWorker()) {
      lifecycle_.store(Lifecycle::kTerminal);
      PostError({ErrorCode::kBackendStartupFailed,
                 worker_error_.empty()
                     ? "Network Web Speech startup failed."
                     : std::move(worker_error_)});
      CleanupWorker();
      return;
    }

    lifecycle_.store(Lifecycle::kReady);
    BackendCapabilities capabilities;
    capabilities.max_submission_frames = selection_.max_submission_frames;
    capabilities.audio_capacity_frames = selection_.audio_capacity_frames;
    capabilities.initial_writable_frames = selection_.audio_capacity_frames;
    capabilities.supports_context_updates = false;
    capabilities.supports_source_boundaries = false;
    capabilities.reports_result_timing = false;
    capabilities.reports_language = false;
    capabilities.reports_speech_activity = false;
    capabilities.max_alternatives = kMaxNetworkAlternatives;
    if (!PostReady(capabilities)) {
      worker_error_ =
          "Network Web Speech could not post backend readiness.";
      lifecycle_.store(Lifecycle::kTerminal);
      CleanupWorker();
      return;
    }

    bool failed = false;
    while (!AbortRequested()) {
      if (!EncodePendingAudio() || !FinishFlacIfReady()) {
        failed = true;
        break;
      }
      if (upload_paused_ &&
          (upload_bytes_.size() != upload_offset_ || flac_finished_)) {
        upload_paused_ = false;
        if (curl_easy_pause(upstream_, CURLPAUSE_CONT) != CURLE_OK) {
          worker_error_ = "Network Web Speech upload could not resume.";
          failed = true;
          break;
        }
      }

      int running_handles = 0;
      CURLMcode perform_result =
          curl_multi_perform(multi_, &running_handles);
      if (perform_result != CURLM_OK) {
        worker_error_ = "Network Web Speech HTTP multiplexing failed.";
        failed = true;
        break;
      }
      if (!HandleCompletedTransfers()) {
        failed = true;
        break;
      }
      if (downstream_done_ && upstream_done_) {
        break;
      }

      int ready_descriptors = 0;
      const CURLMcode poll_result =
          curl_multi_poll(multi_, nullptr, 0, kCurlPollMilliseconds,
                          &ready_descriptors);
      if (poll_result != CURLM_OK) {
        worker_error_ = "Network Web Speech HTTP polling failed.";
        failed = true;
        break;
      }
    }

    const bool aborted = AbortRequested();
    if (!aborted && !failed && downstream_done_ && upstream_done_) {
      const bool end_requested = [&]() {
        std::lock_guard<std::mutex> guard(shared_.mutex);
        return shared_.end_requested;
      }();
      if (!end_requested) {
        worker_error_ = "Network Web Speech closed before end-of-audio.";
        failed = true;
      } else if (downstream_bytes_.size() != downstream_offset_) {
        worker_error_ = "Network Web Speech closed with a partial response frame.";
        failed = true;
      } else {
        if (!saw_recognition_outcome_) {
          BackendNoMatchEvent no_match;
          no_match.reason = BackendNoMatchReason::kBackendNoMatch;
          PostNoMatch(std::move(no_match));
        }
        lifecycle_.store(Lifecycle::kTerminal);
        PostStopped({BackendStopReason::kEndOfAudio,
                     BackendEndpointReason::kExplicitEndOfAudio});
      }
    }
    if (!aborted && failed && !service_error_posted_) {
      lifecycle_.store(Lifecycle::kTerminal);
      PostError({ErrorCode::kNetwork,
                 worker_error_.empty()
                     ? "Network Web Speech transport failed."
                     : std::move(worker_error_)});
    }
    CleanupWorker();
  }

  void CleanupWorker() {
    {
      std::lock_guard<std::mutex> guard(shared_.mutex);
      shared_.multi_handle = nullptr;
      shared_.accepting = false;
      shared_.audio.clear();
      shared_.retained_frames = 0;
    }
    if (multi_ && downstream_ && downstream_added_) {
      curl_multi_remove_handle(multi_, downstream_);
    }
    if (multi_ && upstream_ && upstream_added_) {
      curl_multi_remove_handle(multi_, upstream_);
    }
    if (downstream_) {
      curl_easy_cleanup(downstream_);
      downstream_ = nullptr;
    }
    if (upstream_) {
      curl_easy_cleanup(upstream_);
      upstream_ = nullptr;
    }
    if (upstream_headers_) {
      curl_slist_free_all(upstream_headers_);
      upstream_headers_ = nullptr;
    }
    if (multi_) {
      curl_multi_cleanup(multi_);
      multi_ = nullptr;
    }
    std::fill(downstream_url_.begin(), downstream_url_.end(), '\0');
    std::fill(upstream_url_.begin(), upstream_url_.end(), '\0');
  }

  bool PostReady(BackendCapabilities capabilities) {
    return callback_task_runner_->PostTask(
        FROM_HERE,
        base::BindOnce(
            [](std::weak_ptr<RecognitionBackendClient> weak_client,
               BackendStreamToken token, BackendCapabilities posted) {
              if (auto client = weak_client.lock()) {
                client->OnBackendReady(token, std::move(posted));
              }
            },
            client_, token_, std::move(capabilities)));
  }

  void PostResults(std::vector<BackendRecognitionResult> results) {
    callback_task_runner_->PostTask(
        FROM_HERE,
        base::BindOnce(
            [](std::weak_ptr<RecognitionBackendClient> weak_client,
               BackendStreamToken token,
               std::vector<BackendRecognitionResult> posted_results) {
              if (auto client = weak_client.lock()) {
                client->OnBackendResults(token, std::move(posted_results));
              }
            },
            client_, token_, std::move(results)));
  }

  void PostNoMatch(BackendNoMatchEvent no_match) {
    callback_task_runner_->PostTask(
        FROM_HERE,
        base::BindOnce(
            [](std::weak_ptr<RecognitionBackendClient> weak_client,
               BackendStreamToken token, BackendNoMatchEvent posted_no_match) {
              if (auto client = weak_client.lock()) {
                client->OnBackendNoMatch(token, std::move(posted_no_match));
              }
            },
            client_, token_, std::move(no_match)));
  }

  void PostError(BackendError error) {
    callback_task_runner_->PostTask(
        FROM_HERE,
        base::BindOnce(
            [](std::weak_ptr<RecognitionBackendClient> weak_client,
               BackendStreamToken token, BackendError posted_error) {
              if (auto client = weak_client.lock()) {
                client->OnBackendError(token, std::move(posted_error));
              }
            },
            client_, token_, std::move(error)));
  }

  void PostStopped(BackendStopEvent stop) {
    callback_task_runner_->PostTask(
        FROM_HERE,
        base::BindOnce(
            [](std::weak_ptr<RecognitionBackendClient> weak_client,
               BackendStreamToken token, BackendStopEvent posted_stop) {
              if (auto client = weak_client.lock()) {
                client->OnBackendStopped(token, std::move(posted_stop));
              }
            },
            client_, token_, std::move(stop)));
  }

  NetworkWebSpeechBackendSelection selection_;
  std::atomic<Lifecycle> lifecycle_{Lifecycle::kCreated};
  RecognitionBackendOptions options_;
  BackendStreamToken token_;
  std::weak_ptr<RecognitionBackendClient> client_;
  scoped_refptr<base::SequencedTaskRunner> callback_task_runner_;
  base::Thread worker_thread_;
  SharedState shared_;
  SessionFrameIndex accepted_session_frames_ = 0;

  std::unique_ptr<FLAC__StreamEncoder, FlacEncoderDeleter> flac_encoder_;
  std::vector<FLAC__int32> flac_samples_;
  std::vector<uint8_t> upload_bytes_;
  size_t upload_offset_ = 0;
  bool flac_finished_ = false;
  bool upload_eof_delivered_ = false;
  bool upload_paused_ = false;

  CURLM* multi_ = nullptr;
  CURL* downstream_ = nullptr;
  CURL* upstream_ = nullptr;
  curl_slist* upstream_headers_ = nullptr;
  bool downstream_added_ = false;
  bool upstream_added_ = false;
  bool downstream_done_ = false;
  bool upstream_done_ = false;
  char downstream_error_[CURL_ERROR_SIZE] = {};
  char upstream_error_[CURL_ERROR_SIZE] = {};
  std::string downstream_url_;
  std::string upstream_url_;
  std::vector<uint8_t> downstream_bytes_;
  size_t downstream_offset_ = 0;
  bool saw_recognition_outcome_ = false;
  bool service_error_posted_ = false;
  std::string worker_error_;
  base::WeakPtr<NetworkWebSpeechRecognitionBackend> owner_weak_;
  base::WeakPtrFactory<NetworkWebSpeechRecognitionBackend> weak_factory_{this};
};

}  // namespace

TypeValidationResult PreflightNetworkWebSpeechRecognitionBackend(
    const NetworkWebSpeechBackendSelection& selection) {
  const std::string_view api_key = EffectiveApiKey(selection);
  if (api_key.empty() || api_key.size() > 4096 ||
      api_key.find_first_of("\r\n") != std::string_view::npos) {
    return Invalid(
        "Network Web Speech requires its compiled-in API credential.");
  }
  if (!IsHttpOrigin(selection.origin_url)) {
    return Invalid("Network Web Speech origin must be an HTTP(S) URL.");
  }
  if (selection.max_submission_frames == 0 ||
      selection.audio_capacity_frames == 0 ||
      selection.max_submission_frames > selection.audio_capacity_frames) {
    return Invalid("Network Web Speech audio capacity bounds are invalid.");
  }
  if (selection.max_encoded_audio_bytes < 64 * 1024 ||
      selection.max_downstream_frame_bytes == 0 ||
      selection.max_downstream_buffer_bytes <
          selection.max_downstream_frame_bytes + 4) {
    return Invalid("Network Web Speech byte bounds are invalid.");
  }
  if (!selection.connect_timeout.is_positive() ||
      selection.connect_timeout > base::Minutes(1)) {
    return Invalid("Network Web Speech connect timeout is invalid.");
  }
  if (!EnsureCurlInitialized()) {
    return Unsupported("The process could not initialize the HTTPS runtime.");
  }
  const curl_version_info_data* version = curl_version_info(CURLVERSION_NOW);
  if (!version || (version->features & CURL_VERSION_SSL) == 0) {
    return Unsupported("The HTTPS runtime has no TLS support.");
  }
  bool supports_https = false;
  if (version->protocols) {
    for (const char* const* protocol = version->protocols; *protocol;
         ++protocol) {
      if (std::string_view(*protocol) == "https") {
        supports_https = true;
        break;
      }
    }
  }
  if (!supports_https) {
    return Unsupported("The HTTPS runtime does not support HTTPS URLs.");
  }
  return Valid();
}

std::unique_ptr<RecognitionBackend>
CreateNetworkWebSpeechRecognitionBackend(
    NetworkWebSpeechBackendSelection selection) {
  return std::make_unique<NetworkWebSpeechRecognitionBackend>(
      std::move(selection));
}

}  // namespace speech_harness
