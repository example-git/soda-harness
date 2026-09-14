#ifndef TOOLS_SPEECH_HARNESS_WEB_SPEECH_TEXT_SURFACE_H_
#define TOOLS_SPEECH_HARNESS_WEB_SPEECH_TEXT_SURFACE_H_

#include <memory>

#include "tools/speech_harness/recognition_session_coordinator.h"
#include "tools/speech_harness/web_speech_result_projection.h"

namespace speech_harness {

// Synchronous output endpoint for a Web Speech-style raw text surface. Result
// callbacks contain an immutable accumulated result-list snapshot. All other
// canonical events, including language, no-match, errors, and completion, are
// forwarded unchanged. Implementations that retain snapshots after returning
// are responsible for their own finite storage bound.
class WebSpeechTextSurfaceClient {
 public:
  virtual ~WebSpeechTextSurfaceClient() = default;

  virtual SinkDeliveryResult OnWebSpeechResult(
      std::shared_ptr<const WebSpeechResultListEvent> event) = 0;
  virtual SinkDeliveryResult OnCanonicalControlEvent(
      std::shared_ptr<const CanonicalEvent> event) = 0;
};

// Adapts one coordinator raw surface into Blink-style result-list replacement
// events without buffering or delaying canonical control events. It runs on the
// raw surface's existing sink sequence and introduces no independent queue.
class WebSpeechTextSurface final : public TextSurfaceSink {
 public:
  WebSpeechTextSurface(WebSpeechProjectionLimits limits,
                       std::shared_ptr<WebSpeechTextSurfaceClient> client);
  WebSpeechTextSurface(const WebSpeechTextSurface&) = delete;
  WebSpeechTextSurface& operator=(const WebSpeechTextSurface&) = delete;
  ~WebSpeechTextSurface() override;

  TypeValidationResult configuration_validation() const;

  SinkDeliveryResult OnCanonicalEvent(
      std::shared_ptr<const CanonicalEvent> event) override;

  const WebSpeechResultProjection& projection_for_testing() const {
    return projection_;
  }

 private:
  std::shared_ptr<WebSpeechTextSurfaceClient> client_;
  WebSpeechResultProjection projection_;
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_WEB_SPEECH_TEXT_SURFACE_H_
