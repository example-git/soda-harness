#include "tools/speech_harness/web_speech_text_surface.h"

#include <utility>

namespace speech_harness {

WebSpeechTextSurface::WebSpeechTextSurface(
    WebSpeechProjectionLimits limits,
    std::shared_ptr<WebSpeechTextSurfaceClient> client)
    : client_(std::move(client)), projection_(limits) {}

WebSpeechTextSurface::~WebSpeechTextSurface() = default;

TypeValidationResult WebSpeechTextSurface::configuration_validation() const {
  if (!client_) {
    return {TypeValidationStatus::kInvalidArgument,
            "Web Speech text surface requires an output client."};
  }
  return projection_.configuration_validation();
}

SinkDeliveryResult WebSpeechTextSurface::OnCanonicalEvent(
    std::shared_ptr<const CanonicalEvent> event) {
  if (!client_ || !event) {
    return SinkDeliveryResult::kFailed;
  }

  const bool is_recognition =
      std::holds_alternative<RecognitionUpdate>(event->payload);
  const bool is_boundary =
      std::holds_alternative<SegmentBoundary>(event->payload);
  if (!is_recognition && !is_boundary) {
    return client_->OnCanonicalControlEvent(std::move(event));
  }

  WebSpeechProjectionUpdate update = projection_.Apply(*event);
  switch (update.status) {
    case WebSpeechProjectionStatus::kUpdated:
      if (!update.result_event) {
        return SinkDeliveryResult::kFailed;
      }
      return client_->OnWebSpeechResult(std::move(update.result_event));
    case WebSpeechProjectionStatus::kBoundaryApplied:
      return client_->OnCanonicalControlEvent(std::move(event));
    case WebSpeechProjectionStatus::kIgnored:
    case WebSpeechProjectionStatus::kInvalid:
    case WebSpeechProjectionStatus::kOverflow:
      return SinkDeliveryResult::kFailed;
  }
}

}  // namespace speech_harness
