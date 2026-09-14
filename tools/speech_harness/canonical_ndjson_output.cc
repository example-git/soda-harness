#include "tools/speech_harness/canonical_ndjson_output.h"

#include <algorithm>
#include <atomic>
#include <utility>

#include <fcntl.h>

#include "tools/speech_harness/canonical_event_ndjson_encoder.h"

namespace speech_harness {

CanonicalNdjsonOutput::CanonicalNdjsonOutput(
    int descriptor,
    size_t max_record_bytes,
    size_t max_pending_session_events,
    std::vector<SurfaceId> subscriptions)
    : max_record_bytes_(max_record_bytes),
      max_pending_session_events_(max_pending_session_events),
      writer_(descriptor, max_record_bytes),
      active_subscriptions_(std::move(subscriptions)) {
  std::ranges::sort(active_subscriptions_);
  const auto duplicate =
      std::ranges::adjacent_find(active_subscriptions_);
  const int descriptor_flags = descriptor >= 0 ? fcntl(descriptor, F_GETFL) : -1;
  if (descriptor < 0 || descriptor_flags < 0 ||
      (descriptor_flags & O_NONBLOCK) == 0 || max_record_bytes == 0 ||
      max_pending_session_events_ == 0 || active_subscriptions_.empty() ||
      active_subscriptions_.front() == 0 ||
      duplicate != active_subscriptions_.end()) {
    terminal_status_ = CanonicalNdjsonOutputStatus::kFailed;
    terminal_diagnostic_ = "Canonical NDJSON output configuration is invalid.";
  }
  pending_session_events_.reserve(max_pending_session_events_);
}

CanonicalNdjsonOutput::~CanonicalNdjsonOutput() = default;

CanonicalNdjsonOutputResult CanonicalNdjsonOutput::WriteEvent(
    const CanonicalEvent& event,
    SurfaceId subscription_id,
    base::TimeTicks absolute_deadline) {
  const uint64_t ticket = next_ticket_.fetch_add(1, std::memory_order_relaxed);
  base::AutoLock lock(lock_);
  while (serving_ticket_ != ticket) {
    turn_available_.Wait();
  }
  return FinishTurnLocked(
      WriteEventAtTurnLocked(event, subscription_id, absolute_deadline));
}

void CanonicalNdjsonOutput::RemoveSubscription(SurfaceId subscription_id) {
  base::AutoLock lock(lock_);
  const auto found =
      std::ranges::find(active_subscriptions_, subscription_id);
  if (found == active_subscriptions_.end()) {
    return;
  }
  active_subscriptions_.erase(found);
  RetireAcknowledgedSessionEventsLocked();
}

bool CanonicalNdjsonOutput::closed() const {
  base::AutoLock lock(lock_);
  return terminal_status_.has_value();
}

CanonicalNdjsonOutputResult CanonicalNdjsonOutput::WriteEventAtTurnLocked(
    const CanonicalEvent& event,
    SurfaceId subscription_id,
    base::TimeTicks absolute_deadline) {
  if (terminal_status_.has_value()) {
    return {*terminal_status_, terminal_diagnostic_};
  }
  if (!IsActiveSubscriptionLocked(subscription_id)) {
    return {CanonicalNdjsonOutputStatus::kClosed,
            "Canonical NDJSON subscription is closed."};
  }
  const bool session_scoped = event.envelope.surface_id == 0;
  if (!session_scoped && event.envelope.surface_id != subscription_id) {
    return {CanonicalNdjsonOutputStatus::kFailed,
            "Surface event reached the wrong NDJSON subscription."};
  }

  if (session_scoped) {
    if (event.envelope.session_sequence <=
        retired_session_sequence_watermark_) {
      return {CanonicalNdjsonOutputStatus::kDelivered, {}};
    }
    const auto pending = std::ranges::find(
        pending_session_events_, event.envelope.event_id,
        &PendingSessionEvent::event_id);
    if (pending != pending_session_events_.end()) {
      if (std::ranges::find(pending->acknowledged_subscriptions,
                            subscription_id) ==
          pending->acknowledged_subscriptions.end()) {
        pending->acknowledged_subscriptions.push_back(subscription_id);
      }
      RetireAcknowledgedSessionEventsLocked();
      return {CanonicalNdjsonOutputStatus::kDelivered, {}};
    }
    if (pending_session_events_.size() >= max_pending_session_events_) {
      return {CanonicalNdjsonOutputStatus::kFailed,
              "Canonical NDJSON session-event deduplication reached its "
              "pending bound."};
    }
  }

  const std::optional<size_t> event_bytes = EstimateCanonicalEventBytes(event);
  if (!event_bytes.has_value() || *event_bytes > max_record_bytes_) {
    return {CanonicalNdjsonOutputStatus::kFailed,
            "Canonical event exceeds the bounded encoder input budget."};
  }
  std::string record;
  TypeValidationResult encoded = EncodeCanonicalEventNdjson(event, &record);
  if (!encoded.ok()) {
    return {CanonicalNdjsonOutputStatus::kFailed,
            encoded.diagnostic.empty()
                ? "Canonical event could not be encoded."
                : std::move(encoded.diagnostic)};
  }
  const base::TimeDelta remaining = absolute_deadline - base::TimeTicks::Now();
  if (remaining <= base::TimeDelta()) {
    return {CanonicalNdjsonOutputStatus::kDeadline,
            "Canonical NDJSON output deadline expired before its write turn."};
  }

  FdRecordWriteResult written =
      writer_.WriteRecord(std::move(record), remaining);
  CanonicalNdjsonOutputStatus status = CanonicalNdjsonOutputStatus::kFailed;
  switch (written.status) {
    case FdRecordWriteStatus::kWritten:
      status = CanonicalNdjsonOutputStatus::kDelivered;
      break;
    case FdRecordWriteStatus::kDisconnected:
      status = CanonicalNdjsonOutputStatus::kDisconnected;
      break;
    case FdRecordWriteStatus::kDeadline:
      status = CanonicalNdjsonOutputStatus::kDeadline;
      break;
    case FdRecordWriteStatus::kFailed:
      status = CanonicalNdjsonOutputStatus::kFailed;
      break;
    case FdRecordWriteStatus::kClosed:
      status = CanonicalNdjsonOutputStatus::kClosed;
      break;
  }
  if (status != CanonicalNdjsonOutputStatus::kDelivered) {
    terminal_status_ = status;
    terminal_diagnostic_ = std::move(written.diagnostic);
    return {status, terminal_diagnostic_};
  }

  if (session_scoped && active_subscriptions_.size() > 1) {
    pending_session_events_.push_back(
        {event.envelope.event_id, event.envelope.session_sequence,
         {subscription_id}});
  }
  return {CanonicalNdjsonOutputStatus::kDelivered, {}};
}

CanonicalNdjsonOutputResult CanonicalNdjsonOutput::FinishTurnLocked(
    CanonicalNdjsonOutputResult result) {
  ++serving_ticket_;
  turn_available_.Broadcast();
  return result;
}

void CanonicalNdjsonOutput::RetireAcknowledgedSessionEventsLocked() {
  for (auto event = pending_session_events_.begin();
       event != pending_session_events_.end();) {
    bool fully_acknowledged = true;
    for (size_t index = 0; index < active_subscriptions_.size(); ++index) {
      if (std::ranges::find(event->acknowledged_subscriptions,
                            active_subscriptions_[index]) ==
          event->acknowledged_subscriptions.end()) {
        fully_acknowledged = false;
        break;
      }
    }
    if (fully_acknowledged) {
      retired_session_sequence_watermark_ = std::max(
          retired_session_sequence_watermark_, event->session_sequence);
      event = pending_session_events_.erase(event);
    } else {
      ++event;
    }
  }
}

bool CanonicalNdjsonOutput::IsActiveSubscriptionLocked(
    SurfaceId subscription_id) const {
  return std::ranges::find(active_subscriptions_, subscription_id) !=
         active_subscriptions_.end();
}

}  // namespace speech_harness
