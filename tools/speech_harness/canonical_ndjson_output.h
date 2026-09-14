#ifndef TOOLS_SPEECH_HARNESS_CANONICAL_NDJSON_OUTPUT_H_
#define TOOLS_SPEECH_HARNESS_CANONICAL_NDJSON_OUTPUT_H_

#include <atomic>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "base/synchronization/condition_variable.h"
#include "base/synchronization/lock.h"
#include "base/time/time.h"
#include "tools/speech_harness/resumable_fd_record_writer.h"
#include "tools/speech_harness/streaming_event.h"

namespace speech_harness {

enum class CanonicalNdjsonOutputStatus {
  kDelivered,
  kDisconnected,
  kDeadline,
  kFailed,
  kClosed,
};

struct CanonicalNdjsonOutputResult {
  CanonicalNdjsonOutputStatus status = CanonicalNdjsonOutputStatus::kFailed;
  std::string diagnostic;

  bool ok() const { return status == CanonicalNdjsonOutputStatus::kDelivered; }
};

// One bounded physical NDJSON adapter shared by independently dispatched text
// surfaces. Session-scoped canonical events are fanned to each active surface;
// the adapter emits them once and retires their deduplication state after every
// active subscription has acknowledged them. Surface-scoped events are never
// deduplicated. A ticketed turn makes competing surface callbacks fair, while
// an absolute deadline includes time waiting behind another physical write.
class CanonicalNdjsonOutput {
 public:
  CanonicalNdjsonOutput(int descriptor,
                        size_t max_record_bytes,
                        size_t max_pending_session_events,
                        std::vector<SurfaceId> subscriptions);
  CanonicalNdjsonOutput(const CanonicalNdjsonOutput&) = delete;
  CanonicalNdjsonOutput& operator=(const CanonicalNdjsonOutput&) = delete;
  ~CanonicalNdjsonOutput();

  CanonicalNdjsonOutputResult WriteEvent(const CanonicalEvent& event,
                                         SurfaceId subscription_id,
                                         base::TimeTicks absolute_deadline);
  void RemoveSubscription(SurfaceId subscription_id);
  bool closed() const;

 private:
  struct PendingSessionEvent {
    EventId event_id = 0;
    uint64_t session_sequence = 0;
    std::vector<SurfaceId> acknowledged_subscriptions;
  };

  CanonicalNdjsonOutputResult WriteEventAtTurnLocked(
      const CanonicalEvent& event,
      SurfaceId subscription_id,
      base::TimeTicks absolute_deadline) EXCLUSIVE_LOCKS_REQUIRED(lock_);
  CanonicalNdjsonOutputResult FinishTurnLocked(
      CanonicalNdjsonOutputResult result) EXCLUSIVE_LOCKS_REQUIRED(lock_);
  void RetireAcknowledgedSessionEventsLocked()
      EXCLUSIVE_LOCKS_REQUIRED(lock_);
  bool IsActiveSubscriptionLocked(SurfaceId subscription_id) const
      EXCLUSIVE_LOCKS_REQUIRED(lock_);

  const size_t max_record_bytes_;
  const size_t max_pending_session_events_;
  std::atomic<uint64_t> next_ticket_{0};
  mutable base::Lock lock_;
  base::ConditionVariable turn_available_{&lock_};
  ResumableFdRecordWriter writer_;
  uint64_t serving_ticket_ GUARDED_BY(lock_) = 0;
  std::vector<SurfaceId> active_subscriptions_ GUARDED_BY(lock_);
  std::vector<PendingSessionEvent> pending_session_events_ GUARDED_BY(lock_);
  uint64_t retired_session_sequence_watermark_ GUARDED_BY(lock_) = 0;
  std::optional<CanonicalNdjsonOutputStatus> terminal_status_
      GUARDED_BY(lock_);
  std::string terminal_diagnostic_ GUARDED_BY(lock_);
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_CANONICAL_NDJSON_OUTPUT_H_
