#include "tools/speech_harness/resumable_fd_record_writer.h"

#include <algorithm>
#include <cerrno>
#include <limits>
#include <string_view>

#include <poll.h>
#include <unistd.h>

namespace speech_harness {
namespace {

bool IsDisconnectedError(int error) {
  return error == EPIPE || error == ECONNRESET || error == ENXIO;
}

}  // namespace

ResumableFdRecordWriter::ResumableFdRecordWriter(int descriptor,
                                                 size_t max_record_bytes)
    : descriptor_(descriptor), max_record_bytes_(max_record_bytes) {}

ResumableFdRecordWriter::~ResumableFdRecordWriter() = default;

FdRecordWriteResult ResumableFdRecordWriter::WriteRecord(
    std::string record,
    base::TimeDelta deadline) {
  base::AutoLock lock(lock_);
  if (closed_) {
    return {FdRecordWriteStatus::kClosed,
            "Output record writer is already closed."};
  }
  if (deadline <= base::TimeDelta()) {
    return CloseLocked(FdRecordWriteStatus::kDeadline,
                       "Output record deadline is not positive.");
  }
  if (record.empty() || record.back() != '\n' ||
      record.find('\n') != record.size() - 1) {
    return CloseLocked(FdRecordWriteStatus::kFailed,
                       "Output record must contain exactly one trailing LF.");
  }
  if (record.size() > max_record_bytes_) {
    return CloseLocked(FdRecordWriteStatus::kFailed,
                       "Output record exceeds its configured byte bound.");
  }

  const base::TimeTicks absolute_deadline = base::TimeTicks::Now() + deadline;
  size_t offset = 0;
  while (offset < record.size()) {
    if (base::TimeTicks::Now() >= absolute_deadline) {
      return CloseLocked(FdRecordWriteStatus::kDeadline,
                         "Output record write deadline expired.");
    }
    const ssize_t written =
        write(descriptor_, record.data() + offset, record.size() - offset);
    if (written > 0) {
      offset += static_cast<size_t>(written);
      continue;
    }
    if (written < 0 && errno == EINTR) {
      continue;
    }
    if (written < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
      const int error = errno;
      return CloseLocked(IsDisconnectedError(error)
                             ? FdRecordWriteStatus::kDisconnected
                             : FdRecordWriteStatus::kFailed,
                         "Output record write failed.");
    }

    const base::TimeDelta remaining = absolute_deadline - base::TimeTicks::Now();
    if (remaining <= base::TimeDelta()) {
      return CloseLocked(FdRecordWriteStatus::kDeadline,
                         "Output record write deadline expired.");
    }
    pollfd descriptor = {descriptor_, POLLOUT, 0};
    const int timeout_ms = static_cast<int>(std::min<int64_t>(
        remaining.InMillisecondsRoundedUp(), std::numeric_limits<int>::max()));
    const int polled = poll(&descriptor, 1, timeout_ms);
    if (polled < 0 && errno == EINTR) {
      continue;
    }
    if (polled == 0) {
      return CloseLocked(FdRecordWriteStatus::kDeadline,
                         "Output record write deadline expired.");
    }
    if (polled < 0) {
      return CloseLocked(FdRecordWriteStatus::kFailed,
                         "Output record readiness wait failed.");
    }
    if (descriptor.revents & (POLLHUP | POLLNVAL)) {
      return CloseLocked(FdRecordWriteStatus::kDisconnected,
                         "Output record destination disconnected.");
    }
    if (descriptor.revents & POLLERR) {
      return CloseLocked(FdRecordWriteStatus::kFailed,
                         "Output record destination reported an error.");
    }
  }
  return {FdRecordWriteStatus::kWritten, {}};
}

bool ResumableFdRecordWriter::closed() const {
  base::AutoLock lock(lock_);
  return closed_;
}

FdRecordWriteResult ResumableFdRecordWriter::CloseLocked(
    FdRecordWriteStatus status,
    std::string diagnostic) {
  closed_ = true;
  return {status, std::move(diagnostic)};
}

}  // namespace speech_harness
