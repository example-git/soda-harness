#ifndef TOOLS_SPEECH_HARNESS_RESUMABLE_FD_RECORD_WRITER_H_
#define TOOLS_SPEECH_HARNESS_RESUMABLE_FD_RECORD_WRITER_H_

#include <cstddef>
#include <string>

#include "base/synchronization/lock.h"
#include "base/time/time.h"

namespace speech_harness {

enum class FdRecordWriteStatus {
  kWritten,
  kDisconnected,
  kDeadline,
  kFailed,
  kClosed,
};

struct FdRecordWriteResult {
  FdRecordWriteStatus status = FdRecordWriteStatus::kFailed;
  std::string diagnostic;

  bool ok() const { return status == FdRecordWriteStatus::kWritten; }
};

// Serializes complete LF-framed records onto one nonblocking descriptor. A
// short write remains owned until it resumes or fails, so records from
// concurrent surface runners cannot interleave. Any failure after bytes were
// written closes this writer rather than permitting a later torn record.
class ResumableFdRecordWriter {
 public:
  ResumableFdRecordWriter(int descriptor, size_t max_record_bytes);
  ResumableFdRecordWriter(const ResumableFdRecordWriter&) = delete;
  ResumableFdRecordWriter& operator=(const ResumableFdRecordWriter&) = delete;
  ~ResumableFdRecordWriter();

  FdRecordWriteResult WriteRecord(std::string record,
                                  base::TimeDelta deadline);
  bool closed() const;

 private:
  FdRecordWriteResult CloseLocked(FdRecordWriteStatus status,
                                  std::string diagnostic)
      EXCLUSIVE_LOCKS_REQUIRED(lock_);

  const int descriptor_;
  const size_t max_record_bytes_;
  mutable base::Lock lock_;
  bool closed_ GUARDED_BY(lock_) = false;
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_RESUMABLE_FD_RECORD_WRITER_H_
