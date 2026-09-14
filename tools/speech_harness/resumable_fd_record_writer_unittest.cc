#include "tools/speech_harness/resumable_fd_record_writer.h"

#include <array>
#include <cerrno>
#include <csignal>
#include <iostream>
#include <string>
#include <thread>

#include <fcntl.h>
#include <unistd.h>

#include "base/posix/eintr_wrapper.h"

namespace speech_harness {
namespace {

#define TEST_CHECK(condition)                                                \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::cerr << __func__ << ":" << __LINE__ << ": check failed: "       \
                << #condition << std::endl;                                  \
      return false;                                                          \
    }                                                                        \
  } while (false)

struct Pipe {
  int read_descriptor = -1;
  int write_descriptor = -1;

  ~Pipe() {
    if (read_descriptor >= 0) {
      HANDLE_EINTR(close(read_descriptor));
    }
    if (write_descriptor >= 0) {
      HANDLE_EINTR(close(write_descriptor));
    }
  }
};

bool CreateNonBlockingPipe(Pipe* pipe) {
  int descriptors[2] = {-1, -1};
  if (pipe2(descriptors, O_CLOEXEC | O_NONBLOCK) != 0) {
    return false;
  }
  pipe->read_descriptor = descriptors[0];
  pipe->write_descriptor = descriptors[1];
  return true;
}

bool CompleteRecordIsWrittenExactly() {
  Pipe pipe;
  TEST_CHECK(CreateNonBlockingPipe(&pipe));
  ResumableFdRecordWriter writer(pipe.write_descriptor, 1024);
  TEST_CHECK(writer.WriteRecord("{\"text\":\"a\\nb\"}\n", base::Seconds(1))
                 .ok());
  std::array<char, 128> bytes{};
  const ssize_t count = HANDLE_EINTR(read(pipe.read_descriptor, bytes.data(),
                                          bytes.size()));
  TEST_CHECK(count == 16);
  TEST_CHECK(std::string(bytes.data(), static_cast<size_t>(count)) ==
             "{\"text\":\"a\\nb\"}\n");
  return true;
}

bool InvalidOrOversizedRecordsCloseWriter() {
  Pipe pipe;
  TEST_CHECK(CreateNonBlockingPipe(&pipe));
  ResumableFdRecordWriter writer(pipe.write_descriptor, 8);
  TEST_CHECK(writer.WriteRecord("bad\nline\n", base::Seconds(1)).status ==
             FdRecordWriteStatus::kFailed);
  TEST_CHECK(writer.closed());
  TEST_CHECK(writer.WriteRecord("ok\n", base::Seconds(1)).status ==
             FdRecordWriteStatus::kClosed);
  return true;
}

bool BackpressureExpiresWithoutAcceptingAnotherRecord() {
  Pipe pipe;
  TEST_CHECK(CreateNonBlockingPipe(&pipe));
  std::array<char, 4096> fill{};
  while (HANDLE_EINTR(write(pipe.write_descriptor, fill.data(), fill.size())) >
         0) {
  }
  TEST_CHECK(errno == EAGAIN || errno == EWOULDBLOCK);

  ResumableFdRecordWriter writer(pipe.write_descriptor, 1024);
  TEST_CHECK(writer.WriteRecord("blocked\n", base::Milliseconds(10)).status ==
             FdRecordWriteStatus::kDeadline);
  TEST_CHECK(writer.WriteRecord("later\n", base::Seconds(1)).status ==
             FdRecordWriteStatus::kClosed);
  return true;
}

bool DisconnectionIsTyped() {
  Pipe pipe;
  TEST_CHECK(CreateNonBlockingPipe(&pipe));
  HANDLE_EINTR(close(pipe.read_descriptor));
  pipe.read_descriptor = -1;
  ResumableFdRecordWriter writer(pipe.write_descriptor, 1024);
  TEST_CHECK(writer.WriteRecord("record\n", base::Seconds(1)).status ==
             FdRecordWriteStatus::kDisconnected);
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  const char* name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"CompleteRecordIsWrittenExactly", &CompleteRecordIsWrittenExactly},
      {"InvalidOrOversizedRecordsCloseWriter",
       &InvalidOrOversizedRecordsCloseWriter},
      {"BackpressureExpiresWithoutAcceptingAnotherRecord",
       &BackpressureExpiresWithoutAcceptingAnotherRecord},
      {"DisconnectionIsTyped", &DisconnectionIsTyped},
  };
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      return 1;
    }
  }
  std::cout << "Passed " << std::size(tests)
            << " resumable FD record writer tests." << std::endl;
  return 0;
}

}  // namespace
}  // namespace speech_harness

int main() {
  std::signal(SIGPIPE, SIG_IGN);
  return speech_harness::RunTests();
}
