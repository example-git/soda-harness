#include <array>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "base/posix/eintr_wrapper.h"
#include "tools/speech_harness/external_process_translator_protocol.h"

namespace speech_harness {
namespace {

constexpr size_t kMaxWireBytes = 2 * 1024 * 1024;

bool WriteAll(std::span<const uint8_t> bytes) {
  size_t offset = 0;
  while (offset < bytes.size()) {
    const ssize_t written = HANDLE_EINTR(
        write(STDOUT_FILENO, bytes.data() + offset, bytes.size() - offset));
    if (written <= 0) {
      return false;
    }
    offset += static_cast<size_t>(written);
  }
  return true;
}

bool Send(const ExternalTranslatorWireMessage& message, size_t max_wire_bytes) {
  const std::optional<std::vector<uint8_t>> frame =
      EncodeExternalTranslatorMessage(message, max_wire_bytes);
  return frame.has_value() && WriteAll(*frame);
}

bool SendTogether(const ExternalTranslatorWireMessage& first,
                  const ExternalTranslatorWireMessage& second,
                  size_t max_wire_bytes) {
  std::optional<std::vector<uint8_t>> first_frame =
      EncodeExternalTranslatorMessage(first, max_wire_bytes);
  const std::optional<std::vector<uint8_t>> second_frame =
      EncodeExternalTranslatorMessage(second, max_wire_bytes);
  if (!first_frame.has_value() || !second_frame.has_value()) {
    return false;
  }
  first_frame->insert(first_frame->end(), second_frame->begin(),
                      second_frame->end());
  return WriteAll(*first_frame);
}

bool WriteChildPid(std::string_view config_path, pid_t child_pid) {
  const std::string pid_path = std::string(config_path) + ".child-pid";
  const int descriptor = HANDLE_EINTR(
      open(pid_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600));
  if (descriptor < 0) {
    return false;
  }
  const std::string pid = std::to_string(child_pid);
  const bool written = HANDLE_EINTR(write(descriptor, pid.data(), pid.size())) ==
                       static_cast<ssize_t>(pid.size());
  HANDLE_EINTR(close(descriptor));
  return written;
}

std::string ReadMode(const std::string& config_path) {
  if (config_path.empty()) {
    return "success";
  }
  const int descriptor =
      HANDLE_EINTR(open(config_path.c_str(), O_RDONLY | O_CLOEXEC));
  if (descriptor < 0) {
    return "config_error";
  }
  std::array<char, 128> bytes{};
  const ssize_t count = HANDLE_EINTR(read(descriptor, bytes.data(), bytes.size()));
  HANDLE_EINTR(close(descriptor));
  if (count <= 0) {
    return "config_error";
  }
  std::string mode(bytes.data(), static_cast<size_t>(count));
  while (!mode.empty() &&
         (mode.back() == '\n' || mode.back() == '\r' || mode.back() == ' ')) {
    mode.pop_back();
  }
  return mode;
}

int Run(std::string mode, std::string config_path) {
  std::vector<uint8_t> input;
  size_t negotiated_wire_bytes = kMaxWireBytes;
  bool ready = false;
  std::optional<ExternalTranslatorTranslate> held_request;
  std::array<uint8_t, 16 * 1024> bytes{};

  for (;;) {
    ExternalTranslatorDecodeResult decoded =
        DecodeExternalTranslatorMessage(&input, negotiated_wire_bytes);
    if (decoded.status == ExternalTranslatorDecodeStatus::kMalformed) {
      std::cerr << decoded.diagnostic << std::endl;
      return 3;
    }
    if (decoded.status == ExternalTranslatorDecodeStatus::kIncomplete) {
      const ssize_t count =
          HANDLE_EINTR(read(STDIN_FILENO, bytes.data(), bytes.size()));
      if (count <= 0) {
        return ready ? 0 : 4;
      }
      input.insert(input.end(), bytes.begin(), bytes.begin() + count);
      if (input.size() > negotiated_wire_bytes + bytes.size()) {
        return 5;
      }
      continue;
    }

    ExternalTranslatorWireMessage message = std::move(*decoded.message);
    if (!ready) {
      const auto* hello = std::get_if<ExternalTranslatorHello>(&message);
      if (!hello) {
        return 6;
      }
      negotiated_wire_bytes =
          std::min<size_t>(hello->max_message_bytes, kMaxWireBytes);
      if (mode == "no_handshake") {
        for (;;) {
          pause();
        }
      }
      if (mode == "bad_handshake") {
        Send(ExternalTranslatorSuccess{1, {1, 0}, "not-ready"},
             negotiated_wire_bytes);
        return 0;
      }
      if (mode == "tiny_handshake") {
        Send(ExternalTranslatorReady{16}, negotiated_wire_bytes);
        return 0;
      }
      if (mode == "unsolicited_handshake") {
        SendTogether(
            ExternalTranslatorReady{
                static_cast<uint32_t>(negotiated_wire_bytes)},
            ExternalTranslatorSuccess{1, {1, 0}, "unsolicited"},
            negotiated_wire_bytes);
        return 0;
      }
      if (mode == "stderr_flood") {
        const std::array<char, 4096> diagnostic_bytes = {'x'};
        for (;;) {
          HANDLE_EINTR(write(STDERR_FILENO, diagnostic_bytes.data(),
                             diagnostic_bytes.size()));
        }
      }
      if (!Send(ExternalTranslatorReady{
                    static_cast<uint32_t>(negotiated_wire_bytes)},
                negotiated_wire_bytes)) {
        return 7;
      }
      ready = true;
      if (mode == "no_runtime_read") {
        for (;;) {
          pause();
        }
      }
      if (mode == "close_input_keep_output") {
        HANDLE_EINTR(close(STDIN_FILENO));
        for (;;) {
          pause();
        }
      }
      if (mode == "fork_descendant") {
        const pid_t child_pid = fork();
        if (child_pid < 0) {
          return 16;
        }
        if (child_pid == 0) {
          std::signal(SIGTERM, SIG_IGN);
          for (;;) {
            pause();
          }
        }
        if (!WriteChildPid(config_path, child_pid)) {
          return 17;
        }
      }
      continue;
    }

    if (std::holds_alternative<ExternalTranslatorShutdown>(message)) {
      return 0;
    }
    if (const auto* cancel =
            std::get_if<ExternalTranslatorCancel>(&message)) {
      if ((mode == "late_after_cancel" ||
           mode == "delayed_after_cancel") &&
          held_request.has_value() &&
          held_request->wire_request_id == cancel->wire_request_id) {
        if (mode == "delayed_after_cancel") {
          usleep(60 * 1000);
        }
        if (!Send(ExternalTranslatorSuccess{
                      held_request->wire_request_id, held_request->token,
                      "late:" + held_request->source_text},
                  negotiated_wire_bytes)) {
          return 8;
        }
        held_request.reset();
        if (mode == "delayed_after_cancel") {
          mode = "success";
        }
      }
      continue;
    }
    const auto* request =
        std::get_if<ExternalTranslatorTranslate>(&message);
    if (!request) {
      return 9;
    }

    if (mode == "crash") {
      return 10;
    }
    if (mode == "malformed") {
      const std::array<uint8_t, 6> malformed = {0, 0, 0, 2, 99, 99};
      WriteAll(malformed);
      continue;
    }
    if (mode == "hold" || mode == "late_after_cancel" ||
        mode == "delayed_after_cancel" || mode == "fork_descendant") {
      held_request = *request;
      continue;
    }
    if (mode == "late_success") {
      const uint64_t delay_microseconds = std::min<uint64_t>(
          request->deadline_budget_ns / 1000 + 20 * 1000,
          std::numeric_limits<useconds_t>::max());
      usleep(static_cast<useconds_t>(delay_microseconds));
    }
    if (mode == "failure") {
      if (!Send(ExternalTranslatorFailure{
                    request->wire_request_id, request->token,
                    TranslatorFailureCode::kNetwork, true,
                    "fake provider network failure"},
                negotiated_wire_bytes)) {
        return 11;
      }
      continue;
    }
    if (mode == "oversize") {
      if (!Send(ExternalTranslatorSuccess{
                    request->wire_request_id, request->token,
                    std::string(request->max_output_utf8_bytes + 1, 'x')},
                negotiated_wire_bytes)) {
        return 12;
      }
      continue;
    }
    if (mode == "out_of_order") {
      if (!held_request.has_value()) {
        held_request = *request;
        continue;
      }
      if (!Send(ExternalTranslatorSuccess{
                    request->wire_request_id, request->token,
                    request->target_language + ":" + request->source_text},
                negotiated_wire_bytes) ||
          !Send(ExternalTranslatorSuccess{
                    held_request->wire_request_id, held_request->token,
                    held_request->target_language + ":" +
                        held_request->source_text},
                negotiated_wire_bytes)) {
        return 13;
      }
      held_request.reset();
      continue;
    }

    if (!Send(ExternalTranslatorSuccess{
                  request->wire_request_id, request->token,
                  request->target_language + ":" + request->source_text},
              negotiated_wire_bytes)) {
      return 14;
    }
    if (mode == "duplicate") {
      if (!Send(ExternalTranslatorSuccess{
                    request->wire_request_id, request->token,
                    request->target_language + ":duplicate"},
                negotiated_wire_bytes)) {
        return 15;
      }
    }
    if (mode == "retired_flood") {
      const ExternalTranslatorSuccess duplicate{
          request->wire_request_id, request->token,
          request->target_language + ":duplicate"};
      while (Send(duplicate, negotiated_wire_bytes)) {
      }
      return 0;
    }
  }
}

}  // namespace
}  // namespace speech_harness

int main(int argc, char** argv) {
  std::string config_path;
  for (int index = 1; index < argc; ++index) {
    constexpr std::string_view kPrefix = "--config=";
    std::string_view argument(argv[index]);
    if (argument.starts_with(kPrefix)) {
      config_path = std::string(argument.substr(kPrefix.size()));
    }
  }
  return speech_harness::Run(speech_harness::ReadMode(config_path),
                             std::move(config_path));
}
