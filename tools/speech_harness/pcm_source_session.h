#ifndef TOOLS_SPEECH_HARNESS_PCM_SOURCE_SESSION_H_
#define TOOLS_SPEECH_HARNESS_PCM_SOURCE_SESSION_H_

#include <cstdint>
#include <string>

#include "base/functional/callback.h"
#include "base/memory/weak_ptr.h"
#include "tools/speech_harness/pcm_ingress.h"
#include "tools/speech_harness/streaming_event.h"

namespace speech_harness {

using PcmSourceReadyCallback =
    base::OnceCallback<BackendCommandResult()>;
using PcmSourceEpochReadyCallback =
    base::RepeatingCallback<void(SourceEpochId ending_epoch)>;

// Source-facing session boundary. Sources never own backend lifecycle and
// cannot bypass the coordinator's fixed malformed-input, EOF, reconnect, or
// abort policies by invoking PcmIngress directly.
class PcmSourceSession {
 public:
  virtual ~PcmSourceSession() = default;

  // Sources retain only this invalidatable endpoint. The endpoint expires
  // before session-owned state is destroyed, so posted source work cannot
  // dereference a dead coordinator.
  virtual base::WeakPtr<PcmSourceSession> GetWeakPtr() = 0;
  virtual const PcmStreamDescriptor& pcm_descriptor() const = 0;
  virtual uint64_t max_queued_audio_frames() const = 0;
  virtual bool ready_for_source() const = 0;
  virtual SourceEofPolicy source_eof_policy() const = 0;
  virtual SourceErrorPolicy source_error_policy() const = 0;
  virtual BackendCommandResult SetSourceReadyCallback(
      PcmSourceReadyCallback callback) = 0;
  // Reports preparation/open failure before backend startup. No started event
  // may be emitted and the backend must remain unstarted.
  virtual SessionCommandResult FailSourceAdapterStartup(
      std::string diagnostic) = 0;
  // Terminates an already-started session when the adapter itself can no
  // longer accept a source (for example, after a listener failure between
  // source epochs). This is distinct from an error in one active epoch.
  virtual SessionCommandResult FailSourceAdapterRuntime(
      ErrorCode code,
      std::string diagnostic) = 0;
  virtual BackendCommandResult OpenSourceEpoch(SourceEpochId source_epoch,
                                               SourceEpochTiming timing) = 0;
  virtual IngressAcceptResult SubmitAudio(PcmAudioFrame* frame) = 0;
  virtual uint64_t writable_audio_frames() const = 0;
  virtual BackendCommandResult RequestAudioWritableNotification(
      uint64_t required_frames) = 0;
  virtual void SetIngressWritableCallback(
      base::RepeatingCallback<void(uint64_t)> callback) = 0;
  // A reconnect-capable source may wait until the prior source boundary has
  // reached the backend before accepting its next producer. File and other
  // single-epoch sources do not need to override this optional callback.
  virtual void SetSourceEpochReadyCallback(PcmSourceEpochReadyCallback) {}
  virtual SessionCommandResult HandleSourceEnd(SourceEpochId ending_epoch,
                                               bool clean,
                                               std::string reason) = 0;
  virtual SessionCommandResult HandleSourceError(SourceEpochId source_epoch,
                                                 ErrorCode code,
                                                 std::string diagnostic) = 0;
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_PCM_SOURCE_SESSION_H_
