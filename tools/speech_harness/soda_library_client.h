#ifndef TOOLS_SPEECH_HARNESS_SODA_LIBRARY_CLIENT_H_
#define TOOLS_SPEECH_HARNESS_SODA_LIBRARY_CLIENT_H_

#include <memory>

#include "base/files/file_path.h"
#include "base/scoped_native_library.h"
#include "tools/speech_harness/soda_library_abi.h"

namespace speech_harness {

enum class SodaLibraryLoadMode {
  kDesktopGlobal,
  kGasrLocal,
};

class SodaNativeClient {
 public:
  virtual ~SodaNativeClient() = default;

  virtual bool is_loaded() const = 0;
  virtual bool is_initialized() const = 0;
  virtual bool supports_context_updates() const = 0;
  virtual bool Initialize(::SerializedSodaConfig config,
                          int sample_rate,
                          int channel_count) = 0;
  // These booleans report only local adapter precondition acceptance. The
  // desktop native ABI operations return void and do not acknowledge model
  // application or internal native success.
  virtual bool Start() = 0;
  virtual bool AddAudio(const char* audio, int size) = 0;
  virtual bool MarkDone() = 0;
  virtual bool UpdateRecognitionContext(::RecognitionContext context) = 0;
  virtual void Shutdown() = 0;
};

class SodaLibraryClient final : public SodaNativeClient {
 public:
  explicit SodaLibraryClient(
      base::FilePath library_path,
      SodaLibraryLoadMode load_mode = SodaLibraryLoadMode::kDesktopGlobal);
  SodaLibraryClient(const SodaLibraryClient&) = delete;
  SodaLibraryClient& operator=(const SodaLibraryClient&) = delete;
  ~SodaLibraryClient() override;

  bool is_loaded() const override;
  bool is_initialized() const override;
  bool supports_context_updates() const override;
  bool DidAudioFormatChange(int sample_rate, int channel_count) const;

  bool Initialize(::SerializedSodaConfig config,
                  int sample_rate,
                  int channel_count) override;
  bool Start() override;
  bool AddAudio(const char* audio, int size) override;
  bool MarkDone() override;
  bool UpdateRecognitionContext(::RecognitionContext context) override;
  void Shutdown() override;

  // Compatibility helper for the older caption-engine reference path.
  bool Reset(::SerializedSodaConfig config,
             int sample_rate,
             int channel_count);

 private:
  class GasrProcessClient;

  using CreateSodaFunction = void* (*)(::SerializedSodaConfig);
  using DeleteSodaFunction = void (*)(void*);
  using AddAudioFunction = void (*)(void*, const char*, int);
  using MarkDoneFunction = void (*)(void*);
  using SodaStartFunction = void (*)(void*);
  using UpdateRecognitionContextFunction =
      void (*)(void*, ::RecognitionContext);

  SodaLibraryLoadMode load_mode_;
  base::ScopedNativeLibrary library_;
  CreateSodaFunction create_soda_ = nullptr;
  DeleteSodaFunction delete_soda_ = nullptr;
  AddAudioFunction add_audio_ = nullptr;
  MarkDoneFunction mark_done_ = nullptr;
  SodaStartFunction start_soda_ = nullptr;
  UpdateRecognitionContextFunction update_recognition_context_ = nullptr;
  void* soda_instance_ = nullptr;
  int sample_rate_ = 0;
  int channel_count_ = 0;
  bool is_loaded_ = false;
  bool started_ = false;
  std::unique_ptr<GasrProcessClient> gasr_process_;
};

}  // namespace speech_harness

#endif  // TOOLS_SPEECH_HARNESS_SODA_LIBRARY_CLIENT_H_
