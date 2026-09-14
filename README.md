<div align="center">

# SODA Harness

**Standalone, local speech recognition and live translation for Linux**

A Linux x86-64 harness that extracts Chromium's SODA loading path into a
standalone command-line runtime and live caption server. It installs the
ChromeOS SODA library and language models, applies a verified compatibility
patch for regular Linux, and exposes live captions and optional translation
without running a browser.

</div>

## What it does

SODA Harness provides two ways to run the speech pipeline:

- **Native harness:** recognize PCM files or a live TCP audio stream and emit
  canonical NDJSON events.
- **Live caption server:** accept a continuous PCM stream, format live captions,
  translate supported languages to English, and publish events over WebSocket.

| Capability | Details |
| --- | --- |
| Local speech recognition | ChromeOS SODA running through a standalone Linux loader |
| Input | Raw signed 16-bit little-endian mono PCM from a file or TCP producer |
| Recognition languages | English, Japanese, Spanish, French, and Korean |
| Translation | Japanese, Spanish, French, and Korean to English with TranslateKit |
| Language routing | Optional AmberNet-based automatic language selection |
| Output | Raw recognition, display-ready captions, translated captions, and lifecycle events |
| Deployment | Native Linux binaries or a Docker Compose service |

## Architecture

```text
PCM file or live TCP audio
        |
        v
soda_speech_harness
        |
        +--> ChromeOS libsoda + language models
        |
        +--> optional AmberNet language routing
        |
        +--> optional TranslateKit process provider
        |
        v
canonical NDJSON events
        |
        v
live-caption-server
        |
        +--> /health HTTP status
        +--> /live WebSocket captions
```

The harness keeps SODA in a helper process loaded by the matching ChromeOS
runtime loader. The live server keeps one PCM listener active, starts a fresh
recognition session for each source connection, and does not retain transcript
history for new WebSocket clients.

## Requirements

### Platform

- Linux x86-64
- Python 3.9 or newer
- Several gigabytes of free space for build outputs and runtime models
- Network access when downloading locked SODA, TranslateKit, and AmberNet
  artifacts

### Native build tools and libraries

The build uses the GN, Clang, LLD, Rust toolchain, and sysroot included in this
repository. The host must provide:

- Ninja (`ninja-build` on Debian and Ubuntu)
- pkg-config
- GLib development metadata (`libglib2.0-dev`)
- GLib 2 runtime (`libglib2.0-0`)
- libcurl with the GnuTLS backend (`libcurl3-gnutls`)
- libffi 8 (`libffi8`)

Installing the ChromeOS SODA runtime also requires `unsquashfs`, provided by
`squashfs-tools` on Debian and Ubuntu.

### Container tools

Building and running the caption server requires:

- Docker Engine with Linux amd64 container support
- Docker Compose v2
- Node.js 24 or newer only when running the caption-server tests or npm scripts
  on the host

## Install the ChromeOS SODA runtime

The repository contains a fail-closed installer and lock file for the tested
ChromeOS `zork` SODA library and these model languages:

| Language | Tag |
| --- | --- |
| English | `en-US` |
| Japanese | `ja-JP` |
| Spanish | `es-ES` |
| French | `fr-FR` |
| Korean | `ko-KR` |

The downloaded SODA image does not contain every loader and C/C++ runtime file
needed by the isolated helper. Prepare a directory containing all files listed
under `runtimeRequirements` in `aux/chromeos-soda.lock.json`. Every file must
match the SHA-256 digest in that lock.

Install SODA and the five language models:

```sh
python3 aux/install_chromeos_soda.py install \
  --runtime-source=/absolute/path/to/chromeos-runtime-libraries
```

The default destination is `aux/runtime/`. Use `--output` to select another
destination or `--cache` to retain verified downloads:

```sh
python3 aux/install_chromeos_soda.py install \
  --runtime-source=/absolute/path/to/chromeos-runtime-libraries \
  --output=/absolute/path/to/soda-runtime \
  --cache=/absolute/path/to/download-cache
```

During installation, the script:

1. Downloads the exact library and model images recorded in the lock.
2. Verifies archive sizes and SHA-256 digests.
3. Extracts and verifies each complete model tree.
4. Applies the lock's single, exact compatibility byte replacement to
   `libsoda.so` so the ChromeOS environment gate can run on regular Linux.
5. Verifies the patched library digest and complete assembled runtime.
6. Publishes the new runtime atomically, leaving an existing destination intact
   if any step fails.

Verify an installed runtime independently:

```sh
python3 aux/install_chromeos_soda.py verify \
  --runtime=/absolute/path/to/soda-runtime
```

There is no unverified or unpatched fallback. A missing file, unexpected size,
hash mismatch, changed patch site, symlinked model tree, or unsupported archive
causes installation to fail visibly.

## Build the native harness

Build the runner and helper with:

```sh
python3 build.py --jobs=2
```

The first build generates `out/standalone` and then runs Ninja. Later builds
reuse the generated files. Force GN regeneration after changing build settings
or moving the checkout:

```sh
python3 build.py --regenerate --jobs=2
```

The primary outputs are:

```text
out/standalone/soda_speech_harness
out/standalone/soda_gasr_helper
```

Keep both executables together. `build.py` checks the required host tools,
bundled toolchains, GLib metadata, and runtime libraries before compilation and
reports missing Debian or Ubuntu packages directly.

## Run native recognition

### Recognize a PCM file

The input must be raw mono S16LE PCM with no WAV header. Its declared sample
rate must match the audio:

```sh
python3 run.py \
  --backend=soda \
  --soda-component-root="$PWD/aux/runtime" \
  --pcm=/absolute/path/to/speech.pcm \
  --sample-rate=48000 \
  --channels=1 \
  --language=en-US \
  --realtime-pacing \
  --surface=raw,caption
```

### Listen for live PCM

```sh
python3 run.py \
  --backend=soda \
  --soda-component-root="$PWD/aux/runtime" \
  --listen-address=127.0.0.1 \
  --listen-port=7000 \
  --stop-on-eof \
  --sample-rate=48000 \
  --channels=1 \
  --language=en-US \
  --surface=raw,caption
```

The TCP listener accepts one producer at a time. With `--stop-on-eof`, it keeps
the listening socket alive and creates a fresh recognition session after each
clean source disconnect.

### Translate captions to English

The native process translator requires a TranslateKit library and the English
language-pair packages. A local Chrome installation can retrieve those
components through its Translator API and create the harness configuration:

```sh
python3 aux/install_translatekit.py --chrome=/path/to/google-chrome
```

The default output is `aux/translatekit/`. Add the translated surface and the
process provider to a recognition command:

```sh
python3 run.py \
  --backend=soda \
  --soda-component-root="$PWD/aux/runtime" \
  --pcm=/absolute/path/to/spanish.pcm \
  --sample-rate=48000 \
  --language=es-ES \
  --surface=raw,caption,translated \
  --target-language=en \
  --translator=process \
  --translator-program="$PWD/aux/translatekit_provider.py" \
  --translator-config="$PWD/aux/translatekit/translatekit.conf"
```

Missing paths, unsupported language pairs, malformed configuration, and failed
translation requests do not silently select another translator.

## Build the live caption container

The container uses the harness binaries and SODA runtime built in this
repository. It does not download or replace SODA during the image build.
Before building, ensure these inputs exist:

```text
out/standalone/soda_speech_harness
out/standalone/soda_gasr_helper
aux/runtime/
aux/translatekit-library.crx3
```

The Docker build verifies the local SODA runtime against
`aux/chromeos-soda.lock.json`. Separate fail-closed build stages install and
verify the locked TranslateKit language packages and AmberNet model.

Build from the repository root:

```sh
docker build \
  -f live-caption-server/Dockerfile \
  -t soda-harness-caption-server:latest \
  .
```

Or use the npm wrapper:

```sh
cd live-caption-server
npm ci
npm run build:captions
```

## Run the live caption server

Start the Compose service from the repository root:

```sh
docker compose \
  -f live-caption-server/docker-compose.yml \
  up -d --build captions
```

Or run it from the service directory:

```sh
cd live-caption-server
docker compose up -d --build captions
```

Default host ports:

| Host port | Container port | Purpose |
| ---: | ---: | --- |
| `7001` | `7000` | Raw 48 kHz mono S16LE PCM ingress |
| `8921` | `8080` | Health endpoint and live WebSocket |

Check service health:

```sh
curl http://127.0.0.1:8921/health
```

Send an audio file with FFmpeg in real time:

```sh
ffmpeg -re -i /absolute/path/to/audio.wav \
  -f s16le -acodec pcm_s16le -ac 1 -ar 48000 \
  tcp://127.0.0.1:7001
```

Connect a WebSocket client to:

```text
ws://127.0.0.1:8921/live
```

The stream emits live-only `status`, `audio`, `language`, and `caption` JSON
events. Caption events include display-ready text, final/interim state,
sequence, timestamp, language, session identity, and audio timing when
available.

A client can change caption layout or translation without restarting the
harness:

```json
{"type":"configure","lineWidth":42,"maxLines":2,"translationEnabled":true}
```

Reset the current display with:

```json
{"type":"reset"}
```

### Caption server configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `LANGUAGE` | `en-US` | Initial recognition language |
| `TRANSLATION_ENABLED` | `1` | Enable translation to English |
| `PCM_SAMPLE_RATE` | `48000` | Incoming PCM sample rate |
| `HARNESS_RESTART_DELAY_MS` | `100` | Restart delay after an actual harness failure |
| `SPEECH_HARNESS_WARM_LANGUAGE_POOL` | `0` | Keep additional language workers warm |
| `SPEECH_HARNESS_AMBERNET_LID_ROUTER` | `1` | Enable AmberNet language routing |
| `SPEECH_HARNESS_AMBERNET_LID_SHADOW` | `0` | Run AmberNet without applying routes |
| `LANGUAGE_LOG_MAX_BYTES` | `1048576` | Maximum active telemetry file size |
| `LANGUAGE_LOG_MAX_FILES` | `14` | Number of telemetry files retained |

Boolean settings accept only `0` or `1`. Invalid explicit values fail instead
of falling back to a different behavior.

Compose stores bounded language-routing telemetry in a named volume mounted at
`/app/telemetry`. It records service and session boundaries plus applied
language routes. It does not record caption text, recognition hypotheses, PCM,
or translated text.

## Tests

Run the Python packaging and launcher tests:

```sh
python3 -m unittest standalone_test -v
```

Build and run the native test targets:

```sh
python3 build.py \
  streaming_pcm_ingress_unittests \
  runner_surface_options_unittests \
  soda_library_client_unittests \
  soda_recognition_backend_unittests \
  external_process_translator_unittests

out/standalone/streaming_pcm_ingress_unittests
out/standalone/runner_surface_options_unittests
out/standalone/soda_library_client_unittests
out/standalone/soda_recognition_backend_unittests
out/standalone/external_process_translator_unittests
```

Run the live caption server tests:

```sh
cd live-caption-server
npm ci
npm test
```

Unit tests validate build configuration, launcher behavior, PCM ingress,
caption surfaces, SODA helper behavior, process translation, caption relay
state, and bounded telemetry. Real model inference should still be validated
with representative audio on the target host or container.

## Repository layout

| Path | Purpose |
| --- | --- |
| `build.py` | Generates and builds the Linux x86-64 harness |
| `run.py` | Launches the locally built harness with preserved arguments and environment |
| `aux/` | Locked installers, runtime verification, and translation provider |
| `tools/speech_harness/` | Native harness, SODA helper, translation, and PCM ingress sources |
| `live-caption-server/` | Node relay, Dockerfile, Compose service, and server tests |
| `out/standalone/` | Generated native binaries and tests |

## Security and exposure

The caption server does not provide built-in authentication or TLS. The default
Compose port mappings may listen on every host interface. Keep the service on a
trusted network, bind ports to loopback when remote access is unnecessary, or
place it behind an authenticated TLS reverse proxy.

Do not embed private network speech credentials in public binaries or images.
The default build contains no network Web Speech credential and selecting that
backend without an explicitly embedded credential fails.

## Third-party assets and redistribution

SODA, ChromeOS runtime libraries, language models, TranslateKit, ONNX Runtime,
and AmberNet are third-party components. The lock files and installers verify
specific artifacts; they do not grant redistribution rights. Review the
license and distribution terms for every runtime asset before sharing an
assembled runtime or container image.

This repository does not currently include a repository-wide license file.
Source files and bundled dependencies may carry their own notices and licenses;
those terms remain applicable.
