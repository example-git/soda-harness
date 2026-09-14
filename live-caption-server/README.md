# Live caption server

This container runs this repository's standalone C++ speech harness directly. It does not launch Chrome, Xvfb, PulseAudio, D-Bus, or a browser recognition page.

```text
raw 48 kHz mono S16LE TCP on port 7000
  -> standalone speech harness
  -> AmberNet language routing
  -> safer-patched SODA runtime from ../aux/runtime
  -> optional TranslateKit translation to English
  -> Node caption formatting
  -> /live WebSocket listeners
```

## Build inputs

The Docker build context is the parent `soda-harness` repository. Before building, produce:

- `../out/standalone/soda_speech_harness`
- `../out/standalone/soda_gasr_helper`
- `../aux/runtime`, installed and patched by `../aux/install_chromeos_soda.py`

The image copies those exact local SODA artifacts and verifies the runtime against `../aux/chromeos-soda.lock.json`. It does not download or replace SODA. The build uses the locked TranslateKit and AmberNet installers to download their model packages and rejects size, hash, archive, or extracted-tree mismatches.

Install dependencies and run the server tests from this directory with:

```sh
npm ci
npm test
```

Build the image from this directory with:

```sh
npm run build:captions
```

Or build and run through Compose:

```sh
docker compose up -d --build captions
```

The equivalent commands from the repository root are:

```sh
docker build -f live-caption-server/Dockerfile -t soda-harness-caption-server:latest .
docker compose -f live-caption-server/docker-compose.yml up -d --build captions
```

Compose maps the caption API to `8921` and raw PCM ingress to `7001` on the host.

## Interfaces

- `7000/tcp` accepts one continuous raw PCM producer at a time. Input defaults to 48 kHz mono signed 16-bit little-endian PCM.
- `8080/live` is a WebSocket that emits live-only `status`, `audio`, `language`, and display-ready `caption` JSON events.
- `8080/health` returns the current engine, audio, translation, and formatting state.

A WebSocket listener can change display formatting or translation without restarting the harness:

```json
{"type":"configure","lineWidth":42,"maxLines":2,"translationEnabled":true}
```

It can clear the current display with:

```json
{"type":"reset"}
```

Translation to English is enabled by default for Japanese, Spanish, French, and Korean recognition. Set `TRANSLATION_ENABLED=0` to start in raw mode. Invalid boolean configuration fails at startup, and invalid WebSocket configuration closes the requester with policy status 1008.

## Telemetry and shutdown

Compose persists bounded language-routing telemetry under `/app/telemetry`. It records service/session boundaries and applied language routes, but not caption text, hypotheses, PCM, or translation text. `LANGUAGE_LOG_MAX_BYTES` and `LANGUAGE_LOG_MAX_FILES` control retention.

SIGINT or SIGTERM stops the harness, closes listeners, and flushes telemetry. The harness restarts only after an actual process failure.
