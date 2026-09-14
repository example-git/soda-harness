FROM node:24-bullseye AS translatekit-artifacts

RUN apt-get update \
  && apt-get install -y --no-install-recommends ca-certificates unzip \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY live-caption-server/scripts/install-translatekit.mjs ./install-translatekit.mjs
COPY aux/translatekit.lock.json ./translatekit.lock.json
COPY aux/translatekit-library.crx3 ./translatekit-library.crx3
RUN node install-translatekit.mjs install \
  --lock=/build/translatekit.lock.json \
  --library-archive=/build/translatekit-library.crx3 \
  --output=/opt/speech-harness/translatekit \
  --runtime-root=/opt/speech-harness/translatekit \
  --cache=/build/cache

FROM node:24-bullseye AS ambernet-lid-artifacts

RUN apt-get update \
  && apt-get install -y --no-install-recommends ca-certificates \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY live-caption-server/scripts/install-ambernet-lid.mjs ./install-ambernet-lid.mjs
COPY aux/ambernet-lid.lock.json ./ambernet-lid.lock.json
RUN node install-ambernet-lid.mjs install \
  --lock=/build/ambernet-lid.lock.json \
  --output=/opt/speech-harness/lid \
  --cache=/build/cache

FROM node:24-bullseye

RUN apt-get update \
  && apt-get install -y --no-install-recommends ca-certificates libglib2.0-0 libcurl3-gnutls python3 \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN mkdir -p /app/telemetry \
  && chown -R node:node /app
COPY --chown=node:node live-caption-server/package.json live-caption-server/package-lock.json ./
USER node
RUN npm ci --omit=dev
USER root
RUN install -d -o root -g root -m 0755 /opt/speech-harness
COPY --chown=root:root \
  aux/chromeos-soda.lock.json \
  aux/translatekit.lock.json \
  aux/ambernet-lid.lock.json \
  aux/translatekit_provider.py \
  /opt/speech-harness/
COPY --chown=root:root aux/runtime/ /opt/speech-harness/runtime/
COPY --chown=root:root \
  out/standalone/soda_speech_harness \
  out/standalone/soda_gasr_helper \
  /opt/speech-harness/
COPY --from=translatekit-artifacts --chown=root:root \
  /opt/speech-harness/translatekit \
  /opt/speech-harness/translatekit
COPY --from=ambernet-lid-artifacts --chown=root:root \
  /opt/speech-harness/lid \
  /opt/speech-harness/lid
COPY --chown=node:node \
  live-caption-server/src/index.js \
  live-caption-server/src/harness.js \
  live-caption-server/src/language_log.js \
  live-caption-server/src/relay.js \
  ./src/
COPY aux/install_chromeos_soda.py /tmp/install_chromeos_soda.py
COPY live-caption-server/scripts/install-translatekit.mjs /tmp/install-translatekit.mjs
COPY live-caption-server/scripts/install-ambernet-lid.mjs /tmp/install-ambernet-lid.mjs
RUN chmod 755 \
    /opt/speech-harness/soda_speech_harness \
    /opt/speech-harness/soda_gasr_helper \
    /opt/speech-harness/translatekit_provider.py \
    /opt/speech-harness/runtime/ld-linux.so \
  && test -x /opt/speech-harness/runtime/ld-linux.so \
  && python3 /tmp/install_chromeos_soda.py verify \
      --lock=/opt/speech-harness/chromeos-soda.lock.json \
      --runtime=/opt/speech-harness/runtime \
  && node /tmp/install-translatekit.mjs verify \
      --lock=/opt/speech-harness/translatekit.lock.json \
      --runtime=/opt/speech-harness/translatekit \
  && node /tmp/install-ambernet-lid.mjs verify \
      --lock=/opt/speech-harness/ambernet-lid.lock.json \
      --runtime=/opt/speech-harness/lid \
  && rm \
    /tmp/install_chromeos_soda.py \
    /tmp/install-translatekit.mjs \
    /tmp/install-ambernet-lid.mjs

ENV PORT=8080 \
    AUDIO_PORT=7000 \
    PCM_SAMPLE_RATE=48000 \
    LANGUAGE=en-US \
    TRANSLATION_ENABLED=1 \
    SPEECH_HARNESS_WARM_LANGUAGE_POOL=0 \
    SPEECH_HARNESS_AMBERNET_LID_ROUTER=1 \
    SPEECH_HARNESS_AMBERNET_LID_SHADOW=0 \
    SPEECH_HARNESS_AMBERNET_LID_LIBRARY=/opt/speech-harness/lid/lib/libonnxruntime.so \
    SPEECH_HARNESS_AMBERNET_LID_MODEL=/opt/speech-harness/lid/model/ambernet.onnx \
    HARNESS_RESTART_DELAY_MS=100 \
    HARNESS_PROGRAM=/opt/speech-harness/soda_speech_harness \
    SODA_RUNTIME_ROOT=/opt/speech-harness/runtime \
    TRANSLATOR_PROGRAM=/opt/speech-harness/translatekit_provider.py \
    TRANSLATOR_CONFIG=/opt/speech-harness/translatekit/translatekit.conf \
    LANGUAGE_LOG_FILE=/app/telemetry/language-switches.ndjson \
    LANGUAGE_LOG_MAX_BYTES=1048576 \
    LANGUAGE_LOG_MAX_FILES=14 \
    SODA_CHROMEOS_RELEASE=151-16733.57.0 \
    SODA_CHROMEOS_MODEL=libsoda-model-en-us-cnch24d3

HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=6 \
  CMD node -e "fetch('http://127.0.0.1:8080/health').then(async response => { const body = await response.json(); if (!response.ok || body.status?.state !== 'listening') process.exit(1); }).catch(() => process.exit(1))"

USER node
EXPOSE 8080 7000
ENTRYPOINT ["node", "src/index.js"]
