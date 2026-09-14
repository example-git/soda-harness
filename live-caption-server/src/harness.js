import { spawn } from "node:child_process";

const positiveInteger = (name, value) => {
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed) || parsed < 1) throw new Error(`${name} must be a positive integer`);
  return parsed;
};

const sourceEndFrame = (event) => {
  const direct = event.payload?.audio_session_end_frame;
  if (direct !== undefined) return direct;
  return event.source_ranges?.at(-1)?.session_end_frame;
};

const frameTimeMs = (frame, sampleRate) => {
  if (frame === undefined) return undefined;
  try {
    return Number(BigInt(frame) * 1_000n / BigInt(sampleRate));
  } catch {
    return undefined;
  }
};

const elapsedMilliseconds = (startNs, endNs) => {
  if (typeof startNs !== "bigint" || typeof endNs !== "bigint" || endNs < startNs) return undefined;
  return Math.round(Number(endNs - startNs) / 1_000) / 1_000;
};

const noLanguageLog = { record: () => {} };
const isEnglish = (language) =>
  typeof language === "string" && language.split(/[-_]/, 1)[0].toLowerCase() === "en";

export class CaptionHarnessEngine {
  #child;
  #restartTimer;
  #stopping = false;
  #generation = 0;
  #nextSessionId = 0;
  #stdoutBuffer = Buffer.alloc(0);
  #translationEnabled;

  constructor({
    relay,
    program,
    componentRoot,
    language = "en-US",
    listenAddress = "0.0.0.0",
    listenPort = 7000,
    sampleRate = 48_000,
    restartDelayMs = 100,
    maxRecordBytes = 2 * 1024 * 1024,
    translatorProgram = "/opt/speech-harness/translatekit_provider.py",
    translatorConfig = "/opt/speech-harness/translatekit/translatekit.conf",
    translationEnabled = false,
    languageLog = noLanguageLog,
    monotonicClock = process.hrtime.bigint,
    spawnFactory = spawn,
  }) {
    if (!relay) throw new Error("relay is required");
    if (!program) throw new Error("HARNESS_PROGRAM is required");
    if (!componentRoot) throw new Error("SODA_RUNTIME_ROOT is required");
    this.relay = relay;
    this.program = program;
    this.componentRoot = componentRoot;
    this.language = language;
    this.listenAddress = listenAddress;
    this.listenPort = positiveInteger("AUDIO_PORT", listenPort);
    this.sampleRate = positiveInteger("PCM_SAMPLE_RATE", sampleRate);
    this.restartDelayMs = positiveInteger("HARNESS_RESTART_DELAY_MS", restartDelayMs);
    this.maxRecordBytes = positiveInteger("HARNESS_MAX_RECORD_BYTES", maxRecordBytes);
    if (!translatorProgram) throw new Error("TRANSLATOR_PROGRAM is required");
    if (!translatorConfig) throw new Error("TRANSLATOR_CONFIG is required");
    if (typeof translationEnabled !== "boolean") throw new Error("translationEnabled must be a boolean");
    if (typeof languageLog?.record !== "function") throw new Error("languageLog.record must be a function");
    if (typeof monotonicClock !== "function") throw new Error("monotonicClock must be a function");
    this.translatorProgram = translatorProgram;
    this.translatorConfig = translatorConfig;
    this.#translationEnabled = translationEnabled;
    this.languageLog = languageLog;
    this.monotonicClock = monotonicClock;
    this.spawnFactory = spawnFactory;
  }

  start() {
    if (this.#child || this.#restartTimer) return;
    this.#stopping = false;
    this.#spawn();
  }

  configure({ translationEnabled }) {
    if (typeof translationEnabled !== "boolean") throw new Error("translationEnabled must be a boolean");
    this.#translationEnabled = translationEnabled;
    this.#writeControl();
  }

  async stop() {
    this.#stopping = true;
    clearTimeout(this.#restartTimer);
    this.#restartTimer = undefined;
    const child = this.#child;
    if (!child) return;
    const closed = new Promise((resolve) => child.once("close", resolve));
    child.kill("SIGTERM");
    await Promise.race([
      closed,
      new Promise((resolve) => setTimeout(resolve, 1_000)),
    ]);
    if (this.#child === child) child.kill("SIGKILL");
  }

  #spawn() {
    if (this.#stopping || this.#child) return;
    this.#generation += 1;
    this.#stdoutBuffer = Buffer.alloc(0);
    this.relay.setStatus("starting", `Starting local caption engine generation ${this.#generation}.`);
    const args = [
      "--backend=soda",
      `--soda-component-root=${this.componentRoot}`,
      `--listen-address=${this.listenAddress}`,
      `--listen-port=${this.listenPort}`,
      "--stop-on-eof",
      "--auto-language",
      `--sample-rate=${this.sampleRate}`,
      "--channels=1",
      "--surface=raw,translated",
      `--language=${this.language}`,
      "--target-language=en",
      "--translator=process",
      `--translator-program=${this.translatorProgram}`,
      `--translator-config=${this.translatorConfig}`,
      "--control-stdin",
    ];
    const child = this.spawnFactory(this.program, args, {
      stdio: ["pipe", "pipe", "pipe"],
    });
    const instance = {
      child,
      finished: false,
      generation: this.#generation,
      canonicalSessionId: undefined,
      publicSessionId: undefined,
      presentationAudioEndMediaTimeMs: undefined,
      sourceLanguage: this.language,
      languageStartedAtNs: undefined,
    };
    this.#child = child;
    child.stdin.on("error", (error) => this.#finish(instance, `Caption engine control failed: ${error.message}`));
    this.#writeControl();
    child.stdout.on("data", (data) => this.#readStdout(instance, data));
    child.stderr.on("data", (data) => process.stderr.write(data));
    child.once("error", (error) => this.#finish(instance, `Caption engine failed to start: ${error.message}`));
    child.once("close", (code, signal) => {
      const outcome = signal ? `signal ${signal}` : `status ${code}`;
      this.#finish(instance, `Caption engine exited with ${outcome}.`);
    });
  }

  #readStdout(instance, data) {
    if (this.#child !== instance.child || instance.finished) return;
    let bytes = Buffer.concat([this.#stdoutBuffer, data]);
    for (;;) {
      const newline = bytes.indexOf(0x0a);
      if (newline < 0) break;
      const line = bytes.subarray(0, newline);
      bytes = bytes.subarray(newline + 1);
      if (line.length === 0) continue;
      if (line.length > this.maxRecordBytes) return this.#failProtocol(instance, "Caption event exceeded its byte limit.");
      try {
        this.#handleEvent(instance, JSON.parse(line.toString("utf8")));
      } catch (error) {
        return this.#failProtocol(instance, `Invalid caption event: ${error.message}`);
      }
    }
    if (bytes.length > this.maxRecordBytes) return this.#failProtocol(instance, "Caption event exceeded its byte limit.");
    this.#stdoutBuffer = Buffer.from(bytes);
  }

  #handleEvent(instance, event) {
    if (!event || event.schema_version !== 1 || typeof event.kind !== "string") {
      throw new Error("unsupported canonical event envelope");
    }
    if (event.kind === "lifecycle" && event.payload?.event_kind === "started") {
      this.relay.setStatus("listening", `Local caption engine is listening on PCM port ${this.listenPort}.`);
      return;
    }
    if (event.kind === "source" && event.payload?.event_kind === "attached") {
      if (typeof event.session_id !== "string" || event.session_id.length === 0) {
        throw new Error("source attachment is missing its canonical session identity");
      }
      if (this.#nextSessionId === Number.MAX_SAFE_INTEGER) {
        throw new Error("public session identity is exhausted");
      }
      instance.canonicalSessionId = event.session_id;
      instance.publicSessionId = ++this.#nextSessionId;
      instance.presentationAudioEndMediaTimeMs = undefined;
      instance.sourceLanguage = this.language;
      instance.languageStartedAtNs = this.monotonicClock();
      this.languageLog.record("language_session_started", {
        engine_generation: instance.generation,
        session_id: instance.publicSessionId,
        initial_language: instance.sourceLanguage,
        source_epoch: event.payload.source_epoch,
      });
      this.relay.setAudioState("connected", {
        sessionId: instance.publicSessionId,
        sourceEpoch: event.payload.source_epoch,
        sampleRate: this.sampleRate,
        channels: 1,
        format: "s16le",
        audioEndMediaTimeMs: 0,
        droppedAudioMs: 0,
      });
      return;
    }
    if (event.kind === "recognition_update") {
      if (this.#translationEnabled && !isEnglish(instance.sourceLanguage)) return;
      const hypothesis = event.payload?.hypotheses?.[0];
      if (!hypothesis || typeof hypothesis.text !== "string") return;
      this.#publishCaption(instance, event, hypothesis.text, {
        confidence: hypothesis.confidence,
        language: instance.sourceLanguage,
        translated: false,
        segmentId: event.payload.segment_id,
        revision: event.payload.revision,
      });
      return;
    }
    if (event.kind === "translated_caption_revision") {
      if (!this.#translationEnabled || event.payload?.status !== "translated" ||
          isEnglish(event.payload?.source_language) ||
          typeof event.payload?.text !== "string") return;
      this.#publishCaption(instance, event, event.payload.text, {
        language: event.payload.target_language,
        sourceLanguage: event.payload.source_language,
        translated: true,
        translationStatus: event.payload.status,
        segmentId: event.payload.translated_segment_id,
        revision: event.payload.translated_revision,
      });
      return;
    }
    if (event.kind === "language_update") {
      if (event.payload?.application_status === "applied" &&
          typeof event.payload.language === "string" &&
          event.payload.language !== instance.sourceLanguage) {
        const switchedAtNs = this.monotonicClock();
        this.languageLog.record("language_switch_applied", {
          engine_generation: instance.generation,
          session_id: instance.publicSessionId,
          from_language: instance.sourceLanguage,
          to_language: event.payload.language,
          confidence_level: event.payload.confidence_level,
          observed_previous_language_ms: elapsedMilliseconds(
            instance.languageStartedAtNs,
            switchedAtNs,
          ),
          canonical_event_id: event.event_id,
        });
        instance.sourceLanguage = event.payload.language;
        instance.languageStartedAtNs = switchedAtNs;
        this.relay.broadcast({ type: "language", ...event.payload, timestamp: new Date().toISOString() });
      }
      return;
    }
    if (event.kind === "error") {
      const detail = event.payload?.message || event.payload?.code || "Caption engine error";
      if (event.payload?.scope === "surface" &&
          event.payload?.terminates_surface === false &&
          event.payload?.terminates_session === false) {
        process.stderr.write(`Caption surface warning: ${detail}\n`);
        return;
      }
      this.relay.setStatus("error", detail);
      return;
    }
    if (event.kind === "completion" && event.payload?.scope === "session" &&
        event.session_id === instance.canonicalSessionId) {
      this.#recordSessionEnded(instance, {
        endReason: event.payload.reason || "session_completion",
        successClass: event.payload.success_class,
      });
      this.relay.setAudioState("disconnected", { sessionId: instance.publicSessionId });
      instance.canonicalSessionId = undefined;
      instance.publicSessionId = undefined;
      instance.presentationAudioEndMediaTimeMs = undefined;
      instance.sourceLanguage = this.language;
      instance.languageStartedAtNs = undefined;
    }
  }

  #publishCaption(instance, event, text, metadata) {
    if (event.session_id !== instance.canonicalSessionId) return;
    const normalizedText = text.replace(/[\r\n]+/g, " ");
    if (!normalizedText.trim()) return;
    const audioEndMediaTimeMs = frameTimeMs(sourceEndFrame(event), this.sampleRate);
    if (audioEndMediaTimeMs !== undefined &&
        instance.presentationAudioEndMediaTimeMs !== undefined &&
        audioEndMediaTimeMs < instance.presentationAudioEndMediaTimeMs) {
      return;
    }
    if (audioEndMediaTimeMs !== undefined) {
      instance.presentationAudioEndMediaTimeMs = audioEndMediaTimeMs;
    }
    this.relay.noteAudio({ audioEndMediaTimeMs });
    this.relay.publish(event.payload.is_final ? "final" : "interim", normalizedText, {
      ...metadata,
      canonicalEventId: event.event_id,
    });
  }

  #writeControl() {
    const stdin = this.#child?.stdin;
    if (!stdin || stdin.destroyed || !stdin.writable) return;
    stdin.write(`translation=${this.#translationEnabled ? "on" : "off"}\n`);
  }

  #failProtocol(instance, detail) {
    this.relay.setStatus("error", detail);
    instance.child.kill("SIGTERM");
  }

  #finish(instance, detail) {
    if (instance.finished) return;
    instance.finished = true;
    if (this.#child === instance.child) this.#child = undefined;
    this.#stdoutBuffer = Buffer.alloc(0);
    if (instance.canonicalSessionId !== undefined) {
      this.#recordSessionEnded(instance, { endReason: "engine_exit" });
      this.relay.setAudioState("disconnected", { sessionId: instance.publicSessionId });
      instance.canonicalSessionId = undefined;
      instance.publicSessionId = undefined;
      instance.presentationAudioEndMediaTimeMs = undefined;
      instance.sourceLanguage = this.language;
      instance.languageStartedAtNs = undefined;
    }
    if (this.#stopping) return;
    this.relay.setStatus("restarting", detail);
    clearTimeout(this.#restartTimer);
    this.#restartTimer = setTimeout(() => {
      this.#restartTimer = undefined;
      this.#spawn();
    }, this.restartDelayMs);
  }

  #recordSessionEnded(instance, { endReason, successClass }) {
    const endedAtNs = this.monotonicClock();
    this.languageLog.record("language_session_ended", {
      engine_generation: instance.generation,
      session_id: instance.publicSessionId,
      final_language: instance.sourceLanguage,
      observed_final_language_ms: elapsedMilliseconds(
        instance.languageStartedAtNs,
        endedAtNs,
      ),
      end_reason: endReason,
      success_class: successClass,
    });
  }

}
