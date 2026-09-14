import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import test from "node:test";
import { CaptionHarnessEngine } from "../src/harness.js";
import { CaptionFormatter } from "../src/relay.js";

class FakeChild extends EventEmitter {
  constructor() {
    super();
    this.stdin = new PassThrough();
    this.stdout = new PassThrough();
    this.stderr = new PassThrough();
    this.signals = [];
    this.closed = false;
  }

  kill(signal) {
    this.signals.push(signal);
    if (!this.closed) {
      this.closed = true;
      queueMicrotask(() => this.emit("close", null, signal));
    }
    return true;
  }
}

const canonicalEvent = (kind, payload, extra = {}) => ({
  schema_version: 1,
  event_id: `event-${Math.random()}`,
  session_id: "session-1",
  kind,
  payload,
  ...extra,
});

const createRelay = () => {
  const events = [];
  return {
    events,
    setStatus: (state, detail) => events.push({ method: "status", state, detail }),
    setAudioState: (state, metadata) => events.push({ method: "audio", state, ...metadata }),
    noteAudio: (metadata) => events.push({ method: "noteAudio", ...metadata }),
    publish: (type, text, metadata) => events.push({ method: "publish", type, text, ...metadata }),
    broadcast: (event) => events.push({ method: "broadcast", event }),
  };
};

const waitFor = async (predicate, timeoutMs = 500) => {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() >= deadline) throw new Error("timed out waiting for condition");
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
};

test("English display formatting changes finals without changing interim text", () => {
  const interim = new CaptionFormatter({ lineWidth: 80, maxLines: 1, language: "en-US" });
  assert.equal(interim.format("interim", "hello from the recognizer"), "hello from the recognizer");

  const final = new CaptionFormatter({ lineWidth: 80, maxLines: 1, language: "en-US" });
  assert.equal(final.format("final", "hello from the recognizer"), "Hello from the recognizer.");

  const punctuated = new CaptionFormatter({ lineWidth: 80, maxLines: 1, language: "en-US" });
  assert.equal(punctuated.format("final", "already finished!"), "Already finished!");

  const nonEnglish = new CaptionFormatter({ lineWidth: 80, maxLines: 1, language: "ja-JP" });
  assert.equal(nonEnglish.format("final", "そのまま"), "そのまま");
});

test("caption harness removes backend line breaks before forwarding recognition", async () => {
  const relay = createRelay();
  const launches = [];
  const engine = new CaptionHarnessEngine({
    relay,
    program: "/opt/speech-harness/soda_speech_harness",
    componentRoot: "/opt/speech-harness/runtime",
    listenPort: 7000,
    sampleRate: 48_000,
    restartDelayMs: 10,
    spawnFactory: (program, args, options) => {
      const child = new FakeChild();
      launches.push({ program, args, options, child });
      return child;
    },
  });

  engine.start();
  assert.equal(launches.length, 1);
  assert.equal(launches[0].program, "/opt/speech-harness/soda_speech_harness");
  assert.ok(launches[0].args.includes("--listen-address=0.0.0.0"));
  assert.ok(launches[0].args.includes("--listen-port=7000"));
  assert.ok(launches[0].args.includes("--stop-on-eof"));
  assert.ok(launches[0].args.includes("--auto-language"));
  assert.ok(launches[0].args.includes("--sample-rate=48000"));
  assert.ok(launches[0].args.includes("--channels=1"));
  assert.ok(launches[0].args.includes("--surface=raw,translated"));
  assert.ok(launches[0].args.includes("--target-language=en"));
  assert.ok(launches[0].args.includes("--translator=process"));
  assert.ok(launches[0].args.includes("--control-stdin"));
  assert.deepEqual(launches[0].options.stdio, ["pipe", "pipe", "pipe"]);

  const records = [
    canonicalEvent("lifecycle", { event_kind: "started" }),
    canonicalEvent("source", { event_kind: "attached", source_epoch: "2" }),
    canonicalEvent("recognition_update", {
      is_final: false,
      segment_id: "4",
      revision: "7",
      hypotheses: [{ text: "hello\nwor", confidence: 0.6 }],
    }, {
      source_ranges: [{ session_end_frame: "48000" }],
    }),
    canonicalEvent("recognition_update", {
      is_final: true,
      segment_id: "4",
      revision: "8",
      hypotheses: [{ text: "hello\r\nworld", confidence: 0.9 }],
      audio_session_end_frame: "96000",
    }),
  ].map((record) => `${JSON.stringify(record)}\n`).join("");
  const encodedRecords = Buffer.from(records);
  launches[0].child.stdout.write(encodedRecords.subarray(0, 31));
  launches[0].child.stdout.write(encodedRecords.subarray(31));

  await waitFor(() => relay.events.filter((event) => event.method === "publish").length === 2);
  assert.deepEqual(
    relay.events.filter((event) => event.method === "publish").map((event) => ({
      type: event.type,
      text: event.text,
      audioEndMediaTimeMs: relay.events.findLast((candidate) => candidate.method === "noteAudio" && candidate.audioEndMediaTimeMs <= (event.type === "interim" ? 1000 : 2000))?.audioEndMediaTimeMs,
    })),
    [
      { type: "interim", text: "hello wor", audioEndMediaTimeMs: 1000 },
      { type: "final", text: "hello world", audioEndMediaTimeMs: 2000 },
    ],
  );

  await engine.stop();
  assert.deepEqual(launches[0].child.signals, ["SIGTERM"]);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(launches.length, 1);
});

test("caption harness logs completed language switches and observed durations", async () => {
  const relay = createRelay();
  const child = new FakeChild();
  const languageRecords = [];
  const monotonicTimes = [0n, 5_000_000_000n, 12_000_000_000n, 20_000_000_000n];
  const engine = new CaptionHarnessEngine({
    relay,
    program: "/engine",
    componentRoot: "/runtime",
    language: "en-US",
    restartDelayMs: 10,
    languageLog: {
      record: (event, fields) => languageRecords.push({ event, ...fields }),
    },
    monotonicClock: () => monotonicTimes.shift(),
    spawnFactory: () => child,
  });

  engine.start();
  const send = (...events) => child.stdout.write(
    events.map((event) => `${JSON.stringify(event)}\n`).join(""),
  );
  const koreanSwitch = canonicalEvent("language_update", {
    language: "ko-kr",
    confidence_level: "high",
    application_status: "applied",
  });
  const englishSwitch = canonicalEvent("language_update", {
    language: "en-us",
    confidence_level: "high",
    application_status: "applied",
  });
  send(
    canonicalEvent("lifecycle", { event_kind: "started" }),
    canonicalEvent("source", { event_kind: "attached", source_epoch: "1" }),
    canonicalEvent("language_update", {
      language: "ja-jp",
      confidence_level: "low",
      application_status: "not_requested",
    }),
    koreanSwitch,
    { ...koreanSwitch, event_id: "duplicate-korean-switch" },
    canonicalEvent("recognition_update", {
      is_final: false,
      segment_id: "1",
      revision: "1",
      hypotheses: [{ text: "한국어" }],
      audio_session_end_frame: "48000",
    }),
    englishSwitch,
    { ...englishSwitch, event_id: "duplicate-english-switch" },
    canonicalEvent("completion", {
      scope: "session",
      reason: "drained",
      success_class: "succeeded",
    }),
  );

  await waitFor(() => relay.events.some((event) => event.method === "publish"));
  const published = relay.events.find((event) => event.method === "publish");
  assert.equal(published.language, "ko-kr");
  const broadcasts = relay.events.filter((event) => event.method === "broadcast");
  assert.deepEqual(broadcasts.map((event) => event.event.language), ["ko-kr", "en-us"]);
  assert.ok(broadcasts.every((event) => event.event.application_status === "applied"));
  assert.deepEqual(
    languageRecords.map((record) => ({
      event: record.event,
      sessionId: record.session_id,
      from: record.from_language,
      to: record.to_language,
      duration: record.observed_previous_language_ms ?? record.observed_final_language_ms,
      finalLanguage: record.final_language,
      endReason: record.end_reason,
    })),
    [
      {
        event: "language_session_started",
        sessionId: 1,
        from: undefined,
        to: undefined,
        duration: undefined,
        finalLanguage: undefined,
        endReason: undefined,
      },
      {
        event: "language_switch_applied",
        sessionId: 1,
        from: "en-US",
        to: "ko-kr",
        duration: 5000,
        finalLanguage: undefined,
        endReason: undefined,
      },
      {
        event: "language_switch_applied",
        sessionId: 1,
        from: "ko-kr",
        to: "en-us",
        duration: 7000,
        finalLanguage: undefined,
        endReason: undefined,
      },
      {
        event: "language_session_ended",
        sessionId: 1,
        from: undefined,
        to: undefined,
        duration: 8000,
        finalLanguage: "en-us",
        endReason: "drained",
      },
    ],
  );
  assert.ok(languageRecords.every((record) => !("text" in record)));

  await engine.stop();
});

test("caption harness toggles translated output without restarting", async () => {
  const relay = createRelay();
  const launches = [];
  const engine = new CaptionHarnessEngine({
    relay,
    program: "/engine",
    componentRoot: "/runtime",
    language: "ja",
    restartDelayMs: 10,
    spawnFactory: () => {
      const child = new FakeChild();
      launches.push(child);
      return child;
    },
  });

  engine.start();
  assert.equal(launches[0].stdin.read().toString(), "translation=off\n");
  const send = (...events) => launches[0].stdout.write(
    events.map((event) => `${JSON.stringify(event)}\n`).join(""),
  );
  send(
    canonicalEvent("lifecycle", { event_kind: "started" }),
    canonicalEvent("source", { event_kind: "attached", source_epoch: "1" }),
    canonicalEvent("recognition_update", {
      is_final: false,
      segment_id: "1",
      revision: "1",
      hypotheses: [{ text: "raw japanese" }],
      audio_session_end_frame: "48000",
    }),
  );
  await waitFor(() => relay.events.filter((event) => event.method === "publish").length === 1);

  engine.configure({ translationEnabled: true });
  assert.equal(launches[0].stdin.read().toString(), "translation=on\n");
  send(
    canonicalEvent("recognition_update", {
      is_final: false,
      segment_id: "1",
      revision: "2",
      hypotheses: [{ text: "ignored raw" }],
      audio_session_end_frame: "96000",
    }),
    canonicalEvent("translated_caption_revision", {
      is_final: false,
      translated_segment_id: "segment-1",
      translated_revision: "1",
      source_language: "ja",
      target_language: "en",
      text: "translated English",
      status: "translated",
      audio_session_end_frame: "96000",
    }),
  );
  await waitFor(() => relay.events.filter((event) => event.method === "publish").length === 2);

  engine.configure({ translationEnabled: false });
  assert.equal(launches[0].stdin.read().toString(), "translation=off\n");
  send(
    canonicalEvent("translated_caption_revision", {
      is_final: false,
      translated_segment_id: "segment-1",
      translated_revision: "2",
      source_language: "ja",
      target_language: "en",
      text: "ignored translation",
      status: "translated",
      audio_session_end_frame: "144000",
    }),
    canonicalEvent("recognition_update", {
      is_final: true,
      segment_id: "2",
      revision: "1",
      hypotheses: [{ text: "raw again" }],
      audio_session_end_frame: "144000",
    }),
  );
  await waitFor(() => relay.events.filter((event) => event.method === "publish").length === 3);

  assert.equal(launches.length, 1);
  assert.deepEqual(
    relay.events.filter((event) => event.method === "publish").map((event) => ({
      text: event.text,
      translated: event.translated,
      language: event.language,
      sourceLanguage: event.sourceLanguage,
    })),
    [
      { text: "raw japanese", translated: false, language: "ja", sourceLanguage: undefined },
      { text: "translated English", translated: true, language: "en", sourceLanguage: "ja" },
      { text: "raw again", translated: false, language: "ja", sourceLanguage: undefined },
    ],
  );

  await engine.stop();
});

test("caption harness forwards raw English and only successful foreign translation", async () => {
  const relay = createRelay();
  const child = new FakeChild();
  const engine = new CaptionHarnessEngine({
    relay,
    program: "/engine",
    componentRoot: "/runtime",
    language: "en-US",
    translationEnabled: true,
    restartDelayMs: 10,
    spawnFactory: () => child,
  });

  engine.start();
  const send = (...events) => child.stdout.write(
    events.map((event) => `${JSON.stringify(event)}\n`).join(""),
  );
  send(
    canonicalEvent("source", { event_kind: "attached", source_epoch: "1" }),
    canonicalEvent("recognition_update", {
      is_final: false,
      segment_id: "1",
      revision: "1",
      hypotheses: [{ text: "direct English" }],
      audio_session_end_frame: "48000",
    }),
    canonicalEvent("language_update", {
      language: "es-us",
      confidence_level: "high",
      application_status: "applied",
    }),
    canonicalEvent("recognition_update", {
      is_final: false,
      segment_id: "2",
      revision: "1",
      hypotheses: [{ text: "texto en español" }],
      audio_session_end_frame: "96000",
    }),
    canonicalEvent("translated_caption_revision", {
      is_final: false,
      translated_segment_id: "segment-2",
      translated_revision: "1",
      source_language: "es-us",
      target_language: "en",
      text: "texto en español",
      status: "source_text_fallback",
      audio_session_end_frame: "96000",
    }),
    canonicalEvent("translated_caption_revision", {
      is_final: false,
      translated_segment_id: "segment-2",
      translated_revision: "2",
      source_language: "es-us",
      target_language: "en",
      text: "Spanish text",
      status: "translated",
      audio_session_end_frame: "96000",
    }),
  );

  await waitFor(() => relay.events.filter((event) => event.method === "publish").length === 2);
  assert.deepEqual(
    relay.events.filter((event) => event.method === "publish").map((event) => ({
      text: event.text,
      translated: event.translated,
      sourceLanguage: event.sourceLanguage,
      translationStatus: event.translationStatus,
    })),
    [
      {
        text: "direct English",
        translated: false,
        sourceLanguage: undefined,
        translationStatus: undefined,
      },
      {
        text: "Spanish text",
        translated: true,
        sourceLanguage: "es-us",
        translationStatus: "translated",
      },
    ],
  );

  await engine.stop();
});

test("recoverable translation errors do not replace healthy service status", async () => {
  const relay = createRelay();
  const child = new FakeChild();
  const engine = new CaptionHarnessEngine({
    relay,
    program: "/engine",
    componentRoot: "/runtime",
    translationEnabled: true,
    restartDelayMs: 10,
    spawnFactory: () => child,
  });

  engine.start();
  const send = (...events) => child.stdout.write(
    events.map((event) => `${JSON.stringify(event)}\n`).join(""),
  );
  send(
    canonicalEvent("lifecycle", { event_kind: "started" }),
    canonicalEvent("source", { event_kind: "attached", source_epoch: "1" }),
    canonicalEvent("language_update", {
      language: "ja-jp",
      confidence_level: "high",
      application_status: "applied",
    }),
    canonicalEvent("error", {
      scope: "surface",
      code: "translation_provider_failed",
      message: "TranslateKit output is empty or exceeds the request limit.",
      terminates_surface: false,
      terminates_session: false,
    }, { surface_id: "surface-2" }),
    canonicalEvent("translated_caption_revision", {
      is_final: false,
      translated_segment_id: "segment-1",
      translated_revision: "1",
      source_language: "ja-jp",
      target_language: "en",
      text: "Recovered English translation",
      status: "translated",
      audio_session_end_frame: "48000",
    }),
  );

  await waitFor(() => relay.events.some((event) =>
    event.method === "publish" && event.text === "Recovered English translation"));
  assert.equal(
    relay.events.some((event) => event.method === "status" && event.state === "error"),
    false,
  );

  await engine.stop();
});

test("caption harness keeps one process across canonical feed sessions", async () => {
  const relay = createRelay();
  const launches = [];
  const engine = new CaptionHarnessEngine({
    relay,
    program: "/engine",
    componentRoot: "/runtime",
    restartDelayMs: 10,
    spawnFactory: () => {
      const child = new FakeChild();
      launches.push(child);
      return child;
    },
  });

  engine.start();
  const feed = (sessionId, text) => [
    canonicalEvent("lifecycle", { event_kind: "started" }, { session_id: sessionId }),
    canonicalEvent("source", { event_kind: "attached", source_epoch: "1" }, { session_id: sessionId }),
    canonicalEvent("recognition_update", {
      is_final: true,
      segment_id: "1",
      revision: "1",
      hypotheses: [{ text }],
    }, { session_id: sessionId }),
    canonicalEvent("completion", { scope: "session" }, { session_id: sessionId }),
  ].map((record) => `${JSON.stringify(record)}\n`).join("");

  launches[0].stdout.write(feed("session-1", "first feed"));
  launches[0].stdout.write(feed("session-2", "second feed"));
  await waitFor(() => relay.events.filter((event) => event.method === "publish").length === 2);

  assert.equal(launches.length, 1);
  assert.deepEqual(
    relay.events.filter((event) => event.method === "audio").map((event) => ({
      state: event.state,
      sessionId: event.sessionId,
    })),
    [
      { state: "connected", sessionId: 1 },
      { state: "disconnected", sessionId: 1 },
      { state: "connected", sessionId: 2 },
      { state: "disconnected", sessionId: 2 },
    ],
  );
  assert.deepEqual(
    relay.events.filter((event) => event.method === "publish").map((event) => event.text),
    ["first feed", "second feed"],
  );

  await engine.stop();
  assert.deepEqual(launches[0].signals, ["SIGTERM"]);
});

test("caption harness suppresses callbacks older than the displayed audio", async () => {
  const relay = createRelay();
  const launches = [];
  const engine = new CaptionHarnessEngine({
    relay,
    program: "/engine",
    componentRoot: "/runtime",
    sampleRate: 48_000,
    restartDelayMs: 10,
    spawnFactory: () => {
      const child = new FakeChild();
      launches.push(child);
      return child;
    },
  });

  engine.start();
  const records = [
    canonicalEvent("lifecycle", { event_kind: "started" }),
    canonicalEvent("source", { event_kind: "attached", source_epoch: "1" }),
    canonicalEvent("recognition_update", {
      is_final: false,
      segment_id: "1",
      revision: "1",
      hypotheses: [{ text: "current text" }],
      audio_session_end_frame: "96000",
    }),
    canonicalEvent("recognition_update", {
      is_final: true,
      segment_id: "1",
      revision: "2",
      hypotheses: [{ text: "older final" }],
      audio_session_end_frame: "48000",
    }),
    canonicalEvent("recognition_update", {
      is_final: false,
      segment_id: "2",
      revision: "1",
      hypotheses: [{ text: "older queued partial" }],
      audio_session_end_frame: "72000",
    }),
    canonicalEvent("recognition_update", {
      is_final: false,
      segment_id: "2",
      revision: "2",
      hypotheses: [{ text: "new current text" }],
      audio_session_end_frame: "120000",
    }),
  ].map((record) => `${JSON.stringify(record)}\n`).join("");
  launches[0].stdout.write(records);

  await waitFor(() => relay.events.filter((event) => event.method === "publish").length === 2);
  assert.deepEqual(
    relay.events.filter((event) => event.method === "publish").map((event) => event.text),
    ["current text", "new current text"],
  );
  assert.deepEqual(
    relay.events.filter((event) => event.method === "noteAudio").map((event) => event.audioEndMediaTimeMs),
    [2000, 2500],
  );

  await engine.stop();
});

test("caption harness restarts after process exit", async () => {
  const relay = createRelay();
  const launches = [];
  const engine = new CaptionHarnessEngine({
    relay,
    program: "/engine",
    componentRoot: "/runtime",
    restartDelayMs: 10,
    spawnFactory: () => {
      const child = new FakeChild();
      launches.push(child);
      return child;
    },
  });

  engine.start();
  launches[0].emit("close", 0, null);
  await waitFor(() => launches.length === 2);
  assert.ok(relay.events.some((event) => event.method === "status" && event.state === "restarting"));

  await engine.stop();
  assert.deepEqual(launches[1].signals, ["SIGTERM"]);
});

test("invalid harness output is terminated and restarted", async () => {
  const relay = createRelay();
  const launches = [];
  const engine = new CaptionHarnessEngine({
    relay,
    program: "/engine",
    componentRoot: "/runtime",
    restartDelayMs: 10,
    spawnFactory: () => {
      const child = new FakeChild();
      launches.push(child);
      return child;
    },
  });

  engine.start();
  launches[0].stdout.write("not-json\n");
  await waitFor(() => launches.length === 2);
  assert.deepEqual(launches[0].signals, ["SIGTERM"]);
  assert.ok(relay.events.some((event) => event.method === "status" && event.state === "error"));

  await engine.stop();
});
