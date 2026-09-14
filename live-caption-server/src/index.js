import http from "node:http";
import { CaptionHarnessEngine } from "./harness.js";
import { RollingLanguageLog } from "./language_log.js";
import { CaptionRelay } from "./relay.js";

const configuredBoolean = (name, fallback) => {
  const value = process.env[name];
  if (value === undefined) return fallback;
  if (value === "1") return true;
  if (value === "0") return false;
  throw new Error(`${name} must be 0 or 1`);
};

const port = Number(process.env.PORT || 8080);
const audioPort = Number(process.env.AUDIO_PORT || 7000);
const sampleRate = Number(process.env.PCM_SAMPLE_RATE || 48_000);
const language = process.env.LANGUAGE || "en-US";
const restartDelayMs = Number(process.env.HARNESS_RESTART_DELAY_MS || 100);
const harnessProgram = process.env.HARNESS_PROGRAM || "/opt/speech-harness/soda_speech_harness";
const sodaRuntimeRoot = process.env.SODA_RUNTIME_ROOT || "/opt/speech-harness/runtime";
const translatorProgram = process.env.TRANSLATOR_PROGRAM || "/opt/speech-harness/translatekit_provider.py";
const translatorConfig = process.env.TRANSLATOR_CONFIG || "/opt/speech-harness/translatekit/translatekit.conf";
const translationEnabled = configuredBoolean("TRANSLATION_ENABLED", true);
const languageLog = new RollingLanguageLog({
  filePath: process.env.LANGUAGE_LOG_FILE || "/app/telemetry/language-switches.ndjson",
  maxBytes: Number(process.env.LANGUAGE_LOG_MAX_BYTES || 1024 * 1024),
  maxFiles: Number(process.env.LANGUAGE_LOG_MAX_FILES || 14),
});
languageLog.record("language_service_started", { initial_language: language });

const relay = new CaptionRelay({ language, translationEnabled });
const captionEngine = new CaptionHarnessEngine({
  relay,
  program: harnessProgram,
  componentRoot: sodaRuntimeRoot,
  language,
  listenPort: audioPort,
  sampleRate,
  restartDelayMs,
  translatorProgram,
  translatorConfig,
  translationEnabled,
  languageLog,
});
relay.setControlHandler((configuration) => captionEngine.configure(configuration));

const eventServer = http.createServer((request, response) => {
  const { pathname } = new URL(request.url, "http://localhost");
  if (pathname === "/health") {
    response.writeHead(200, { "content-type": "application/json; charset=utf-8" });
    response.end(`${JSON.stringify(relay.snapshot())}\n`);
    return;
  }
  response.writeHead(426, { "content-type": "text/plain; charset=utf-8" });
  response.end("WebSocket upgrade required\n");
});
eventServer.on("upgrade", (request, socket, head) => {
  const { pathname } = new URL(request.url, "http://localhost");
  if (pathname === "/live") {
    relay.handleUpgrade(request, socket, head);
    return;
  }
  socket.destroy();
});

const listen = (server, listenPort, host) => new Promise((resolve, reject) => {
  server.once("error", reject);
  server.listen(listenPort, host, () => {
    server.off("error", reject);
    resolve();
  });
});

const closeServer = (server) => server.listening
  ? new Promise((resolve) => server.close(() => resolve()))
  : Promise.resolve();

let stopping = false;
const cleanup = async () => {
  if (stopping) return;
  stopping = true;
  relay.setStatus("stopping");
  await captionEngine.stop();
  await closeServer(eventServer);
  await relay.close();
  languageLog.record("language_service_stopped");
  await languageLog.close();
};

const shutdown = async () => {
  await cleanup();
  process.exit(0);
};
process.once("SIGINT", shutdown);
process.once("SIGTERM", shutdown);

try {
  await listen(eventServer, port, "0.0.0.0");
  console.log(`Caption WebSocket listening on :${port}; raw PCM will listen on :${audioPort}`);
  captionEngine.start();
} catch (error) {
  relay.setStatus("error", error.message);
  console.error(error);
  await cleanup();
  process.exitCode = 1;
}
