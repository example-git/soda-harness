import assert from "node:assert/strict";
import {
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { RollingLanguageLog } from "../src/language_log.js";

const readRecord = (filePath) => JSON.parse(readFileSync(filePath, "utf8").trim());

test("language log stays bounded and resumes after service restart", async (context) => {
  const directory = mkdtempSync(join(tmpdir(), "caption-language-log-"));
  context.after(() => rmSync(directory, { recursive: true, force: true }));
  const filePath = join(directory, "language-switches.ndjson");
  const options = {
    filePath,
    maxBytes: 1,
    maxFiles: 3,
    clock: () => new Date("2026-08-28T00:00:00.000Z"),
  };

  const firstProcess = new RollingLanguageLog(options);
  for (let sessionId = 1; sessionId <= 4; sessionId += 1) {
    firstProcess.record("language_session_started", {
      session_id: sessionId,
      initial_language: "en-US",
    });
  }
  await firstProcess.close();

  assert.deepEqual(readdirSync(directory).sort(), [
    "language-switches.ndjson",
    "language-switches.ndjson.1",
    "language-switches.ndjson.2",
  ]);
  assert.deepEqual(
    [filePath, `${filePath}.1`, `${filePath}.2`].map((path) => readRecord(path).session_id),
    [4, 3, 2],
  );

  const restartedProcess = new RollingLanguageLog(options);
  restartedProcess.record("language_session_started", {
    session_id: 5,
    initial_language: "en-US",
  });
  await restartedProcess.close();

  const records = [filePath, `${filePath}.1`, `${filePath}.2`].map(readRecord);
  assert.deepEqual(records.map((record) => record.session_id), [5, 4, 3]);
  assert.ok(records.every((record) =>
    record.schema_version === 1 &&
    record.event === "language_session_started" &&
    record.timestamp === "2026-08-28T00:00:00.000Z"));
});
