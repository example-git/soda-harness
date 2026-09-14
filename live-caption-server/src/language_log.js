import {
  appendFile,
  mkdir,
  rename,
  rm,
  stat,
} from "node:fs/promises";
import { dirname } from "node:path";

const defaultMaxBytes = 1024 * 1024;
const defaultMaxFiles = 14;

const positiveInteger = (name, value) => {
  if (!Number.isSafeInteger(value) || value < 1) {
    throw new Error(`${name} must be a positive integer`);
  }
  return value;
};

const missingFile = (error) => error?.code === "ENOENT";

export class RollingLanguageLog {
  #closed = false;
  #pending = Promise.resolve();

  constructor({
    filePath,
    maxBytes = defaultMaxBytes,
    maxFiles = defaultMaxFiles,
    clock = () => new Date(),
  }) {
    if (typeof filePath !== "string" || !filePath.trim()) {
      throw new Error("LANGUAGE_LOG_FILE must be a non-empty path");
    }
    if (typeof clock !== "function") throw new Error("clock must be a function");
    this.filePath = filePath;
    this.maxBytes = positiveInteger("LANGUAGE_LOG_MAX_BYTES", maxBytes);
    this.maxFiles = positiveInteger("LANGUAGE_LOG_MAX_FILES", maxFiles);
    this.clock = clock;
  }

  record(event, fields = {}) {
    if (this.#closed) return;
    if (typeof event !== "string" || !event) throw new Error("event must be a non-empty string");
    const line = `${JSON.stringify({
      ...fields,
      schema_version: 1,
      timestamp: this.clock().toISOString(),
      event,
    })}\n`;
    this.#pending = this.#pending
      .then(() => this.#append(line))
      .catch((error) => {
        process.stderr.write(`${JSON.stringify({
          schema_version: 1,
          timestamp: new Date().toISOString(),
          event: "language_log_write_failed",
          detail: error.message,
        })}\n`);
      });
  }

  async close() {
    this.#closed = true;
    await this.#pending;
  }

  async #append(line) {
    await mkdir(dirname(this.filePath), { recursive: true });
    const lineBytes = Buffer.byteLength(line);
    let currentBytes = 0;
    try {
      currentBytes = (await stat(this.filePath)).size;
    } catch (error) {
      if (!missingFile(error)) throw error;
    }
    if (currentBytes > 0 && currentBytes + lineBytes > this.maxBytes) {
      await this.#rotate();
    }
    await appendFile(this.filePath, line, { encoding: "utf8", mode: 0o640 });
  }

  async #rotate() {
    if (this.maxFiles === 1) {
      await rm(this.filePath, { force: true });
      return;
    }
    await rm(`${this.filePath}.${this.maxFiles - 1}`, { force: true });
    for (let index = this.maxFiles - 2; index >= 1; index -= 1) {
      try {
        await rename(`${this.filePath}.${index}`, `${this.filePath}.${index + 1}`);
      } catch (error) {
        if (!missingFile(error)) throw error;
      }
    }
    try {
      await rename(this.filePath, `${this.filePath}.1`);
    } catch (error) {
      if (!missingFile(error)) throw error;
    }
  }
}
