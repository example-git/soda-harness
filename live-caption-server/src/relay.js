import { WebSocketServer } from "ws";

export class CaptionFormatter {
  constructor({ lineWidth = 42, maxLines = 2, language } = {}) {
    this.language = language;
    this.configure({ lineWidth, maxLines });
    this.reset();
  }

  configure({ lineWidth = this.lineWidth, maxLines = this.maxLines }) {
    if (!Number.isInteger(lineWidth) || lineWidth < 1) throw new Error("lineWidth must be a positive integer");
    if (!Number.isInteger(maxLines) || maxLines < 1) throw new Error("maxLines must be a positive integer");
    this.lineWidth = lineWidth;
    this.maxLines = maxLines;
  }

  setLanguage(language) {
    this.language = language;
  }

  reset() {
    const changed = this.lastDisplay !== undefined && this.lastDisplay !== "";
    this.committedLines = [];
    this.lastDisplay = "";
    this.lastType = undefined;
    return changed ? "" : undefined;
  }

  format(type, text) {
    let normalized = text.replace(/\s+/g, " ").trim();
    if (!normalized) return undefined;
    if (type === "final") normalized = this.#formatFinal(normalized);

    const { displayLines, visibleCommittedLines } = this.#layout(normalized);
    if (type === "final") {
      const carryCount = this.maxLines - 1;
      this.committedLines = carryCount > 0 ? displayLines.slice(-carryCount) : [];
    } else {
      this.committedLines = visibleCommittedLines;
    }

    const display = displayLines.join("\n");
    this.lastType = type;
    if (display === this.lastDisplay) return undefined;
    this.lastDisplay = display;
    return display;
  }

  #layout(text) {
    if (this.committedLines.length === 0) {
      return {
        displayLines: this.#wrap(text).slice(-this.maxLines),
        visibleCommittedLines: [],
      };
    }

    const committedTail = this.committedLines.at(-1);
    const candidates = this.committedLines.slice(0, -1).map((line) => ({
      line,
      committedLine: line,
    }));
    this.#wrap(`${committedTail} ${text}`).forEach((line, index) => {
      candidates.push({
        line,
        committedLine: index === 0 ? committedTail : undefined,
      });
    });
    const visible = candidates.slice(-this.maxLines);
    return {
      displayLines: visible.map(({ line }) => line),
      visibleCommittedLines: visible.flatMap(({ committedLine }) =>
        committedLine === undefined ? [] : [committedLine]),
    };
  }

  #formatFinal(text) {
    if (!this.language?.toLowerCase().startsWith("en")) return text;
    let formatted = text.replace(/^(\P{L}*)(\p{Ll})/u, (_match, prefix, letter) => `${prefix}${letter.toUpperCase()}`);
    if (!/[.!?。！？…](?:["'”’\)\]}»]+)?$/u.test(formatted)) formatted += ".";
    return formatted;
  }

  #wrap(text) {
    const lines = [];
    let line = "";
    for (const originalWord of text.split(" ")) {
      let word = originalWord;
      if (word.length > this.lineWidth) {
        if (line) {
          lines.push(line);
          line = "";
        }
        while (word.length > this.lineWidth) {
          lines.push(word.slice(0, this.lineWidth));
          word = word.slice(this.lineWidth);
        }
      }

      if (!word) continue;
      const candidate = line ? `${line} ${word}` : word;
      if (candidate.length <= this.lineWidth) {
        line = candidate;
      } else {
        lines.push(line);
        line = word;
      }
    }
    if (line) lines.push(line);
    return lines;
  }
}

/** Fans live-only caption events out to viewers. */
export class CaptionRelay {
  #status = { state: "starting", updatedAt: new Date().toISOString() };
  #audio = { state: "waiting", timestamp: new Date().toISOString() };
  #sequence = 0;
  #formatter;
  #controlHandler;
  #translationEnabled = false;

  constructor(options = {}) {
    this.#formatter = new CaptionFormatter(options);
    if (options.translationEnabled !== undefined) {
      if (typeof options.translationEnabled !== "boolean") throw new Error("translationEnabled must be a boolean");
      this.#translationEnabled = options.translationEnabled;
    }
    this.wss = new WebSocketServer({ noServer: true });
    this.wss.on("connection", (socket) => {
      this.#send(socket, { type: "status", ...this.#status });
      this.#send(socket, { type: "audio", ...this.#audio });
      socket.on("message", (data) => this.#handleClientMessage(socket, data));
    });
  }

  handleUpgrade(request, socket, head) {
    this.wss.handleUpgrade(request, socket, head, (client) => {
      this.wss.emit("connection", client, request);
    });
  }

  setControlHandler(handler) {
    if (typeof handler !== "function") throw new Error("control handler must be a function");
    this.#controlHandler = handler;
  }

  setStatus(state, detail) {
    this.#status = { state, detail, updatedAt: new Date().toISOString() };
    this.broadcast({ type: "status", ...this.#status });
    if (state !== "listening") this.#resetCaption();
  }

  publish(type, text, metadata = {}) {
    if (metadata.language !== undefined) this.#formatter.setLanguage(metadata.language);
    const displayText = this.#formatter.format(type, text);
    if (displayText === undefined) return null;

    const event = {
      type: "caption",
      text: displayText,
      final: type === "final",
      sequence: ++this.#sequence,
      timestamp: new Date().toISOString(),
      ...this.#audioTiming(),
      ...metadata,
    };
    this.broadcast(event);
    return event;
  }

  setAudioState(state, metadata = {}) {
    const previousSession = this.#audio.sessionId;
    this.#audio = { state, timestamp: new Date().toISOString(), ...metadata };
    this.broadcast({ type: "audio", ...this.#audio });
    if (state !== "connected" || (previousSession && metadata.sessionId !== previousSession)) this.#resetCaption();
  }

  noteAudio(metadata = {}) {
    this.#audio = { ...this.#audio, ...metadata, updatedAt: new Date().toISOString() };
  }

  broadcast(message) {
    for (const socket of this.wss.clients) this.#send(socket, message);
  }

  snapshot() {
    return {
      status: this.#status,
      audio: this.#audio,
      sequence: this.#sequence,
      translationEnabled: this.#translationEnabled,
      lineWidth: this.#formatter.lineWidth,
      maxLines: this.#formatter.maxLines,
    };
  }

  close() {
    for (const socket of this.wss.clients) socket.terminate();
    return new Promise((resolve) => this.wss.close(resolve));
  }

  #handleClientMessage(socket, data) {
    try {
      const message = JSON.parse(data.toString());
      if (message.type === "reset") {
        this.#resetCaption();
        return;
      }
      if (message.type !== "configure") return;
      const hasLineWidth = Object.hasOwn(message, "lineWidth");
      const hasMaxLines = Object.hasOwn(message, "maxLines");
      const hasTranslation = Object.hasOwn(message, "translationEnabled");
      if (!hasLineWidth && !hasMaxLines && !hasTranslation) {
        throw new Error("configure requires a supported setting");
      }
      if (hasTranslation) {
        if (typeof message.translationEnabled !== "boolean") {
          throw new Error("translationEnabled must be a boolean");
        }
        if (!this.#controlHandler) throw new Error("translation control is unavailable");
        this.#controlHandler({ translationEnabled: message.translationEnabled });
        this.#translationEnabled = message.translationEnabled;
      }
      if (hasLineWidth || hasMaxLines) {
        this.#formatter.configure({
          lineWidth: hasLineWidth ? message.lineWidth : undefined,
          maxLines: hasMaxLines ? message.maxLines : undefined,
        });
      }
      this.#resetCaption();
    } catch (error) {
      socket.close(1008, error.message.slice(0, 123));
    }
  }

  #resetCaption() {
    const text = this.#formatter.reset();
    if (text === undefined) return;
    this.broadcast({
      type: "caption",
      text,
      sequence: ++this.#sequence,
      timestamp: new Date().toISOString(),
      ...this.#audioTiming(),
    });
  }

  #send(socket, message) {
    if (socket.readyState !== socket.OPEN) return;
    // A slow viewer must not turn the engine into a caption-history buffer.
    if (socket.bufferedAmount > 256 * 1024) return socket.terminate();
    socket.send(JSON.stringify(message));
  }

  #audioTiming() {
    const { sessionId, audioEndMediaTimeMs, droppedAudioMs } = this.#audio;
    return { sessionId, audioEndMediaTimeMs, droppedAudioMs };
  }
}
