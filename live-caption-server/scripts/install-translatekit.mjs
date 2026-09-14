#!/usr/bin/env node
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import {
  chmod,
  cp,
  mkdir,
  mkdtemp,
  open,
  readFile,
  readdir,
  readlink,
  realpath,
  rm,
  stat,
  writeFile,
} from "node:fs/promises";
import os from "node:os";
import path from "node:path";

const option = (args, name, required = true) => {
  const prefix = `--${name}=`;
  const matches = args.filter((argument) => argument.startsWith(prefix));
  if (matches.length > 1) throw new Error(`--${name} may be specified only once.`);
  if (matches.length === 0) {
    if (required) throw new Error(`--${name} is required.`);
    return undefined;
  }
  const value = matches[0].slice(prefix.length);
  if (!value) throw new Error(`--${name} must not be empty.`);
  return path.resolve(value);
};

const sha256 = async (filePath) => {
  const hash = createHash("sha256");
  const file = await open(filePath, "r");
  try {
    for await (const chunk of file.createReadStream()) hash.update(chunk);
  } finally {
    await file.close();
  }
  return hash.digest("hex");
};

const verifyFile = async (filePath, expectedSize, expectedSha256) => {
  const fileStat = await stat(filePath);
  if (!fileStat.isFile() || fileStat.size !== expectedSize) {
    throw new Error(`${filePath} does not have the locked regular-file size.`);
  }
  if (await sha256(filePath) !== expectedSha256) {
    throw new Error(`${filePath} failed its locked SHA-256 check.`);
  }
};

const validateDownloadUrl = (value, componentId) => {
  const parsed = new URL(value);
  if (parsed.protocol !== "https:" || parsed.hostname !== "edgedl.me.gvt1.com" ||
      !parsed.pathname.startsWith("/edgedl/release2/chrome_component/") ||
      !parsed.pathname.includes(`/${componentId}_`) || parsed.search || parsed.hash) {
    throw new Error(`TranslateKit artifact URL is outside the locked component endpoint: ${value}`);
  }
};

const loadLock = async (lockPath) => {
  const lock = JSON.parse(await readFile(lockPath, "utf8"));
  const expectedKeys = ["en_ja", "en_es", "en_fr", "en_ko"];
  if (lock.schemaVersion !== 1 || !lock.library || !Array.isArray(lock.packages) ||
      lock.packages.length !== expectedKeys.length ||
      lock.library.componentId !== "lbimbicckdokpoicboneldipejkhjgdg" ||
      !/^\d+\.\d+\.\d+\.\d+$/.test(lock.library.version)) {
    throw new Error("TranslateKit lock metadata is invalid or unsupported.");
  }
  for (let index = 0; index < expectedKeys.length; ++index) {
    const pack = lock.packages[index];
    if (pack.key !== expectedKeys[index] || !Array.isArray(pack.languages) ||
        pack.languages.length !== 2 || pack.languages[0] !== "en" ||
        pack.languages[1] !== pack.key.slice(3) ||
        !Array.isArray(pack.requiredEntries) || pack.requiredEntries.length !== 3) {
      throw new Error(`TranslateKit package lock is invalid: ${pack?.key || index}`);
    }
    validateDownloadUrl(pack.url, pack.componentId);
  }
  return lock;
};

const downloadArtifact = async (artifact, destination) => {
  try {
    await verifyFile(destination, artifact.archiveSize, artifact.archiveSha256);
    return;
  } catch (error) {
    if (error?.code !== "ENOENT") throw error;
  }
  const response = await fetch(artifact.url, { redirect: "follow" });
  if (!response.ok || !response.body) {
    throw new Error(`TranslateKit artifact download failed with HTTP ${response.status}: ${artifact.url}`);
  }
  const finalUrl = new URL(response.url);
  if (finalUrl.protocol !== "https:" ||
      !["edgedl.me.gvt1.com", "dl.google.com"].includes(finalUrl.hostname)) {
    throw new Error(`TranslateKit artifact redirected to an unapproved endpoint: ${response.url}`);
  }
  const file = await open(destination, "wx", 0o600);
  const hash = createHash("sha256");
  let received = 0;
  try {
    for await (const chunk of response.body) {
      received += chunk.length;
      if (received > artifact.archiveSize) {
        throw new Error(`TranslateKit artifact exceeded its locked size: ${artifact.url}`);
      }
      hash.update(chunk);
      await file.write(chunk);
    }
  } finally {
    await file.close();
  }
  if (received !== artifact.archiveSize || hash.digest("hex") !== artifact.archiveSha256) {
    throw new Error(`TranslateKit artifact failed its locked size or SHA-256 check: ${artifact.url}`);
  }
};

const crxZipOffset = (bytes) => {
  if (bytes.length < 12 || bytes.subarray(0, 4).toString("ascii") !== "Cr24" ||
      bytes.readUInt32LE(4) !== 3) {
    throw new Error("TranslateKit archive is not a supported CRX3 file.");
  }
  const offset = 12 + bytes.readUInt32LE(8);
  if (offset >= bytes.length || bytes.subarray(offset, offset + 2).toString("binary") !== "PK") {
    throw new Error("TranslateKit CRX3 header does not precede a ZIP payload.");
  }
  return offset;
};

const runUnzip = (args) => {
  const result = spawnSync("unzip", args, { encoding: "utf8", maxBuffer: 4 * 1024 * 1024 });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`unzip exited with status ${result.status}: ${result.stderr}`);
  return result.stdout;
};

const normalizeTreePermissions = async (directory) => {
  await chmod(directory, 0o755);
  const entries = await readdir(directory, { withFileTypes: true });
  for (const entry of entries) {
    const entryPath = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      await normalizeTreePermissions(entryPath);
    } else if (entry.isFile()) {
      await chmod(entryPath, 0o644);
    } else {
      throw new Error(`TranslateKit payload contains an unsupported entry: ${entryPath}`);
    }
  }
};

const extractCrx = async (archive, destination, workRoot) => {
  const bytes = await readFile(archive);
  const zipPath = path.join(workRoot, `${path.basename(archive)}.zip`);
  await writeFile(zipPath, bytes.subarray(crxZipOffset(bytes)), { flag: "wx", mode: 0o600 });
  const entries = runUnzip(["-Z1", zipPath]).split("\n").filter(Boolean);
  const seen = new Set();
  for (const entry of entries) {
    const raw = entry.endsWith("/") ? entry.slice(0, -1) : entry;
    const normalized = path.posix.normalize(raw);
    if (!raw || entry.includes("\\") || normalized !== raw ||
        path.posix.isAbsolute(raw) || normalized === ".." ||
        normalized.startsWith("../") || seen.has(normalized)) {
      throw new Error(`TranslateKit archive contains an unsafe path: ${entry}`);
    }
    seen.add(normalized);
  }
  await mkdir(destination, { recursive: true });
  runUnzip(["-qq", zipPath, "-d", destination]);
  await normalizeTreePermissions(destination);
};

const treeInfo = async (root) => {
  const hash = createHash("sha256");
  let fileCount = 0;
  let totalBytes = 0;
  const visit = async (directory) => {
    const entries = await readdir(directory, { withFileTypes: true });
    entries.sort((left, right) => left.name < right.name ? -1 : left.name > right.name ? 1 : 0);
    for (const entry of entries) {
      const entryPath = path.join(directory, entry.name);
      const relative = path.relative(root, entryPath).split(path.sep).join("/");
      if (entry.isSymbolicLink()) {
        await readlink(entryPath);
        throw new Error(`TranslateKit payload contains a symbolic link: ${relative}`);
      }
      if (entry.isDirectory()) {
        const directoryStat = await stat(entryPath);
        if ((directoryStat.mode & 0o005) !== 0o005) {
          throw new Error(`TranslateKit payload directory is not publicly readable: ${relative}`);
        }
        hash.update(`D\0${relative}\n`);
        await visit(entryPath);
      } else if (entry.isFile()) {
        const fileStat = await stat(entryPath);
        if ((fileStat.mode & 0o004) !== 0o004) {
          throw new Error(`TranslateKit payload file is not publicly readable: ${relative}`);
        }
        const digest = await sha256(entryPath);
        ++fileCount;
        totalBytes += fileStat.size;
        hash.update(`F\0${relative}\0${fileStat.size}\0${digest}\n`);
      } else {
        throw new Error(`TranslateKit payload contains an unsupported entry: ${relative}`);
      }
    }
  };
  await visit(root);
  return { fileCount, totalBytes, treeSha256: hash.digest("hex") };
};

const verifyTree = async (root, expected) => {
  const rootStat = await stat(root);
  if (!rootStat.isDirectory() || (rootStat.mode & 0o005) !== 0o005) {
    throw new Error(`TranslateKit payload root is not publicly readable: ${root}`);
  }
  const actual = await treeInfo(root);
  if (actual.fileCount !== expected.fileCount ||
      actual.totalBytes !== expected.totalBytes ||
      actual.treeSha256 !== expected.treeSha256) {
    throw new Error(`TranslateKit payload tree failed verification: ${root}`);
  }
};

const configText = (runtimeRoot, lock) => [
  "version=1",
  `library=${path.join(runtimeRoot, "libtranslatekit.so")}`,
  ...lock.packages.map((pack) =>
    `package=${pack.languages[0]},${pack.languages[1]},${path.join(runtimeRoot, "models", pack.key)}`),
  "",
].join("\n");

const verifyRuntime = async (lock, runtimeRoot) => {
  await verifyFile(
    path.join(runtimeRoot, "libtranslatekit.so"),
    lock.library.librarySize,
    lock.library.librarySha256,
  );
  for (const pack of lock.packages) {
    const root = path.join(runtimeRoot, "models", pack.key);
    await verifyTree(root, pack);
    for (const entry of pack.requiredEntries) {
      const entryStat = await stat(path.join(root, entry));
      if (!entryStat.isDirectory()) {
        throw new Error(`TranslateKit package entry is not a directory: ${pack.key}/${entry}`);
      }
    }
  }
  const expectedConfig = configText(runtimeRoot, lock);
  if (await readFile(path.join(runtimeRoot, "translatekit.conf"), "utf8") !== expectedConfig) {
    throw new Error("TranslateKit provider configuration does not match the locked runtime.");
  }
  const resolved = await realpath(runtimeRoot);
  if (resolved !== runtimeRoot) {
    throw new Error("TranslateKit runtime root must be canonical during verification.");
  }
};

const install = async (lockPath, libraryArchive, outputRoot, runtimeRoot, cacheRoot) => {
  const lock = await loadLock(lockPath);
  await mkdir(outputRoot, { recursive: true });
  if ((await readdir(outputRoot)).length !== 0) {
    throw new Error("TranslateKit output directory must be empty.");
  }
  await verifyFile(libraryArchive, lock.library.archiveSize, lock.library.archiveSha256);
  const workRoot = await mkdtemp(path.join(os.tmpdir(), "translatekit-"));
  try {
    const libraryExtract = path.join(workRoot, "library");
    await extractCrx(libraryArchive, libraryExtract, workRoot);
    await verifyTree(libraryExtract, lock.library);
    await cp(
      path.join(libraryExtract, lock.library.relativeLibraryPath),
      path.join(outputRoot, "libtranslatekit.so"),
      { errorOnExist: true, force: false },
    );
    await mkdir(path.join(outputRoot, "models"));
    const artifactRoot = cacheRoot || workRoot;
    await mkdir(artifactRoot, { recursive: true });
    for (const pack of lock.packages) {
      const archive = path.join(artifactRoot, `${pack.key}.crx3`);
      await downloadArtifact(pack, archive);
      const extracted = path.join(workRoot, pack.key);
      await extractCrx(archive, extracted, workRoot);
      await verifyTree(extracted, pack);
      for (const entry of pack.requiredEntries) {
        const entryStat = await stat(path.join(extracted, entry));
        if (!entryStat.isDirectory()) {
          throw new Error(`TranslateKit package is missing required directory: ${pack.key}/${entry}`);
        }
      }
      await cp(extracted, path.join(outputRoot, "models", pack.key), {
        recursive: true,
        errorOnExist: true,
        force: false,
      });
    }
    await writeFile(path.join(outputRoot, "translatekit.conf"), configText(runtimeRoot, lock), {
      flag: "wx",
      mode: 0o644,
    });
    await cp(lockPath, path.join(outputRoot, "translatekit.lock.json"), {
      errorOnExist: true,
      force: false,
    });
  } finally {
    await rm(workRoot, { recursive: true, force: true });
  }
};

const main = async () => {
  const [command, ...args] = process.argv.slice(2);
  const validPrefixes = command === "install"
    ? ["--lock=", "--library-archive=", "--output=", "--runtime-root=", "--cache="]
    : ["--lock=", "--runtime="];
  if (!command || !["install", "verify"].includes(command) ||
      args.some((argument) => !validPrefixes.some((prefix) => argument.startsWith(prefix)))) {
    throw new Error("Usage: install-translatekit.mjs install --lock=FILE --library-archive=FILE --output=DIR --runtime-root=DIR [--cache=DIR], or verify --lock=FILE --runtime=DIR");
  }
  const lockPath = option(args, "lock");
  if (command === "install") {
    await install(
      lockPath,
      option(args, "library-archive"),
      option(args, "output"),
      option(args, "runtime-root"),
      option(args, "cache", false),
    );
  } else {
    await verifyRuntime(await loadLock(lockPath), option(args, "runtime"));
  }
};

await main();
