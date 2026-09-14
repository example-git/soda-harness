#!/usr/bin/env node
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import {
  chmod,
  copyFile,
  lstat,
  mkdir,
  mkdtemp,
  open,
  readFile,
  rename,
  rm,
} from "node:fs/promises";
import os from "node:os";
import path from "node:path";

const option = (args, name) => {
  const prefix = `--${name}=`;
  const matches = args.filter((argument) => argument.startsWith(prefix));
  if (matches.length !== 1) throw new Error(`--${name} is required exactly once.`);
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
  const metadata = await lstat(filePath);
  if (!metadata.isFile() || metadata.isSymbolicLink() || metadata.size !== expectedSize) {
    throw new Error(`${filePath} does not have the locked regular-file size.`);
  }
  if (await sha256(filePath) !== expectedSha256) {
    throw new Error(`${filePath} failed its locked SHA-256 check.`);
  }
};

const safeRelativePath = (value) => {
  const normalized = path.posix.normalize(value);
  return Boolean(value) && !value.includes("\\") && !path.posix.isAbsolute(value) &&
    normalized === value && value !== ".." && !value.startsWith("../");
};

const validateUrl = (value, hostname, pathname) => {
  const parsed = new URL(value);
  if (parsed.protocol !== "https:" || parsed.hostname !== hostname ||
      parsed.pathname !== pathname || parsed.search || parsed.hash) {
    throw new Error(`AmberNet artifact URL is outside its locked endpoint: ${value}`);
  }
};

const loadLock = async (lockPath) => {
  const lock = JSON.parse(await readFile(lockPath, "utf8"));
  if (lock.schemaVersion !== 1 || lock.runtime?.version !== "1.22.0" ||
      lock.runtime?.files?.length !== 2 ||
      lock.model?.repository !== "surogate/ambernet-langid" ||
      lock.model?.revision !== "3b7b3fbfcc51753745f1d9abd107c9530c391d5b" ||
      lock.model?.files?.length !== 2) {
    throw new Error("AmberNet LID lock metadata is invalid or unsupported.");
  }
  validateUrl(
    lock.runtime.url,
    "github.com",
    "/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-x64-1.22.0.tgz",
  );
  validateUrl(
    lock.model.files[0].url,
    "huggingface.co",
    "/surogate/ambernet-langid/resolve/3b7b3fbfcc51753745f1d9abd107c9530c391d5b/ambernet.onnx",
  );
  validateUrl(
    lock.model.files[1].url,
    "huggingface.co",
    "/surogate/ambernet-langid/raw/3b7b3fbfcc51753745f1d9abd107c9530c391d5b/README.md",
  );
  if (!safeRelativePath(lock.runtime.archiveFile) || lock.runtime.archiveFile.includes("/") ||
      !Number.isSafeInteger(lock.runtime.archiveSize) || lock.runtime.archiveSize <= 0 ||
      !/^[0-9a-f]{64}$/.test(lock.runtime.archiveSha256)) {
    throw new Error("AmberNet runtime archive lock is invalid.");
  }
  const targetPaths = new Set();
  for (const file of lock.runtime.files) {
    if (!safeRelativePath(file.archivePath) || !safeRelativePath(file.targetPath) ||
        targetPaths.has(file.targetPath) || !Number.isSafeInteger(file.size) ||
        file.size <= 0 || !/^[0-9a-f]{64}$/.test(file.sha256)) {
      throw new Error("AmberNet runtime payload lock is invalid.");
    }
    targetPaths.add(file.targetPath);
  }
  for (const file of lock.model.files) {
    if (!safeRelativePath(file.cacheFile) || file.cacheFile.includes("/") ||
        !safeRelativePath(file.targetPath) || targetPaths.has(file.targetPath) ||
        !Number.isSafeInteger(file.size) || file.size <= 0 ||
        !/^[0-9a-f]{64}$/.test(file.sha256)) {
      throw new Error("AmberNet model payload lock is invalid.");
    }
    targetPaths.add(file.targetPath);
  }
  return lock;
};

const downloadArtifact = async (artifact, destination) => {
  try {
    await verifyFile(destination, artifact.size, artifact.sha256);
    return;
  } catch (error) {
    if (error?.code !== "ENOENT") throw error;
  }
  const response = await fetch(artifact.url, { redirect: "follow" });
  if (!response.ok || !response.body) {
    throw new Error(`AmberNet artifact download failed with HTTP ${response.status}: ${artifact.url}`);
  }
  const finalUrl = new URL(response.url);
  const approvedHosts = [
    "github.com",
    "release-assets.githubusercontent.com",
    "huggingface.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
    "cdn-lfs.huggingface.co",
    "us.aws.cdn.hf.co",
  ];
  if (finalUrl.protocol !== "https:" || !approvedHosts.includes(finalUrl.hostname)) {
    throw new Error(`AmberNet artifact redirected to an unapproved endpoint: ${response.url}`);
  }
  const file = await open(destination, "wx", 0o600);
  const hash = createHash("sha256");
  let received = 0;
  try {
    for await (const chunk of response.body) {
      received += chunk.length;
      if (received > artifact.size) {
        throw new Error(`AmberNet artifact exceeded its locked size: ${artifact.url}`);
      }
      hash.update(chunk);
      await file.write(chunk);
    }
  } finally {
    await file.close();
  }
  if (received !== artifact.size || hash.digest("hex") !== artifact.sha256) {
    throw new Error(`AmberNet artifact failed its locked size or SHA-256 check: ${artifact.url}`);
  }
};

const runTar = (args) => {
  const result = spawnSync("tar", args, { encoding: "utf8", maxBuffer: 16 * 1024 * 1024 });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`tar exited with status ${result.status}: ${result.stderr}`);
  return result.stdout;
};

const validateArchive = (archivePath) => {
  const entries = runTar(["-tzf", archivePath]).split("\n").filter(Boolean);
  const seen = new Set();
  for (const entry of entries) {
    const value = entry.endsWith("/") ? entry.slice(0, -1) : entry;
    if (!safeRelativePath(value) || seen.has(value)) {
      throw new Error(`AmberNet runtime archive contains an unsafe path: ${entry}`);
    }
    seen.add(value);
  }
  return seen;
};

const verifyRuntime = async (lock, runtimeRoot) => {
  for (const file of [...lock.runtime.files, ...lock.model.files]) {
    await verifyFile(path.join(runtimeRoot, file.targetPath), file.size, file.sha256);
  }
};

const install = async (lock, output, cache) => {
  await mkdir(cache, { recursive: true });
  await mkdir(path.dirname(output), { recursive: true });
  const staging = await mkdtemp(path.join(path.dirname(output), ".ambernet-lid-"));
  const extraction = await mkdtemp(path.join(os.tmpdir(), "ambernet-lid-extract-"));
  try {
    const runtimeArchive = path.join(cache, lock.runtime.archiveFile);
    await downloadArtifact({
      url: lock.runtime.url,
      size: lock.runtime.archiveSize,
      sha256: lock.runtime.archiveSha256,
    }, runtimeArchive);
    const entries = validateArchive(runtimeArchive);
    for (const file of lock.runtime.files) {
      if (!entries.has(file.archivePath)) {
        throw new Error(`AmberNet runtime archive omits a locked path: ${file.archivePath}`);
      }
    }
    runTar([
      "-xzf",
      runtimeArchive,
      "-C",
      extraction,
      "--",
      ...lock.runtime.files.map((file) => file.archivePath),
    ]);
    for (const file of lock.runtime.files) {
      const source = path.join(extraction, file.archivePath);
      await verifyFile(source, file.size, file.sha256);
      const destination = path.join(staging, file.targetPath);
      await mkdir(path.dirname(destination), { recursive: true });
      await copyFile(source, destination);
      await chmod(destination, file.targetPath.startsWith("lib/") ? 0o755 : 0o644);
    }
    for (const file of lock.model.files) {
      const cached = path.join(cache, file.cacheFile);
      await downloadArtifact(file, cached);
      const destination = path.join(staging, file.targetPath);
      await mkdir(path.dirname(destination), { recursive: true });
      await copyFile(cached, destination);
      await chmod(destination, 0o644);
    }
    await verifyRuntime(lock, staging);
    await rename(staging, output);
  } finally {
    await rm(staging, { recursive: true, force: true });
    await rm(extraction, { recursive: true, force: true });
  }
};

const main = async () => {
  const [command, ...args] = process.argv.slice(2);
  if (!command || !["install", "verify"].includes(command)) {
    throw new Error("Expected install or verify command.");
  }
  const lockPath = option(args, "lock");
  const lock = await loadLock(lockPath);
  if (command === "verify") {
    await verifyRuntime(lock, option(args, "runtime"));
    return;
  }
  await install(lock, option(args, "output"), option(args, "cache"));
};

try {
  await main();
} catch (error) {
  process.stderr.write(`${error.message}\n`);
  process.exitCode = 1;
}
