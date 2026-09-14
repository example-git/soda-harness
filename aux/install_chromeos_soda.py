#!/usr/bin/python3
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCK = ROOT / "aux/chromeos-soda.lock.json"
DEFAULT_OUTPUT = ROOT / "aux/runtime"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path, size=None, sha256=None):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Required regular file is missing: {path}")
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"File size mismatch for {path}")
    if sha256 is not None and sha256_file(path) != sha256:
        raise ValueError(f"SHA-256 mismatch for {path}")


def load_lock(path):
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("schemaVersion") != 2:
        raise ValueError("Unsupported ChromeOS SODA lock schema")
    required = ("license", "library", "models", "runtimeRequirements", "primaryLanguage")
    if any(key not in lock for key in required):
        raise ValueError("ChromeOS SODA lock is incomplete")
    entries = [lock["library"], *lock["models"]]
    for entry in entries:
        if not entry.get("url", "").startswith("https://"):
            raise ValueError("ChromeOS SODA lock contains a non-HTTPS URL")
        for key in ("fileName", "size", "sha256"):
            if key not in entry:
                raise ValueError(f"ChromeOS SODA lock entry is missing {key}")
    library_keys = ("extractedSize", "extractedSha256", "patchFromHex", "patchToHex", "patchedSha256")
    if any(key not in lock["library"] for key in library_keys):
        raise ValueError("ChromeOS SODA library lock is incomplete")
    languages = [model.get("language") for model in lock["models"]]
    if len(languages) != len(set(languages)) or lock["primaryLanguage"] not in languages:
        raise ValueError("ChromeOS SODA model languages are invalid")
    return lock


def download(entry, destination):
    if destination.exists():
        try:
            require_file(destination, entry["size"], entry["sha256"])
            return
        except ValueError:
            destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    temporary.unlink(missing_ok=True)
    try:
        with urllib.request.urlopen(entry["url"], timeout=60) as response, temporary.open("wb") as output:
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > entry["size"]:
                    raise ValueError(f"Download exceeded locked size for {entry['fileName']}")
                output.write(chunk)
        require_file(temporary, entry["size"], entry["sha256"])
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def extract_image(image, destination):
    unsquashfs = shutil.which("unsquashfs")
    if not unsquashfs:
        raise ValueError("ChromeOS SODA installation requires the unsquashfs executable")
    subprocess.run([unsquashfs, "-no-progress", "-d", str(destination), str(image)],
                   check=True, stdout=subprocess.DEVNULL)


def patch_library(source, destination, spec):
    require_file(source, spec["extractedSize"], spec["extractedSha256"])
    original = source.read_bytes()
    patch_from = bytes.fromhex(spec["patchFromHex"])
    patch_to = bytes.fromhex(spec["patchToHex"])
    if not patch_from or len(patch_from) != len(patch_to):
        raise ValueError("ChromeOS SODA patch sequences must be nonempty and equal length")
    if original.count(patch_from) != 1:
        raise ValueError("ChromeOS SODA patch source sequence did not occur exactly once")
    patched = original.replace(patch_from, patch_to, 1)
    destination.write_bytes(patched)
    require_file(destination, spec["extractedSize"], spec["patchedSha256"])


def tree_details(root):
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Required model directory is missing: {root}")
    digest = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError(f"Model tree contains a symlink: {path}")
        if path.is_dir():
            digest.update(f"D\0{relative}\n".encode())
        elif path.is_file():
            size = path.stat().st_size
            digest.update(f"F\0{relative}\0{size}\0{sha256_file(path)}\n".encode())
            file_count += 1
            total_bytes += size
        else:
            raise ValueError(f"Model tree contains an unsupported entry: {path}")
    return file_count, total_bytes, digest.hexdigest()


def verify_model(root, spec):
    require_file(root / "metadata", sha256=spec["metadataSha256"])
    actual = tree_details(root)
    expected = (spec["fileCount"], spec["totalBytes"], spec["treeSha256"])
    if actual != expected:
        raise ValueError(f"Model tree mismatch for {spec['language']}")


def model_destination(runtime, lock, language):
    if language == lock["primaryLanguage"]:
        return runtime / "SODAModels"
    return runtime / "SODAMultilangModels" / language


def verify_runtime(lock, runtime):
    library = lock["library"]
    require_file(runtime / "libsoda.so", library["extractedSize"], library["patchedSha256"])
    require_file(runtime / "LICENSE.chromeos-soda", lock["license"]["size"], lock["license"]["sha256"])
    for name, sha256 in lock["runtimeRequirements"].items():
        require_file(runtime / name, sha256=sha256)
    for model in lock["models"]:
        verify_model(model_destination(runtime, lock, model["language"]), model)


def copy_runtime_requirements(lock, source, destination):
    if not source.is_dir() or source.is_symlink():
        raise ValueError(f"Runtime source directory is missing: {source}")
    for name, sha256 in lock["runtimeRequirements"].items():
        source_file = source / name
        require_file(source_file, sha256=sha256)
        shutil.copyfile(source_file, destination / name)


def publish(runtime, output):
    backup = output.with_name(output.name + ".previous")
    if backup.exists() or backup.is_symlink():
        raise ValueError(f"Refusing to overwrite installer backup path: {backup}")
    if output.exists() and (not output.is_dir() or output.is_symlink()):
        raise ValueError(f"ChromeOS SODA output is not a regular directory: {output}")
    moved_existing = False
    try:
        if output.exists():
            os.replace(output, backup)
            moved_existing = True
        os.replace(runtime, output)
    except BaseException:
        if moved_existing and not output.exists():
            os.replace(backup, output)
        raise
    if moved_existing:
        shutil.rmtree(backup)


def install(lock_path, output, runtime_source, cache=None):
    lock = load_lock(lock_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chromeos-soda-", dir=output.parent) as temporary_name:
        temporary = Path(temporary_name)
        downloads = cache if cache is not None else temporary / "downloads"
        library_image = downloads / lock["library"]["fileName"]
        download(lock["library"], library_image)
        library_extract = temporary / "library"
        extract_image(library_image, library_extract)
        runtime = temporary / "runtime"
        runtime.mkdir()
        patch_library(library_extract / "root/libsoda.so", runtime / "libsoda.so", lock["library"])
        license_file = library_extract / "LICENSE"
        require_file(license_file, lock["license"]["size"], lock["license"]["sha256"])
        shutil.copyfile(license_file, runtime / "LICENSE.chromeos-soda")
        copy_runtime_requirements(lock, runtime_source, runtime)
        for index, model in enumerate(lock["models"]):
            image = downloads / model["fileName"]
            download(model, image)
            extracted = temporary / f"model-{index}"
            extract_image(image, extracted)
            source = extracted / "root"
            verify_model(source, model)
            destination = model_destination(runtime, lock, model["language"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, destination)
        shutil.copyfile(lock_path, runtime / "chromeos-soda.lock.json")
        verify_runtime(lock, runtime)
        publish(runtime, output)


def main():
    parser = argparse.ArgumentParser(description="Install the locked ChromeOS SODA runtime.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    install_parser = subparsers.add_parser("install")
    install_parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    install_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    install_parser.add_argument("--runtime-source", required=True, type=Path)
    install_parser.add_argument("--cache", type=Path)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    verify_parser.add_argument("--runtime", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        lock_path = args.lock.resolve(strict=True)
        if args.command == "install":
            install(lock_path, args.output.resolve(), args.runtime_source.resolve(strict=True),
                    args.cache.resolve() if args.cache else None)
        else:
            verify_runtime(load_lock(lock_path), args.runtime.resolve(strict=True))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
