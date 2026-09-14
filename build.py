#!/usr/bin/env python3

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent


def find_missing_dependencies(needs_generation):
    missing = []
    commands = [("ninja", "ninja-build")]
    if needs_generation:
        commands.append(("pkg-config", "pkg-config"))
    available_commands = {}
    for command, package in commands:
        path = shutil.which(command)
        available_commands[command] = path
        if path is None:
            missing.append(
                f"{command} executable (Debian/Ubuntu package: {package})")

    bundled_executables = [
        (ROOT / "third_party/llvm-build/Release+Asserts/bin/clang++",
         "bundled Clang compiler"),
        (ROOT / "third_party/llvm-build/Release+Asserts/bin/ld.lld",
         "bundled LLD linker"),
        (ROOT / "third_party/rust-toolchain/bin/rustc",
         "bundled Rust compiler"),
    ]
    if needs_generation:
        bundled_executables.append((ROOT / "buildtools/linux64/gn",
                                    "bundled GN executable"))
    for path, name in bundled_executables:
        if not path.is_file() or not os.access(path, os.X_OK):
            missing.append(f"{name} at {path}; restore the complete extraction")

    if needs_generation and available_commands.get("pkg-config") is not None:
        glib_modules = ["glib-2.0", "gmodule-2.0", "gobject-2.0", "gthread-2.0"]
        for module in glib_modules:
            result = subprocess.run(
                [available_commands["pkg-config"], "--exists", module],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if result.returncode != 0:
                missing.append(
                    f"{module} build metadata (Debian/Ubuntu package: libglib2.0-dev)")

    runtime_libraries = [
        ("libglib-2.0.so.0", "GLib 2 runtime", "libglib2.0-0"),
        ("libcurl-gnutls.so.4", "libcurl-gnutls runtime", "libcurl3-gnutls"),
        ("libffi.so.8", "libffi runtime", "libffi8"),
    ]
    for library, name, package in runtime_libraries:
        try:
            ctypes.CDLL(library)
        except OSError:
            missing.append(
                f"{name} ({library}; Debian/Ubuntu package: {package})")
    return missing


def main():
    parser = argparse.ArgumentParser(description="Build the extracted Linux x64 speech harness.")
    parser.add_argument("--output", default="out/standalone")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("targets", nargs="*", default=["soda_speech_harness_runner"])
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "out") or output == ROOT / "out":
        parser.error("--output must be a directory inside this extraction's out directory")
    needs_generation = args.regenerate or not (output / "build.ninja").is_file()
    if args.api_key_file is not None and not needs_generation:
        parser.error("--api-key-file requires --regenerate for an existing output")
    missing_dependencies = find_missing_dependencies(needs_generation)
    if missing_dependencies:
        parser.error("missing dependencies:\n  - " +
                     "\n  - ".join(missing_dependencies))
    gn_args = [
        'target_os="linux"',
        'target_cpu="x64"',
        'is_debug=true',
        'is_component_build=false',
        'enable_rust=true',
        'use_blink=false',
        'use_mold=false',
    ]
    key_path = ""
    if args.api_key_file is not None:
        key_path = str(args.api_key_file.resolve(strict=True))
    gn_args.append("speech_harness_network_api_key_file=" + json.dumps(key_path))
    if needs_generation:
        subprocess.run([
            str(ROOT / "buildtools/linux64/gn"), "gen", str(output),
            "--fail-on-unused-args", "--args=" + " ".join(gn_args),
        ], cwd=ROOT, check=True)
    subprocess.run(["ninja", "-C", str(output), "-j", str(args.jobs), *args.targets],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
