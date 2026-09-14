#!/usr/bin/env python3
# Copyright 2026 The Chromium Authors
# Use of this source code is governed by a BSD-style license that can be
# found in the LICENSE file.

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed a machine-local Web Speech credential in a header.")
    parser.add_argument("--input")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def read_key(path: Path) -> str:
    key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError("The network Web Speech credential must not be empty.")
    if len(key) > 4096:
        raise ValueError("The network Web Speech credential exceeds its bound.")
    if any(ord(character) < 0x21 or ord(character) > 0x7e
           for character in key):
        raise ValueError(
            "The network Web Speech credential must contain printable ASCII.")
    return key


def main() -> None:
    args = parse_args()
    key = read_key(Path(args.input)) if args.input is not None else ""
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "#ifndef TOOLS_SPEECH_HARNESS_NETWORK_WEB_SPEECH_EMBEDDED_API_KEY_H_\n"
        "#define TOOLS_SPEECH_HARNESS_NETWORK_WEB_SPEECH_EMBEDDED_API_KEY_H_\n\n"
        "namespace speech_harness {\n\n"
        "inline constexpr char kEmbeddedNetworkWebSpeechApiKey[] =\n"
        f"    {json.dumps(key)};\n\n"
        "}  // namespace speech_harness\n\n"
        "#endif  // "
        "TOOLS_SPEECH_HARNESS_NETWORK_WEB_SPEECH_EMBEDDED_API_KEY_H_\n",
        encoding="utf-8")
    output.chmod(0o600)


if __name__ == "__main__":
    main()
