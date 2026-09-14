#!/usr/bin/env python3

import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent


def main():
    environment = os.environ.copy()
    environment.setdefault("SPEECH_HARNESS_AMBERNET_LID_LIBRARY",
                           str(ROOT / "aux/lid/lib/libonnxruntime.so"))
    environment.setdefault("SPEECH_HARNESS_AMBERNET_LID_MODEL",
                           str(ROOT / "aux/lid/model/ambernet.onnx"))
    executable = ROOT / "out/standalone/soda_speech_harness"
    if not executable.is_file():
        sys.exit("Build the runner first with: python3 " + str(ROOT / "build.py"))
    os.execve(executable, [str(executable), *sys.argv[1:]], environment)


if __name__ == "__main__":
    main()
