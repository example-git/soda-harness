#!/usr/bin/python3
import argparse
import base64
import json
import os
from pathlib import Path
import signal
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "aux/translatekit"
LANGUAGES = ("ja", "es", "fr", "ko")


def http_json(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.load(response)


def websocket(url):
    host_port, path = url.removeprefix("ws://").split("/", 1)
    host, port = host_port.split(":")
    connection = socket.create_connection((host, int(port)), timeout=10)
    key = base64.b64encode(secrets.token_bytes(16)).decode()
    connection.sendall((f"GET /{path} HTTP/1.1\r\nHost: {host_port}\r\nUpgrade: websocket\r\n"
                        f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                        "Sec-WebSocket-Version: 13\r\n\r\n").encode())
    if b" 101 " not in connection.recv(4096):
        raise ValueError("Chrome DevTools rejected the WebSocket connection")
    connection.settimeout(3600)
    return connection


def send_frame(connection, data):
    payload = data.encode()
    mask = secrets.token_bytes(4)
    size = len(payload)
    header = bytes([0x81, 0x80 | (size if size < 126 else 126)])
    if size >= 126:
        header += struct.pack(">H", size)
    connection.sendall(header + mask + bytes(value ^ mask[index % 4] for index, value in enumerate(payload)))


def read_exact(connection, size):
    output = bytearray()
    while len(output) < size:
        chunk = connection.recv(size - len(output))
        if not chunk:
            raise ValueError("Chrome DevTools closed the WebSocket")
        output.extend(chunk)
    return bytes(output)


def read_frame(connection):
    first, second = read_exact(connection, 2)
    size = second & 0x7f
    if size == 126:
        size = struct.unpack(">H", read_exact(connection, 2))[0]
    elif size == 127:
        size = struct.unpack(">Q", read_exact(connection, 8))[0]
    if second & 0x80:
        mask = read_exact(connection, 4)
        payload = bytes(value ^ mask[index % 4] for index, value in enumerate(read_exact(connection, size)))
    else:
        payload = read_exact(connection, size)
    if first & 0x0f == 8:
        raise ValueError("Chrome DevTools closed the WebSocket")
    return json.loads(payload)


def enable_runtime(connection):
    send_frame(connection, json.dumps({"id": 3, "method": "Runtime.enable"}))
    while read_frame(connection).get("id") != 3:
        pass


def navigate(connection, url):
    send_frame(connection, json.dumps({"id": 2, "method": "Page.navigate", "params": {"url": url}}))
    while True:
        response = read_frame(connection)
        if response.get("id") == 2:
            if "error" in response or response.get("result", {}).get("errorText"):
                raise ValueError(f"Chrome navigation failed: {response}")
            return


def evaluate(connection, expression):
    send_frame(connection, json.dumps({"id": 1, "method": "Runtime.evaluate", "params": {
        "expression": expression, "awaitPromise": True, "returnByValue": True, "userGesture": True}}))
    while True:
        response = read_frame(connection)
        if response.get("method") == "Runtime.consoleAPICalled":
            values = [argument.get("value", argument.get("description", ""))
                      for argument in response.get("params", {}).get("args", [])]
            print(*values, file=sys.stderr, flush=True)
            continue
        if response.get("id") == 1:
            if "error" in response:
                raise ValueError(f"Chrome DevTools evaluation failed: {response['error']}")
            result = response["result"]
            if "exceptionDetails" in result:
                raise ValueError(f"Chrome TranslateKit retrieval failed: {result['exceptionDetails']}")
            value = result["result"].get("value")
            if isinstance(value, dict) and value.get("error"):
                raise ValueError(f"Chrome TranslateKit retrieval failed: {value['error']}")
            return value


def stop_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def retrieve_with_chrome(chrome, profile):
    command = []
    if not os.environ.get("DISPLAY"):
        xvfb = shutil.which("xvfb-run")
        if not xvfb:
            raise ValueError("Chrome retrieval requires DISPLAY or xvfb-run")
        command = [xvfb, "-a"]
    page_path = profile.parent / "translatekit.html"
    page_path.write_text("<!doctype html><title>TranslateKit retrieval</title>", encoding="utf-8")
    page_url = page_path.as_uri()
    process = subprocess.Popen(command + [str(chrome), "--no-first-run",
        "--no-default-browser-check", "--disable-gpu", "--enable-features=TranslationAPI",
        "--enable-blink-features=TranslationAPI,TranslateService",
        "--enable-experimental-web-platform-features",
        "--remote-debugging-port=0",
        f"--user-data-dir={profile}", page_url], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True, start_new_session=True)
    try:
        active_port = profile / "DevToolsActivePort"
        deadline = time.monotonic() + 30
        while not active_port.is_file() and time.monotonic() < deadline:
            if process.poll() is not None:
                raise ValueError(process.stderr.read() or "Chrome exited before DevTools started")
            time.sleep(0.1)
        if not active_port.is_file():
            raise ValueError("Chrome did not start DevTools")
        port = active_port.read_text().splitlines()[0]
        targets = http_json(f"http://127.0.0.1:{port}/json/list")
        page = next((target for target in targets
                     if target["type"] == "page" and target.get("url", "").startswith(page_url)), None)
        if not page:
            raise ValueError("Chrome did not create a page target")
        connection = websocket(page["webSocketDebuggerUrl"])
        try:
            enable_runtime(connection)
            navigate(connection, page_url)
            deadline = time.monotonic() + 30
            state = None
            while time.monotonic() < deadline:
                state = json.loads(evaluate(connection,
                    "JSON.stringify({href: location.href, ready: document.readyState, secure: isSecureContext, translator: typeof Translator})"))
                if state["href"].startswith(page_url) and state["ready"] == "complete":
                    break
                time.sleep(0.1)
            if not state or not state["href"].startswith(page_url) or state["ready"] != "complete":
                raise ValueError(f"Chrome retrieval page did not finish loading: {state}")
            if not state["secure"] or state["translator"] != "function":
                raise ValueError(f"Chrome retrieval page does not expose Translator: {state}")
            for language in LANGUAGES:
                print(f"Checking Chrome TranslateKit en-{language}", file=sys.stderr, flush=True)
                result = evaluate(connection, f"""(async () => {{
                  const options = {{sourceLanguage: 'en', targetLanguage: {json.dumps(language)}}};
                  const availability = await Translator.availability(options);
                  console.log('TranslateKit availability', 'en-{language}', availability);
                  if (!['available', 'downloadable', 'downloading'].includes(availability))
                    throw new Error(`TranslateKit unavailable: ${{availability}}`);
                  await Translator.create({{
                    ...options,
                    monitor(monitor) {{
                      monitor.addEventListener('downloadprogress', event =>
                        console.log('TranslateKit progress', 'en-{language}', event.loaded));
                    }},
                  }});
                  console.log('TranslateKit complete', 'en-{language}');
                  return true;
                }})()""")
                if result is not True:
                    raise ValueError(f"Chrome did not confirm TranslateKit en-{language} retrieval")
        finally:
            connection.close()
    finally:
        stop_process_group(process)


def one(paths, description, file):
    candidates = sorted(path for path in paths if (path.is_file() if file else path.is_dir()) and not path.is_symlink())
    if len(candidates) != 1:
        raise ValueError(f"Chrome retrieval did not produce exactly one {description}")
    return candidates[0]


def install(chrome, output):
    if output.exists() and (output.is_symlink() or any(output.iterdir())):
        raise ValueError(f"TranslateKit output directory must be absent or empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="translatekit-chrome-", dir=output.parent) as temporary:
        profile = Path(temporary) / "profile"
        retrieve_with_chrome(chrome, profile)
        library = one(profile.glob("TranslateKit/lib/*/TranslateKitFiles/libtranslatekit.so"), "TranslateKit library", True)
        runtime = Path(temporary) / "runtime"
        runtime.mkdir()
        shutil.copyfile(library, runtime / "libtranslatekit.so")
        models = runtime / "models"
        models.mkdir()
        for language in LANGUAGES:
            package = one(profile.glob(f"TranslateKit/models/en_{language}/*"), f"English-{language} package", False)
            shutil.copytree(package, models / f"en_{language}", symlinks=False)
        (runtime / "translatekit.conf").write_text("version=1\nlibrary=libtranslatekit.so\n" + "".join(
            f"package=en,{language},models/en_{language}\n" for language in LANGUAGES), encoding="utf-8")
        if output.exists():
            output.rmdir()
        os.replace(runtime, output)


def main():
    parser = argparse.ArgumentParser(description="Retrieve TranslateKit through an isolated Chrome profile.")
    parser.add_argument("--chrome", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        install(args.chrome.resolve(strict=True), args.output.resolve())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
