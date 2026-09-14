#!/usr/bin/python3
import ctypes
import mmap
import os
from pathlib import Path
import struct
import sys
import time

PROTOCOL_VERSION = 1
HELLO = 1
READY = 2
TRANSLATE = 3
CANCEL = 4
SUCCESS = 5
FAILURE = 6
SHUTDOWN = 7
UNSUPPORTED_LANGUAGE_PAIR = 0
PROVIDER_UNAVAILABLE = 1
TIMEOUT = 5
INTERNAL = 6
MAX_CONFIG_BYTES = 64 * 1024
MAX_MESSAGE_BYTES = 2 * 1024 * 1024
MAX_OUTPUT_BYTES = 1024 * 1024
SUPPORTED_SOURCES = {"ja", "es", "fr", "ko"}


class Language(ctypes.Structure):
    _fields_ = [("language_code", ctypes.c_char_p),
                ("language_code_size", ctypes.c_size_t)]


class InputText(ctypes.Structure):
    _fields_ = [("input_text", ctypes.c_char_p),
                ("input_text_size", ctypes.c_size_t)]


class OutputText(ctypes.Structure):
    _fields_ = [("buffer", ctypes.c_void_p),
                ("buffer_size", ctypes.c_size_t)]


class Version(ctypes.Structure):
    _fields_ = [("buffer", ctypes.c_void_p),
                ("buffer_size", ctypes.c_size_t)]


class PackageConfig(ctypes.Structure):
    _fields_ = [("package_config", ctypes.c_void_p),
                ("package_config_size", ctypes.c_size_t)]


FileExists = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_size_t,
                              ctypes.POINTER(ctypes.c_bool), ctypes.c_size_t)
OpenMap = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                           ctypes.c_size_t)
DeleteMap = ctypes.CFUNCTYPE(None, ctypes.c_size_t, ctypes.c_size_t)
MapData = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
MapLength = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t)
TranslateCallback = ctypes.CFUNCTYPE(None, OutputText, ctypes.c_size_t)


def parse_arguments(argv):
    if not argv or argv[0] != "--speech-harness-translator-v1":
        raise ValueError("TranslateKit provider requires --speech-harness-translator-v1.")
    config_arguments = [value[len("--config="):] for value in argv[1:]
                        if value.startswith("--config=")]
    if len(argv) != 2 or len(config_arguments) != 1 or not config_arguments[0]:
        raise ValueError("TranslateKit provider requires exactly one absolute --config path.")
    config_path = Path(config_arguments[0])
    if not config_path.is_absolute():
        raise ValueError("TranslateKit provider config path must be absolute.")
    return config_path


def parse_config(config_path):
    data = config_path.read_bytes()
    if not data or len(data) > MAX_CONFIG_BYTES or b"\0" in data:
        raise ValueError("TranslateKit provider config has an invalid size or encoding.")
    text = data.decode("utf-8", "strict")
    version = None
    library = None
    packages = []
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("version="):
            if version is not None:
                raise ValueError("TranslateKit provider config repeats version.")
            version = line[8:]
        elif line.startswith("library="):
            if library is not None:
                raise ValueError("TranslateKit provider config repeats library.")
            if not line[8:]:
                raise ValueError("TranslateKit library path must not be empty.")
            library = config_path.parent / line[8:]
        elif line.startswith("package="):
            values = line[8:].split(",")
            if len(values) != 3:
                raise ValueError("TranslateKit package config must contain two languages and one path.")
            if not values[2]:
                raise ValueError("TranslateKit package path must not be empty.")
            packages.append((values[0], values[1], config_path.parent / values[2]))
        else:
            raise ValueError("TranslateKit provider config contains an unknown setting.")
    if (version != "1" or library is None or not library.is_absolute() or
            not library.is_file() or library.is_symlink()):
        raise ValueError("TranslateKit provider config has an invalid version or library.")
    if len(packages) != 4:
        raise ValueError("TranslateKit provider requires exactly four locked language packages.")
    roots = []
    seen = set()
    expected = {("en", source) for source in SUPPORTED_SOURCES}
    for first, second, root in packages:
        if ((first, second) not in expected or (first, second) in seen or
                not root.is_absolute() or not root.is_dir() or root.is_symlink()):
            raise ValueError("TranslateKit provider package configuration is invalid.")
        resolved = root.resolve(strict=True)
        roots.append(resolved)
        seen.add((first, second))
    if seen != expected:
        raise ValueError("TranslateKit provider config does not include every required package.")
    return library.resolve(strict=True), packages, roots


def varint(value):
    output = bytearray()
    while value >= 0x80:
        output.append((value & 0x7f) | 0x80)
        value >>= 7
    output.append(value)
    return bytes(output)


def field(number, value):
    encoded = value.encode("utf-8")
    return varint((number << 3) | 2) + varint(len(encoded)) + encoded


def package_config(packages):
    output = bytearray()
    for index, (first, second, _root) in enumerate(packages):
        package = field(1, first) + field(2, second) + field(3, f"/{index}")
        output.extend(varint(10))
        output.extend(varint(len(package)))
        output.extend(package)
    return bytes(output)


def read_exact(stream, size):
    output = bytearray()
    while len(output) < size:
        chunk = stream.read(size - len(output))
        if not chunk:
            raise EOFError("TranslateKit provider input closed unexpectedly.")
        output.extend(chunk)
    return bytes(output)


def read_frame(stream, limit):
    header = stream.read(4)
    if not header:
        return None
    if len(header) != 4:
        header += read_exact(stream, 4 - len(header))
    size = struct.unpack(">I", header)[0]
    if size < 2 or size > limit:
        raise ValueError("TranslateKit provider frame length is invalid.")
    return read_exact(stream, size)


def send_frame(stream, payload, limit):
    if len(payload) < 2 or len(payload) > limit:
        raise ValueError("TranslateKit provider response exceeds its negotiated limit.")
    stream.write(struct.pack(">I", len(payload)))
    stream.write(payload)
    stream.flush()


def take_u8(payload, offset):
    if offset + 1 > len(payload):
        raise ValueError("TranslateKit provider request is truncated.")
    return payload[offset], offset + 1


def take_u32(payload, offset):
    if offset + 4 > len(payload):
        raise ValueError("TranslateKit provider request is truncated.")
    return struct.unpack_from(">I", payload, offset)[0], offset + 4


def take_u64(payload, offset):
    if offset + 8 > len(payload):
        raise ValueError("TranslateKit provider request is truncated.")
    return struct.unpack_from(">Q", payload, offset)[0], offset + 8


def take_string(payload, offset):
    size, offset = take_u32(payload, offset)
    if offset + size > len(payload):
        raise ValueError("TranslateKit provider request string is truncated.")
    value = payload[offset:offset + size].decode("utf-8", "strict")
    return value, offset + size


def language_base(value):
    if not value or len(value) > 64 or not value.isascii():
        return None
    parts = value.replace("_", "-").split("-")
    if not parts[0].isalpha() or not all(part.isalnum() for part in parts):
        return None
    return parts[0].lower()


def response_prefix(message_type, wire_id, request_id, attempt):
    return struct.pack(">BBQQI", PROTOCOL_VERSION, message_type,
                       wire_id, request_id, attempt)


def success_payload(wire_id, request_id, attempt, text):
    encoded = text.encode("utf-8")
    return (response_prefix(SUCCESS, wire_id, request_id, attempt) +
            struct.pack(">I", len(encoded)) + encoded)


def failure_payload(wire_id, request_id, attempt, code, diagnostic):
    encoded = diagnostic.encode("utf-8")[:4096]
    return (response_prefix(FAILURE, wire_id, request_id, attempt) +
            bytes((code, 0)) + struct.pack(">I", len(encoded)) + encoded)


class TranslateKitProvider:
    def __init__(self, library_path, packages, roots):
        self.roots = roots
        self.regions = {}
        self.next_region = 1
        self.translators = {}
        self.file_exists_callback = FileExists(self.file_exists)
        self.open_map_callback = OpenMap(self.open_map)
        self.delete_map_callback = DeleteMap(self.delete_map)
        self.map_data_callback = MapData(self.map_data)
        self.map_length_callback = MapLength(self.map_length)
        self.library = ctypes.CDLL(str(library_path), mode=os.RTLD_LAZY | os.RTLD_LOCAL)
        self.bind_symbols()
        self.check_version()
        self.library.InitializeStorageBackend(
            self.file_exists_callback, self.open_map_callback,
            self.delete_map_callback, self.map_data_callback,
            self.map_length_callback, 1)
        self.kit = self.library.CreateTranslateKit()
        if not self.kit:
            raise RuntimeError("CreateTranslateKit failed.")
        encoded_config = package_config(packages)
        config_buffer = ctypes.create_string_buffer(encoded_config, len(encoded_config))
        config = PackageConfig(ctypes.addressof(config_buffer), len(encoded_config))
        if not self.library.TranslateKitSetLanguagePackages(self.kit, config):
            self.close()
            raise RuntimeError("TranslateKitSetLanguagePackages failed.")

    def bind_symbols(self):
        required = [
            "GetTranslateKitVersion", "InitializeStorageBackend",
            "CreateTranslateKit", "DeleteTranslateKit",
            "TranslateKitSetLanguagePackages", "TranslateKitCreateTranslator",
            "DeleteTranslator", "TranslatorTranslate",
        ]
        for name in required:
            if not hasattr(self.library, name):
                raise RuntimeError(f"TranslateKit library is missing required symbol {name}.")
        self.library.GetTranslateKitVersion.argtypes = [ctypes.POINTER(Version)]
        self.library.GetTranslateKitVersion.restype = ctypes.c_bool
        self.library.InitializeStorageBackend.argtypes = [
            FileExists, OpenMap, DeleteMap, MapData, MapLength, ctypes.c_size_t]
        self.library.InitializeStorageBackend.restype = None
        self.library.CreateTranslateKit.argtypes = []
        self.library.CreateTranslateKit.restype = ctypes.c_size_t
        self.library.DeleteTranslateKit.argtypes = [ctypes.c_size_t]
        self.library.TranslateKitSetLanguagePackages.argtypes = [ctypes.c_size_t, PackageConfig]
        self.library.TranslateKitSetLanguagePackages.restype = ctypes.c_bool
        self.library.TranslateKitCreateTranslator.argtypes = [ctypes.c_size_t, Language, Language]
        self.library.TranslateKitCreateTranslator.restype = ctypes.c_size_t
        self.library.DeleteTranslator.argtypes = [ctypes.c_size_t]
        self.library.TranslatorTranslate.argtypes = [
            ctypes.c_size_t, InputText, TranslateCallback, ctypes.c_size_t]
        self.library.TranslatorTranslate.restype = ctypes.c_bool

    def check_version(self):
        buffer = ctypes.create_string_buffer(64)
        version = Version(ctypes.addressof(buffer), len(buffer))
        if not self.library.GetTranslateKitVersion(ctypes.byref(version)):
            raise RuntimeError("GetTranslateKitVersion failed.")
        value = buffer.raw.split(b"\0", 1)[0].decode("ascii", "strict")
        parts = value.split(".")
        if (len(parts) != 4 or not all(part.isdigit() for part in parts) or
                tuple(map(int, parts)) < (2025, 1, 10, 0)):
            raise RuntimeError(f"TranslateKit version is unsupported: {value}")

    def resolve_virtual(self, raw):
        try:
            value = raw.decode("utf-8", "strict")
        except UnicodeDecodeError:
            return None
        parts = value.split("/")
        if (len(parts) < 3 or parts[0] or not parts[1].isdigit() or
                any(not part or part in {".", ".."} for part in parts[2:])):
            return None
        index = int(parts[1])
        if index >= len(self.roots):
            return None
        root = self.roots[index]
        current = root
        for part in parts[2:]:
            current = current / part
            if current.is_symlink():
                return None
        try:
            resolved = current.resolve(strict=True)
            resolved.relative_to(root)
        except (FileNotFoundError, RuntimeError, ValueError):
            return None
        return resolved

    def file_exists(self, name, name_size, is_directory, _user_data):
        try:
            resolved = self.resolve_virtual(ctypes.string_at(name, name_size))
            if resolved is None:
                return False
            info = resolved.stat()
            if not (resolved.is_file() or resolved.is_dir()):
                return False
            is_directory[0] = resolved.is_dir()
            return True
        except Exception:
            return False

    def open_map(self, name, name_size, _user_data):
        try:
            resolved = self.resolve_virtual(ctypes.string_at(name, name_size))
            if resolved is None or not resolved.is_file():
                return 0
            flags = os.O_RDONLY | os.O_CLOEXEC
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            descriptor = os.open(resolved, flags)
            try:
                size = os.fstat(descriptor).st_size
                if size <= 0 or size > 2 * 1024 * 1024 * 1024:
                    return 0
                region = mmap.mmap(descriptor, 0, access=mmap.ACCESS_COPY)
            finally:
                os.close(descriptor)
            handle = self.next_region
            self.next_region += 1
            if not handle:
                return 0
            self.regions[handle] = region
            return handle
        except Exception:
            return 0

    def delete_map(self, handle, _user_data):
        region = self.regions.pop(handle, None)
        if region is not None:
            try:
                region.close()
            except Exception:
                pass

    def map_data(self, handle, _user_data):
        region = self.regions.get(handle)
        if region is None:
            return 0
        try:
            return ctypes.addressof(ctypes.c_char.from_buffer(region))
        except Exception:
            return 0

    def map_length(self, handle, _user_data):
        region = self.regions.get(handle)
        return len(region) if region is not None else 0

    def get_translator(self, source, target):
        key = (source, target)
        if key in self.translators:
            return self.translators[key]
        source_bytes = source.encode("ascii")
        target_bytes = target.encode("ascii")
        handle = self.library.TranslateKitCreateTranslator(
            self.kit, Language(source_bytes, len(source_bytes)),
            Language(target_bytes, len(target_bytes)))
        if not handle:
            return 0
        self.translators[key] = handle
        return handle

    def translate(self, source, target, text, max_output_bytes, budget_ns):
        handle = self.get_translator(source, target)
        if not handle:
            return None, PROVIDER_UNAVAILABLE, "TranslateKit could not create the requested translator."
        input_bytes = text.encode("utf-8")
        output = []

        @TranslateCallback
        def translated(result, _user_data):
            try:
                output.append(ctypes.string_at(result.buffer, result.buffer_size))
            except Exception:
                output.append(None)

        started = time.monotonic_ns()
        accepted = self.library.TranslatorTranslate(
            handle, InputText(input_bytes, len(input_bytes)), translated, 0)
        elapsed = time.monotonic_ns() - started
        if elapsed > budget_ns:
            return None, TIMEOUT, "TranslateKit exceeded the request deadline budget."
        if not accepted or len(output) != 1 or output[0] is None:
            return None, INTERNAL, "TranslateKit did not produce exactly one translation callback."
        if not output[0] or len(output[0]) > max_output_bytes:
            return None, INTERNAL, "TranslateKit output is empty or exceeds the request limit."
        try:
            result = output[0].decode("utf-8", "strict")
        except UnicodeDecodeError:
            return None, INTERNAL, "TranslateKit output is not valid UTF-8."
        return result, None, None

    def close(self):
        for handle in self.translators.values():
            self.library.DeleteTranslator(handle)
        self.translators.clear()
        if getattr(self, "kit", 0):
            self.library.DeleteTranslateKit(self.kit)
            self.kit = 0
        for handle in list(self.regions):
            self.delete_map(handle, 0)


def parse_translate(payload):
    offset = 2
    wire_id, offset = take_u64(payload, offset)
    request_id, offset = take_u64(payload, offset)
    attempt, offset = take_u32(payload, offset)
    is_final, offset = take_u8(payload, offset)
    budget_ns, offset = take_u64(payload, offset)
    max_output_bytes, offset = take_u32(payload, offset)
    source_language, offset = take_string(payload, offset)
    target_language, offset = take_string(payload, offset)
    source_text, offset = take_string(payload, offset)
    if (offset != len(payload) or not wire_id or not request_id or is_final > 1 or
            not budget_ns or not max_output_bytes or
            max_output_bytes > MAX_OUTPUT_BYTES or not source_text):
        raise ValueError("TranslateKit provider translate request is malformed.")
    return (wire_id, request_id, attempt, budget_ns, max_output_bytes,
            source_language, target_language, source_text)


def run(config_path):
    library_path, packages, roots = parse_config(config_path)
    provider = TranslateKitProvider(library_path, packages, roots)
    input_stream = sys.stdin.buffer
    output_stream = sys.stdout.buffer
    negotiated_limit = MAX_MESSAGE_BYTES
    try:
        hello = read_frame(input_stream, MAX_MESSAGE_BYTES)
        if hello is None or len(hello) != 6 or hello[0] != PROTOCOL_VERSION or hello[1] != HELLO:
            raise ValueError("TranslateKit provider expected a protocol hello.")
        parent_limit = struct.unpack_from(">I", hello, 2)[0]
        if not parent_limit:
            raise ValueError("TranslateKit provider hello limit is invalid.")
        negotiated_limit = min(parent_limit, MAX_MESSAGE_BYTES)
        send_frame(output_stream,
                   bytes((PROTOCOL_VERSION, READY)) + struct.pack(">I", negotiated_limit),
                   negotiated_limit)
        while True:
            payload = read_frame(input_stream, negotiated_limit)
            if payload is None:
                break
            if payload[0] != PROTOCOL_VERSION:
                raise ValueError("TranslateKit provider received an unsupported protocol version.")
            message_type = payload[1]
            if message_type == SHUTDOWN:
                if len(payload) != 2:
                    raise ValueError("TranslateKit provider shutdown frame is malformed.")
                break
            if message_type == CANCEL:
                if len(payload) != 22:
                    raise ValueError("TranslateKit provider cancellation is malformed.")
                continue
            if message_type != TRANSLATE:
                raise ValueError("TranslateKit provider received an unsupported request type.")
            (wire_id, request_id, attempt, budget_ns, max_output_bytes,
             source_language, target_language, source_text) = parse_translate(payload)
            source = language_base(source_language)
            target = language_base(target_language)
            if source not in SUPPORTED_SOURCES or target != "en":
                response = failure_payload(
                    wire_id, request_id, attempt, UNSUPPORTED_LANGUAGE_PAIR,
                    "TranslateKit provider supports Japanese, Spanish, French, and Korean to English only.")
            else:
                result, code, diagnostic = provider.translate(
                    source, target, source_text, max_output_bytes, budget_ns)
                response = (success_payload(wire_id, request_id, attempt, result)
                            if code is None else
                            failure_payload(wire_id, request_id, attempt, code, diagnostic))
            send_frame(output_stream, response, negotiated_limit)
    finally:
        provider.close()


def main():
    try:
        run(parse_arguments(sys.argv[1:]))
    except Exception as error:
        print(f"TranslateKit provider failed: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
