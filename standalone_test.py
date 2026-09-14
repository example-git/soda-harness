import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


provider = load_module("translatekit_provider", ROOT / "aux/translatekit_provider.py")
launcher = load_module("launcher", ROOT / "run.py")
builder = load_module("builder", ROOT / "build.py")
translatekit_installer = load_module("translatekit_installer", ROOT / "aux/install_translatekit.py")
soda_installer = load_module("soda_installer", ROOT / "aux/install_chromeos_soda.py")


class StandaloneTests(unittest.TestCase):
    def test_build_reuses_existing_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "out/standalone"
            output.mkdir(parents=True)
            (output / "build.ninja").touch()
            with mock.patch.object(builder, "ROOT", root), \
                    mock.patch.object(sys, "argv", ["build.py"]), \
                    mock.patch.object(builder, "find_missing_dependencies", return_value=[]), \
                    mock.patch.object(subprocess, "run") as run:
                builder.main()
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][0], "ninja")

    def test_build_generates_missing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(builder, "ROOT", root), \
                    mock.patch.object(sys, "argv", ["build.py"]), \
                    mock.patch.object(builder, "find_missing_dependencies", return_value=[]), \
                    mock.patch.object(subprocess, "run") as run:
                builder.main()
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[0].args[0][1], "gen")
        self.assertEqual(run.call_args_list[1].args[0][0], "ninja")

    def test_build_regenerates_when_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "out/standalone"
            output.mkdir(parents=True)
            (output / "build.ninja").touch()
            with mock.patch.object(builder, "ROOT", root), \
                    mock.patch.object(sys, "argv", ["build.py", "--regenerate"]), \
                    mock.patch.object(builder, "find_missing_dependencies", return_value=[]), \
                    mock.patch.object(subprocess, "run") as run:
                builder.main()
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[0].args[0][1], "gen")
        self.assertEqual(run.call_args_list[1].args[0][0], "ninja")

    def test_build_rejects_api_key_without_regeneration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "out/standalone"
            output.mkdir(parents=True)
            (output / "build.ninja").touch()
            with mock.patch.object(builder, "ROOT", root), \
                    mock.patch.object(sys, "argv", [
                        "build.py", "--api-key-file=credential"]), \
                    mock.patch.object(builder, "find_missing_dependencies") as check, \
                    mock.patch.object(subprocess, "run") as run, \
                    mock.patch("sys.stderr"), \
                    self.assertRaises(SystemExit):
                builder.main()
        check.assert_not_called()
        run.assert_not_called()

    def test_build_reports_missing_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "out/standalone"
            output.mkdir(parents=True)
            (output / "build.ninja").touch()
            with mock.patch.object(builder, "ROOT", root), \
                    mock.patch.object(sys, "argv", ["build.py"]), \
                    mock.patch.object(builder, "find_missing_dependencies",
                                      return_value=["ninja executable"]), \
                    mock.patch.object(subprocess, "run") as run, \
                    mock.patch("sys.stderr") as stderr, \
                    self.assertRaises(SystemExit):
                builder.main()
        run.assert_not_called()
        self.assertIn("missing dependencies", "".join(
            call.args[0] for call in stderr.write.call_args_list))

    def test_dependency_check_provides_install_guidance(self):
        with mock.patch.object(builder.shutil, "which", return_value=None), \
                mock.patch.object(Path, "is_file", return_value=False), \
                mock.patch.object(builder.ctypes, "CDLL", side_effect=OSError):
            missing = builder.find_missing_dependencies(needs_generation=True)
        guidance = "\n".join(missing)
        self.assertIn("ninja-build", guidance)
        self.assertIn("pkg-config", guidance)
        self.assertIn("libglib2.0-0", guidance)
        self.assertIn("libcurl3-gnutls", guidance)
        self.assertIn("libffi8", guidance)
        self.assertIn("restore the complete extraction", guidance)

    def test_bundled_translation_paths(self):
        library, packages, roots = provider.parse_config(
            ROOT / "aux/translatekit/translatekit.conf")
        self.assertEqual(library, ROOT / "aux/translatekit/libtranslatekit.so")
        self.assertEqual(len(packages), 4)
        self.assertTrue(all(path.is_relative_to(ROOT / "aux/translatekit") for path in roots))

    def test_relocated_and_absolute_translation_paths(self):
        with tempfile.TemporaryDirectory(prefix="speech harness ") as directory:
            root = Path(directory)
            library = root / "libtranslatekit.so"
            library.touch()
            packages = ["ja", "es", "fr", "ko"]
            for language in packages:
                (root / language).mkdir()
            for absolute in (False, True):
                config = root / "translatekit.conf"
                config.write_text("version=1\nlibrary=" +
                                  str(library if absolute else library.name) + "\n" +
                                  "".join("package=en," + language + "," +
                                          str(root / language if absolute else language) + "\n"
                                          for language in packages))
                actual, _, roots = provider.parse_config(config)
                self.assertEqual(actual, library)
                self.assertEqual(roots, [root / language for language in packages])
            config.write_text(config.read_text().replace(str(library), "missing.so"))
            with self.assertRaises(ValueError):
                provider.parse_config(config)
            config.write_text(config.read_text().replace("missing.so", ""))
            with self.assertRaises(ValueError):
                provider.parse_config(config)
            link = root / "linked.so"
            link.symlink_to(library)
            config.write_text(config.read_text().replace("library=\n", "library=linked.so\n"))
            with self.assertRaises(ValueError):
                provider.parse_config(config)

    def test_translatekit_installer_collects_chrome_runtime(self):
        def retrieve(chrome, profile):
            library = profile / "TranslateKit/lib/current/TranslateKitFiles/libtranslatekit.so"
            library.parent.mkdir(parents=True)
            library.write_bytes(b"library")
            for language in ("ja", "es", "fr", "ko"):
                package = profile / f"TranslateKit/models/en_{language}/current"
                package.mkdir(parents=True)
                (package / "model").write_text(language)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "runtime"
            with mock.patch.object(translatekit_installer, "retrieve_with_chrome",
                                   side_effect=retrieve) as chrome_retrieval:
                translatekit_installer.install(Path("chrome"), output)
            chrome_retrieval.assert_called_once()
            self.assertEqual((output / "libtranslatekit.so").read_bytes(), b"library")
            self.assertEqual((output / "translatekit.conf").read_text(),
                             "version=1\nlibrary=libtranslatekit.so\n" + "".join(
                                 f"package=en,{language},models/en_{language}\n"
                                 for language in ("ja", "es", "fr", "ko")))
            for language in ("ja", "es", "fr", "ko"):
                self.assertEqual((output / f"models/en_{language}/model").read_text(),
                                 language)

    def test_chromeos_soda_installer_builds_patched_runtime(self):
        patch_from = b"original-sequence"
        patch_to = b"patched--sequence"
        library = b"prefix" + patch_from + b"suffix"
        patched = b"prefix" + patch_to + b"suffix"
        license_data = b"license"
        runtime_data = b"loader"
        model_files = {
            "en-US": {"metadata": b"english", "model": b"en"},
            "ja-JP": {"metadata": b"japanese", "model": b"ja"},
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime_source = root / "source"
            runtime_source.mkdir()
            (runtime_source / "ld-linux.so").write_bytes(runtime_data)
            model_specs = []
            for language, files in model_files.items():
                model_root = root / f"fixture-{language}"
                model_root.mkdir()
                for name, data in files.items():
                    (model_root / name).write_bytes(data)
                file_count, total_bytes, tree_sha256 = soda_installer.tree_details(model_root)
                model_specs.append({
                    "language": language,
                    "url": f"https://example.test/{language}.img",
                    "fileName": f"{language}.img",
                    "size": 1,
                    "sha256": "0" * 64,
                    "fileCount": file_count,
                    "totalBytes": total_bytes,
                    "metadataSha256": soda_installer.sha256_file(model_root / "metadata"),
                    "treeSha256": tree_sha256,
                })
            lock = {
                "schemaVersion": 2,
                "primaryLanguage": "en-US",
                "license": {
                    "size": len(license_data),
                    "sha256": hashlib.sha256(license_data).hexdigest(),
                },
                "library": {
                    "url": "https://example.test/library.img",
                    "fileName": "library.img",
                    "size": 1,
                    "sha256": "0" * 64,
                    "extractedSize": len(library),
                    "extractedSha256": hashlib.sha256(library).hexdigest(),
                    "patchFromHex": patch_from.hex(),
                    "patchToHex": patch_to.hex(),
                    "patchedSha256": hashlib.sha256(patched).hexdigest(),
                },
                "models": model_specs,
                "runtimeRequirements": {
                    "ld-linux.so": hashlib.sha256(runtime_data).hexdigest(),
                },
            }
            lock_path = root / "lock.json"
            lock_path.write_text(json.dumps(lock))

            def download(entry, destination):
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(entry["fileName"].encode())

            def extract(image, destination):
                if image.name == "library.img":
                    (destination / "root").mkdir(parents=True)
                    (destination / "root/libsoda.so").write_bytes(library)
                    (destination / "LICENSE").write_bytes(license_data)
                    return
                language = image.stem
                (destination / "root").mkdir(parents=True)
                for name, data in model_files[language].items():
                    (destination / "root" / name).write_bytes(data)

            output = root / "runtime"
            with mock.patch.object(soda_installer, "download", side_effect=download), \
                    mock.patch.object(soda_installer, "extract_image", side_effect=extract):
                soda_installer.install(lock_path, output, runtime_source)
            self.assertEqual((output / "libsoda.so").read_bytes(), patched)
            self.assertEqual((output / "ld-linux.so").read_bytes(), runtime_data)
            self.assertEqual((output / "SODAModels/model").read_bytes(), b"en")
            self.assertEqual((output / "SODAMultilangModels/ja-JP/model").read_bytes(), b"ja")
            soda_installer.verify_runtime(lock, output)

    def test_locked_chromeos_soda_patch_preserves_constructor_argument(self):
        lock = soda_installer.load_lock(ROOT / "aux/chromeos-soda.lock.json")
        patch_from = bytes.fromhex(lock["library"]["patchFromHex"])
        patch_to = bytes.fromhex(lock["library"]["patchToHex"])
        preserved = bytes.fromhex("4c8dbdc8feffff31f68843704c89ffe8")
        self.assertEqual(len(patch_from), len(patch_to))
        self.assertTrue(patch_from.endswith(preserved))
        self.assertTrue(patch_to.endswith(preserved))
        self.assertEqual(patch_to[:7], bytes.fromhex("b00190eb02b001"))

    def test_chromeos_soda_patch_rejects_multiple_source_sequences(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.so"
            output = root / "output.so"
            source.write_bytes(b"xx" + b"yy" + b"xx")
            spec = {
                "extractedSize": 6,
                "extractedSha256": soda_installer.sha256_file(source),
                "patchFromHex": b"xx".hex(),
                "patchToHex": b"zz".hex(),
                "patchedSha256": "0" * 64,
            }
            with self.assertRaisesRegex(ValueError, "exactly once"):
                soda_installer.patch_library(source, output, spec)
            self.assertFalse(output.exists())

    def test_chromeos_soda_verification_rejects_unpatched_library(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory)
            library = runtime / "libsoda.so"
            library.write_bytes(b"unpatched")
            lock = {
                "library": {
                    "extractedSize": len(b"unpatched"),
                    "patchedSha256": hashlib.sha256(b"patched").hexdigest(),
                },
                "license": {"size": 0, "sha256": hashlib.sha256(b"").hexdigest()},
                "runtimeRequirements": {},
                "models": [],
                "primaryLanguage": "en-US",
            }
            (runtime / "LICENSE.chromeos-soda").touch()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                soda_installer.verify_runtime(lock, runtime)

    def test_credential_generation(self):
        script = ROOT / "tools/speech_harness/embed_network_web_speech_api_key.py"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "key.h"
            command = [sys.executable, str(script), "--output=" + str(output)]
            subprocess.run(command, check=True, capture_output=True)
            self.assertIn('    "";', output.read_text())
            key = Path(directory) / "key"
            for value in (None, "", "bad key", "x" * 4097):
                if value is not None:
                    key.write_text(value)
                result = subprocess.run(command + ["--input=" + str(key)], capture_output=True)
                self.assertNotEqual(result.returncode, 0)
            key.write_text("test-credential\n")
            subprocess.run(command + ["--input=" + str(key)], check=True, capture_output=True)
            self.assertIn('    "test-credential";', output.read_text())
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)

    def test_launcher_preserves_explicit_options(self):
        arguments = ["run.py", "--backend=network-web-speech", "--pcm=input.pcm"]
        with mock.patch.object(sys, "argv", arguments), \
                mock.patch.object(Path, "is_file", return_value=True), \
                mock.patch.dict(os.environ, {"SPEECH_HARNESS_AMBERNET_LID_MODEL": ""}, clear=True), \
                mock.patch.object(os, "execve") as execute:
            launcher.main()
        executable, actual, environment = execute.call_args.args
        self.assertEqual(executable, ROOT / "out/standalone/soda_speech_harness")
        self.assertEqual(actual[1:], arguments[1:])
        self.assertEqual(environment["SPEECH_HARNESS_AMBERNET_LID_MODEL"], "")
        self.assertEqual(environment["SPEECH_HARNESS_AMBERNET_LID_LIBRARY"],
                         str(ROOT / "aux/lid/lib/libonnxruntime.so"))


if __name__ == "__main__":
    unittest.main()
