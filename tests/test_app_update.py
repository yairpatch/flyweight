"""The desktop app's own updates: what is offered, fetched and put in place."""
from __future__ import annotations

import hashlib
import io
import os
import stat
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from flyweight import app_update, desktop

NEW = b"the new version" * 5000


def release(kind: str = "installer", version: str = "9.1.0", **changes: object) -> dict:
    name = app_update.ASSETS[kind]
    asset = {"name": name, "size": len(NEW),
             "digest": "sha256:" + hashlib.sha256(NEW).hexdigest(),
             "browser_download_url": f"{app_update.DOWNLOADS}v{version}/{name}", **changes}
    return {"tag_name": f"v{version}", "html_url": "https://example.test/notes", "assets": [asset]}


class UpdateTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.updater = app_update.Updater(self.root / "updates")

    def fetch(self, body: bytes | Exception = NEW) -> dict:
        """Press the button and wait for the download to end."""
        answer = {"side_effect": body} if isinstance(body, Exception) else \
            {"return_value": io.BytesIO(body)}
        with patch.object(app_update.urllib.request, "urlopen", **answer) as opened:
            self.assertEqual(self.updater.download(), {"ok": True})
            deadline = time.monotonic() + 10
            while self.updater.snapshot()["state"] == "downloading":  # type: ignore[index]
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.01)
        self.opened = opened.call_count
        return self.updater.snapshot()  # type: ignore[return-value]

    def test_only_a_newer_release_is_offered(self) -> None:
        for version in ("0.9.0", "9.0.0", "9.0", "junk", ""):
            self.updater.offer(release(version=version), "9.0.0", "installer")
            self.assertIsNone(self.updater.snapshot())
        self.updater.offer(release(version="9.0.10"), "9.0.9", "installer")
        self.assertEqual(self.updater.snapshot()["version"], "9.0.10")  # type: ignore[index]

    def test_a_release_without_its_installer_yet_is_not_offered(self) -> None:
        bare = {**release(), "assets": []}
        self.updater.offer(bare, "9.0.0", "installer")
        self.assertIsNone(self.updater.snapshot())
        self.updater.offer(bare, "9.0.0", "pip")
        found = self.updater.snapshot()
        assert found is not None
        self.assertIn("pip install --upgrade flyweight-llm", found["command"])
        self.assertFalse(self.updater.download()["ok"])

    def test_a_file_that_cannot_be_trusted_is_left_to_the_release_page(self) -> None:
        for changes in ({"digest": None}, {"digest": "md5:abc"},
                        {"browser_download_url": "https://example.test/Flyweight.exe"},
                        {"browser_download_url": "http://github.com/yairpatch/flyweight/x"}):
            with self.subTest(changes=changes):
                updater = app_update.Updater(self.root)
                updater.offer(release(**changes), "9.0.0", "installer")
                self.assertEqual(updater.snapshot()["kind"], "page")  # type: ignore[index]
                self.assertFalse(updater.download()["ok"])

    def test_a_good_download_is_kept_and_not_fetched_twice(self) -> None:
        self.assertFalse(self.updater.download()["ok"])
        self.updater.offer(release(), "9.0.0", "installer")
        self.assertFalse(self.updater.install()["ok"])
        self.assertEqual((self.fetch()["state"], self.opened), ("ready", 1))
        again = app_update.Updater(self.root / "updates")
        again.offer(release(), "9.0.0", "installer")
        self.updater = again
        self.assertEqual((self.fetch()["state"], self.opened), ("ready", 0))

    def test_a_bad_download_is_deleted_explained_and_can_be_retried(self) -> None:
        self.updater.offer(release(), "9.0.0", "installer")
        for body in (NEW[:-1], NEW + b"more", b"x" * len(NEW), urllib.error.URLError("offline")):
            found = self.fetch(body)
            self.assertEqual(found["state"], "available")
            self.assertIn("could not be downloaded", found["error"])
            self.assertEqual(list((self.root / "updates").iterdir()), [])
        found = self.fetch()
        self.assertEqual((found["state"], found["error"]), ("ready", ""))

    def test_a_file_changed_after_the_download_is_not_run(self) -> None:
        self.updater.offer(release(), "9.0.0", "installer")
        self.fetch()
        next((self.root / "updates").iterdir()).write_bytes(b"something else")
        with patch.object(app_update.subprocess, "Popen") as started:
            result = self.updater.install()
        started.assert_not_called()
        self.assertFalse(result["ok"])
        self.assertEqual(self.updater.snapshot()["state"], "available")  # type: ignore[index]

    def test_the_installer_is_told_whom_to_wait_for(self) -> None:
        self.updater.offer(release(), "9.0.0", "installer")
        self.fetch()
        with patch.object(app_update.subprocess, "Popen") as started:
            self.assertTrue(self.updater.install()["ok"])
        command = started.call_args.args[0]
        self.assertTrue(command[0].endswith(app_update.ASSETS["installer"]))
        self.assertIn("/SILENT", command)
        self.assertIn(f"/UPDATEPID={os.getpid()}", command)
        self.assertIn(f"/DIR={Path(sys.executable).parent}", command)
        script = Path(__file__).parents[1] / "packaging" / "windows" / "flyweight.iss"
        self.assertIn("{param:UPDATEPID|", script.read_text(encoding="utf-8"))
        self.updater.relaunch()  # the installer opens the new version, not we

    def test_an_installer_windows_refuses_leaves_the_app_running(self) -> None:
        controller = desktop.Controller(settings_path=self.root / "desktop.json")
        controller.updater = self.updater
        self.updater.offer(release(), "9.0.0", "installer")
        self.fetch()
        with patch.object(app_update.subprocess, "Popen", side_effect=OSError("blocked")):
            result = controller.install_update()
        self.assertFalse(controller.quit_requested.is_set())
        self.assertIn("blocked", str(result["error"]))
        with patch.object(app_update.subprocess, "Popen"):
            self.fetch()
            self.assertTrue(controller.install_update()["ok"])
        self.assertTrue(controller.quit_requested.is_set())

    def test_an_appimage_is_replaced_in_place_and_opened_last(self) -> None:
        target = self.root / "My Flyweight.AppImage"
        target.write_bytes(b"old")
        target.chmod(0o755)
        with patch.dict(os.environ, {"APPIMAGE": str(target)}), \
                patch.object(app_update.subprocess, "Popen") as started:
            self.updater.offer(release("appimage"), "9.0.0", "appimage")
            self.fetch()
            self.assertTrue(self.updater.install()["ok"])
            started.assert_not_called()
            self.assertEqual(target.read_bytes(), NEW)
            if os.name != "nt":
                self.assertTrue(target.stat().st_mode & stat.S_IXUSR)
            self.assertEqual(sorted(p.name for p in self.root.iterdir()), [target.name, "updates"])
            self.updater.relaunch()
        self.assertEqual(started.call_args.args[0], [str(target.resolve())])

    @unittest.skipIf(os.name == "nt", "AppImages are for Linux")
    def test_the_replaced_file_really_starts(self) -> None:
        target, proof = self.root / "Flyweight.AppImage", self.root / "proof"
        target.write_bytes(b"#!/bin/sh\nexit 1\n")
        target.chmod(0o755)
        script = f'#!/bin/sh\necho "$PYINSTALLER_RESET_ENVIRONMENT" > "{proof}"\n'.encode()
        with patch.dict(os.environ, {"APPIMAGE": str(target)}):
            self.updater.offer(release("appimage", size=len(script),
                                       digest="sha256:" + hashlib.sha256(script).hexdigest()),
                               "9.0.0", "appimage")
            self.assertEqual(self.fetch(script)["state"], "ready")
            self.assertTrue(self.updater.install()["ok"])
            self.updater.relaunch()
        deadline = time.monotonic() + 10
        while not (proof.is_file() and proof.read_text()):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.02)
        self.assertEqual(proof.read_text().strip(), "1")

    def test_an_appimage_that_cannot_be_replaced_stays(self) -> None:
        target = self.root / "Flyweight.AppImage"
        target.write_bytes(b"old")
        with patch.dict(os.environ, {"APPIMAGE": str(target)}):
            self.updater.offer(release("appimage"), "9.0.0", "appimage")
            self.fetch()
            with patch.object(app_update.os, "replace", side_effect=PermissionError("read-only")):
                self.assertFalse(self.updater.install()["ok"])
        self.assertEqual(target.read_bytes(), b"old")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), [target.name, "updates"])

    def test_how_this_copy_was_installed(self) -> None:
        self.assertEqual(app_update.install_kind(), "pip")
        program = self.root / "Flyweight.exe"
        with patch.object(sys, "frozen", True, create=True), \
                patch.object(sys, "executable", str(program)), \
                patch.dict(os.environ, {"APPIMAGE": ""}):
            self.assertEqual(app_update.install_kind(), "page")
            if os.name == "nt":
                (self.root / "unins000.exe").touch()
                self.assertEqual(app_update.install_kind(), "installer")
            else:
                program.touch()
                with patch.dict(os.environ, {"APPIMAGE": str(program)}):
                    self.assertEqual(app_update.install_kind(), "appimage")
                    with patch.object(app_update.os, "access", return_value=False):
                        self.assertEqual(app_update.install_kind(), "page")

    def test_downloads_that_are_no_longer_newer_are_cleaned_up(self) -> None:
        folder = self.root / "updates"
        folder.mkdir()
        for name in ("9.0.0-a.exe", "8.5.1-a.exe", "9.1.0-a.exe", "9.2.0-a.exe.part", "install.log"):
            (folder / name).touch()
        with patch.object(app_update.urllib.request, "urlopen", side_effect=OSError("offline")):
            self.updater.check("9.0.0")
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["9.1.0-a.exe", "install.log"])
        self.assertIsNone(self.updater.snapshot())


if __name__ == "__main__":
    unittest.main()
