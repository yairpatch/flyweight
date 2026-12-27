"""Updates for Flyweight Desktop, one click at a time.

The app looks for a newer release when it opens. What it can do about one
depends on how it was installed:

    installer   Windows, from Flyweight-Setup: download the new installer and
                run it. It waits for the app to close and opens it again.
    appimage    Linux: download the new AppImage and put it in the place of
                this one, then open it.
    pip         say which command to run. The Python environment is the user's.
    page        anything else, such as an AppImage in a folder that cannot be
                written to: open the release page.

A download is used only if it has the SHA-256 that GitHub lists for it. That
catches damage, not a hijacked GitHub account; nothing is code-signed yet.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

from . import gpu_setup, models

RELEASES_PAGE = "https://github.com/yairpatch/flyweight/releases/latest"
RELEASES_API = "https://api.github.com/repos/yairpatch/flyweight/releases/latest"
DOWNLOADS = "https://github.com/yairpatch/flyweight/releases/download/"
ASSETS = {"installer": "Flyweight-Setup-windows-x86_64.exe",
          "appimage": "Flyweight-linux-x86_64.AppImage"}
_VERSION = re.compile(r"\d+(\.\d+)*")
_SHA256 = re.compile(r"sha256:([0-9a-f]{64})")


def install_kind() -> str:
    """How this copy was installed: installer, appimage, pip or page."""
    if not getattr(sys, "frozen", False):
        return "pip"
    if os.name == "nt":
        # The uninstaller beside the program is what marks an installed copy.
        return "installer" if any(Path(sys.executable).parent.glob("unins*.exe")) else "page"
    if os.environ.get("APPIMAGE"):
        target = _appimage()
        if target.is_file() and os.access(target.parent, os.W_OK):
            return "appimage"
    return "page"


def _appimage() -> Path:
    return Path(os.environ["APPIMAGE"]).resolve()


def updates_dir() -> Path:
    return gpu_setup.data_dir() / "updates"


def _numbers(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            hasher.update(chunk)
    return hasher.hexdigest()


class Updater:
    """The newer release, if there is one, and how far along its update is."""

    def __init__(self, folder: Path | None = None) -> None:
        self.lock = threading.Lock()
        self.folder = folder
        self.kind = "page"
        self.version = ""
        self.url = ""
        self.state = "none"      # none, available, downloading, ready, restarting
        self.fraction = 0.0
        self.error = ""
        self._asset: dict[str, object] = {}
        self._relaunch: list[str] = []

    def check(self, current: str) -> None:
        """Look for a release newer than `current`. Silent on failure."""
        self._tidy(current)
        if not _VERSION.fullmatch(current):
            return
        try:
            request = urllib.request.Request(RELEASES_API, headers={
                "Accept": "application/vnd.github+json", "User-Agent": "flyweight-desktop"})
            with urllib.request.urlopen(request, timeout=10) as response:
                release = json.load(response)
        except (OSError, ValueError):
            return
        if isinstance(release, dict):
            self.offer(release, current, install_kind())

    def offer(self, release: dict, current: str, kind: str) -> None:
        version = str(release.get("tag_name", "")).lstrip("v")
        if not _VERSION.fullmatch(version) or _numbers(version) <= _numbers(current):
            return
        asset: dict[str, object] = {}
        if kind in ASSETS:
            asset = next((a for a in release.get("assets") or []
                          if isinstance(a, dict) and a.get("name") == ASSETS[kind]), {})
            if not asset:
                # A release is published some minutes before its installers are
                # built. There is nothing to update to until then.
                return
            if not _SHA256.fullmatch(str(asset.get("digest"))) or \
                    not str(asset.get("browser_download_url")).startswith(DOWNLOADS):
                kind = "page"
        with self.lock:
            if self.state in ("none", "available"):
                self.version, self.kind, self._asset = version, kind, asset
                self.url = str(release.get("html_url") or RELEASES_PAGE)
                self.state = "available"

    def snapshot(self) -> dict[str, object] | None:
        with self.lock:
            if self.state == "none":
                return None
            command = ""
            if self.kind == "pip":
                command = subprocess.list2cmdline(
                    [sys.executable, "-m", "pip", "install", "--upgrade", "flyweight-llm"])
            return {"version": self.version, "url": self.url, "kind": self.kind,
                    "state": self.state, "fraction": self.fraction, "error": self.error,
                    "command": command}

    # -- downloading -------------------------------------------------------------

    def download(self) -> dict[str, object]:
        """Fetch the new version in the background; `state` says when it is there."""
        with self.lock:
            if self.kind not in ASSETS or self.state != "available":
                return {"ok": False, "error": "There is no update to download."}
            self.state, self.fraction, self.error = "downloading", 0.0, ""
        threading.Thread(target=self._download, daemon=True).start()
        return {"ok": True}

    def _download(self) -> None:
        try:
            self._fetch()
        except (OSError, RuntimeError, ValueError) as error:
            with self.lock:
                self.state = "available"
                self.error = f"The update could not be downloaded: {error}"
        else:
            with self.lock:
                self.state, self.fraction = "ready", 1.0

    def _file(self) -> Path:
        return (self.folder or updates_dir()) / f"{self.version}-{ASSETS[self.kind]}"

    def _wanted(self) -> str:
        return str(self._asset["digest"]).removeprefix("sha256:")

    def _fetch(self) -> None:
        path = self._file()
        if path.is_file() and _digest(path) == self._wanted():
            return  # downloaded before, and never installed
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        size = int(str(self._asset.get("size") or 0))
        hasher, done = hashlib.sha256(), 0
        request = urllib.request.Request(str(self._asset["browser_download_url"]),
                                         headers={"User-Agent": "flyweight-desktop"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as file:
                while chunk := response.read(1 << 18):
                    file.write(chunk)
                    hasher.update(chunk)
                    done += len(chunk)
                    if size and done > size:
                        break  # not the file that was announced
                    with self.lock:
                        self.fraction = done / size if size else 0.0
            if hasher.hexdigest() != self._wanted():
                raise RuntimeError("it arrived damaged. Try again.")
            os.replace(part, path)
        finally:
            with contextlib.suppress(OSError):
                part.unlink(missing_ok=True)

    def _tidy(self, current: str) -> None:
        """Delete downloads that are no longer newer than this version."""
        folder = self.folder or updates_dir()
        for path in folder.glob("*") if folder.is_dir() else ():
            version = path.name.partition("-")[0]
            if path.suffix == ".part" or (
                    _VERSION.fullmatch(version) and _VERSION.fullmatch(current)
                    and _numbers(version) <= _numbers(current)):
                with contextlib.suppress(OSError):  # an installer may still be closing
                    path.unlink()

    # -- installing --------------------------------------------------------------

    def install(self) -> dict[str, object]:
        """Put the downloaded version in place, as far as that can be done while
        this one runs. If it works the app has to quit, then call `relaunch`."""
        with self.lock:
            if self.state != "ready":
                return {"ok": False, "error": "The update is not downloaded yet."}
            self.state = "restarting"
        try:
            path = self._file()
            if _digest(path) != self._wanted():
                raise RuntimeError("the downloaded file has changed. Download it again.")
            if self.kind == "installer":
                self._start_installer(path)
            else:
                self._replace_appimage(path)
        except (OSError, RuntimeError) as error:
            with self.lock:
                self.state = "available"
                self.error = f"The update could not be installed: {error}"
                return {"ok": False, "error": self.error}
        return {"ok": True}

    def _start_installer(self, path: Path) -> None:
        # Started before the app closes, so that one Windows refuses to run
        # is reported here, by an app that still works. It waits for this
        # process to end (UPDATEPID) and opens the new version when it is done.
        subprocess.Popen(
            [str(path), "/SILENT", "/SP-", "/NOCANCEL", "/NORESTART",
             f"/DIR={Path(sys.executable).parent}", f"/UPDATEPID={os.getpid()}",
             f"/LOG={path.parent / 'install.log'}"],
            cwd=path.parent, env=_fresh_environment(), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)

    def _replace_appimage(self, path: Path) -> None:
        # The running copy keeps the file it was started from; only the name
        # moves on to the new one.
        target = _appimage()
        fresh = target.with_name(f".{target.name}.update")
        try:
            shutil.copyfile(path, fresh)
            fresh.chmod(target.stat().st_mode | 0o700)
            os.replace(fresh, target)
        finally:
            with contextlib.suppress(OSError):
                fresh.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            path.unlink()
        self._relaunch = [str(target)]

    def relaunch(self) -> None:
        """The last thing the old version does. The new one needs its port: the
        page's saved chats belong to that address."""
        if self._relaunch:
            subprocess.Popen(self._relaunch, cwd=Path.home(), env=_fresh_environment(),
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)


def _fresh_environment() -> dict[str, str]:
    """The environment without what this app's bundle put in it."""
    return {**models.system_environment(), "PYINSTALLER_RESET_ENVIRONMENT": "1"}
