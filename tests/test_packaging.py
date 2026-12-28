"""What a wheel may carry, and what its Windows library may need to load."""

from __future__ import annotations

import importlib.util
import os
import sys
import zipfile
from pathlib import Path

import pytest

from flyweight import native_build

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_wheel", ROOT / "tools" / "check_wheel.py")
assert spec is not None and spec.loader is not None
check_wheel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_wheel)


desktop_spec = importlib.util.spec_from_file_location(
    "build_desktop", ROOT / "tools" / "build_desktop.py")
assert desktop_spec is not None and desktop_spec.loader is not None
build_desktop = importlib.util.module_from_spec(desktop_spec)
desktop_spec.loader.exec_module(build_desktop)


def _wheel(directory: Path, *files: str) -> Path:
    path = directory / "flyweight_llm-1.2.3-py3-none-linux_x86_64.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name in ("flyweight/__init__.py", "flyweight_llm-1.2.3.dist-info/METADATA", *files):
            archive.writestr(name, b"")
    return path


def test_a_wheel_with_one_library_passes(tmp_path: Path) -> None:
    assert check_wheel.problems(_wheel(
        tmp_path, "flyweight/_native/", "flyweight/_native/flyweight_v2.so")) == []


@pytest.mark.parametrize("files, expected", [
    ((), "expected one flyweight_v2 library"),
    (("flyweight/_native/flyweight_v2.so", "flyweight/_native/flyweight_v2.dylib"),
     "expected one flyweight_v2 library"),
    (("flyweight/_native/flyweight_v2.so", "flyweight/_native/vcomp140.dll"),
     "unexpected files in _native"),
    (("flyweight/_native/flyweight_v2.so", "oldname/__init__.py"),
     "unexpected top-level entries"),
])
def test_what_does_not_belong_is_named(tmp_path: Path, files: tuple[str, ...],
                                       expected: str) -> None:
    assert any(expected in p for p in check_wheel.problems(_wheel(tmp_path, *files)))


@pytest.mark.skipif(sys.platform != "win32", reason="reads a PE import table")
def test_the_library_loads_on_a_pc_without_visual_studio() -> None:
    library = native_build.default_output() / f"{native_build.LIBRARY_STEM}.dll"
    beside = {path.name.lower() for path in library.parent.iterdir()}
    imports = check_wheel.imported_dlls(library.read_bytes())
    assert "KERNEL32.dll" in imports
    assert check_wheel.unavailable_dlls(library.read_bytes(), beside) == []


def test_the_openmp_runtime_is_installed_beside_the_library(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "redist" / "x64" / "Microsoft.VC143.OpenMP" / native_build.OPENMP_DLL
    source.parent.mkdir(parents=True)
    source.write_bytes(b"new")
    output = tmp_path / "_native"
    output.mkdir()
    installed = output / native_build.OPENMP_DLL

    native_build._install_openmp(output, {})
    assert not installed.exists()
    assert native_build.OPENMP_DLL in capsys.readouterr().out

    environment = {"VCToolsRedistDir": f"{tmp_path / 'redist'}{os.sep}"}
    native_build._install_openmp(output, environment)
    assert installed.read_bytes() == b"new"

    # An unchanged copy is left alone: a running server may hold it open.
    before = installed.stat().st_mtime_ns
    native_build._install_openmp(output, environment)
    assert installed.stat().st_mtime_ns == before


@pytest.mark.parametrize("absent", ["PIL", "numpy"])
def test_the_desktop_app_is_not_built_without_picture_support(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absent: str) -> None:
    monkeypatch.setattr(build_desktop.importlib.util, "find_spec",
                        lambda name: None if name == absent else object())
    monkeypatch.setattr(build_desktop.subprocess, "run",
                        lambda *a, **k: pytest.fail("the build went ahead"))
    with pytest.raises(SystemExit, match=absent):
        build_desktop.bundle(tmp_path, tmp_path / "dist", tmp_path / "work")
