#!/usr/bin/env python3
"""Check a built wheel: what is in it, and what its library needs to load.

    python tools/check_wheel.py dist/*.whl

The Windows wheels published up to 0.50.0 imported libomp140.x86_64.dll and
MSVCP140.dll. Build machines have both, because Visual Studio installs them, so
the wheel worked everywhere it was tested and failed to load on a PC without
Visual Studio. The import table says so without needing such a PC.
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
import zipfile
from pathlib import Path

LIBRARY_SUFFIXES = (".so", ".dll", ".dylib")
# DLLs shipped beside the library because Windows does not have them.
BUNDLED = {"vcomp140.dll"}
# What every supported Windows (10 and later) provides. The api-ms-win-crt-*
# names are the Universal CRT, part of the system since Windows 10.
SYSTEM = re.compile(r"(kernel32|advapi32|user32|bcrypt|ole32|shell32|ws2_32|ntdll"
                    r"|api-ms-win-[a-z0-9-]+)\.dll")


def imported_dlls(image: bytes) -> list[str]:
    """The DLL names in a PE image's import table, delay-loaded ones included."""
    header = struct.unpack_from("<I", image, 0x3C)[0]
    if image[:2] != b"MZ" or image[header:header + 4] != b"PE\0\0":
        raise ValueError("not a PE image")
    sections, optional_size = struct.unpack_from("<H12xH", image, header + 6)
    optional = header + 24
    if struct.unpack_from("<H", image, optional)[0] != 0x20B:
        raise ValueError("not a 64-bit image")
    table = [struct.unpack_from("<IIII", image, optional + optional_size + 40 * i + 8)
             for i in range(sections)]

    def offset(address: int) -> int:
        for virtual_size, virtual, raw_size, raw in table:
            if virtual <= address < virtual + max(virtual_size, raw_size):
                return address - virtual + raw
        raise ValueError(f"address {address:#x} is in no section")

    names: list[str] = []
    # Data directory 1 is the import table, 13 the delay-load one; the second
    # number is the entry size and the third where the name's address sits.
    for directory, size, name_field in ((1, 20, 12), (13, 32, 4)):
        start = struct.unpack_from("<I", image, optional + 112 + 8 * directory)[0]
        if not start:
            continue
        entry = offset(start)
        while address := struct.unpack_from("<I", image, entry + name_field)[0]:
            at = offset(address)
            names.append(image[at:image.index(b"\0", at)].decode("ascii"))
            entry += size
    return names


def unavailable_dlls(image: bytes, beside: set[str]) -> list[str]:
    """Imports that neither Windows nor a file beside the library provides."""
    return [name for name in imported_dlls(image)
            if not SYSTEM.fullmatch(name.lower()) and name.lower() not in beside]


def problems(wheel: Path) -> list[str]:
    found: list[str] = []
    if "none-any" in wheel.name:
        found.append("tagged none-any, but it carries a compiled library")
    version = wheel.name.split("-")[1]
    with zipfile.ZipFile(wheel) as archive:
        # auditwheel writes entries for the directories themselves.
        names = [name for name in archive.namelist() if not name.endswith("/")]
        native = [name for name in names if name.startswith("flyweight/_native/")]
        runtime = [name for name in native
                   if Path(name).stem == "flyweight_v2" and name.endswith(LIBRARY_SUFFIXES)]
        if len(runtime) != 1:
            found.append(f"expected one flyweight_v2 library, found {runtime}")
        windows = any(name.endswith(".dll") for name in runtime)
        # Contract tests and benchmarks belong in the build tree, and a library
        # from another platform would be dead weight.
        allowed = {Path(name).name for name in runtime} | {".gitkeep"}
        if windows:
            allowed |= BUNDLED
        strays = [name for name in native if Path(name).name not in allowed]
        if strays:
            found.append(f"unexpected files in _native: {strays}")
        # A reused build/lib from before a rename once packed a second, stale
        # package beside the real one. auditwheel's vendored libraries go in
        # flyweight_llm.libs.
        packages = {name.split("/")[0] for name in names}
        expected = {"flyweight", "flyweight_llm.libs", f"flyweight_llm-{version}.dist-info"}
        if packages - expected:
            found.append(f"unexpected top-level entries: {sorted(packages - expected)}")
        if windows:
            beside = {Path(name).name.lower() for name in native}
            for name in native:
                if name.endswith(".dll"):
                    missing = unavailable_dlls(archive.read(name), beside)
                    if missing:
                        found.append(f"{name} needs {', '.join(missing)}, which Windows does "
                                     "not have and the wheel does not carry")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wheels", nargs="+", type=Path)
    failed = False
    for wheel in parser.parse_args().wheels:
        found = problems(wheel)
        print(f"{wheel.name}: {'ok' if not found else 'FAILED'}")
        for problem in found:
            print(f"  {problem}")
        failed = failed or bool(found)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
