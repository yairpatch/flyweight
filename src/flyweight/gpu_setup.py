"""Make an NVIDIA GPU usable without installing the CUDA toolkit.

The runtime needs three things from CUDA besides the driver: NVRTC (the
runtime compiler, a shared library), the CUDA headers (`cuda_fp16.h` and
friends) and CCCL's headers. NVIDIA publishes all three as redistributable
wheels on PyPI. This module downloads the ones that match the installed
driver and the GPU, unpacks them into a private folder laid out like a
toolkit (`bin`/`lib64`, `include`, `include/cccl`), and hands the engine an
environment that points `CUDA_PATH` at it -- the variable the runtime already
reads. Nothing outside that folder is touched, and deleting it undoes it.

CUDA 13 dropped Maxwell, Pascal and Volta, so a driver that reports CUDA 13
is not enough: a card below compute capability 7.5 still needs the CUDA 12
wheels, which that driver can run.

Only the driver itself cannot come from here; when it is missing the status
says so and links to NVIDIA's download page.
"""
from __future__ import annotations

import ctypes
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

DRIVER_DOWNLOAD_URL = "https://www.nvidia.com/en-us/drivers/"
PYPI_JSON = "https://pypi.org/pypi/{name}/json"

# The wheels for each CUDA major. A driver runs any NVRTC of its own major
# (the runtime falls back to a cubin when NVRTC is newer than the driver).
PACKAGES = {
    12: ("nvidia-cuda-nvrtc-cu12", "nvidia-cuda-runtime-cu12", "nvidia-cuda-cccl-cu12"),
    13: ("nvidia-cuda-nvrtc", "nvidia-cuda-runtime", "nvidia-cuda-cccl"),
}
MARKER = "flyweight-cuda.json"
# CUDA 13 NVRTC's oldest target is Turing. Older cards still run on the 580
# driver, but only with a CUDA 12 compiler.
MIN_CUDA13_ARCH = 75
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76


def data_dir() -> Path:
    """Per-user data (large, machine-local): %LOCALAPPDATA% or XDG_DATA_HOME."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Flyweight"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "flyweight"


def cuda_dir(major: int) -> Path:
    return data_dir() / f"cuda-{major}"


# -- what this machine has ------------------------------------------------------


def _cuda_driver() -> ctypes.CDLL | None:
    """The NVIDIA driver library, or None when it is not installed."""
    names = ["nvcuda.dll"] if os.name == "nt" else ["libcuda.so.1", "libcuda.so"]
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def driver_cuda_version() -> int | None:
    """The CUDA version the NVIDIA driver supports (e.g. 12040), or None."""
    library = _cuda_driver()
    if library is None:
        return None
    version = ctypes.c_int(0)
    try:
        if library.cuDriverGetVersion(ctypes.byref(version)) == 0 and version.value > 0:
            return version.value
    except AttributeError:
        return None
    return None


def nvidia_compute_capabilities() -> list[tuple[int, int]]:
    """Compute capability of each NVIDIA GPU the driver can open."""
    library = _cuda_driver()
    if library is None:
        return []
    try:
        if library.cuInit(0) != 0:
            return []
        count = ctypes.c_int(0)
        if library.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value <= 0:
            return []
        found: list[tuple[int, int]] = []
        for index in range(count.value):
            major = ctypes.c_int(0)
            minor = ctypes.c_int(0)
            if library.cuDeviceGetAttribute(
                    ctypes.byref(major),
                    _CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, index) != 0:
                continue
            if library.cuDeviceGetAttribute(
                    ctypes.byref(minor),
                    _CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, index) != 0:
                continue
            found.append((major.value, minor.value))
        return found
    except AttributeError:
        return []


def min_compute_arch() -> int | None:
    """Lowest `major * 10 + minor` among the driver's NVIDIA GPUs, or None."""
    capabilities = nvidia_compute_capabilities()
    if not capabilities:
        return None
    return min(major * 10 + minor for major, minor in capabilities)


def needs_cuda12() -> bool:
    """True when a GPU is older than Turing and CUDA 13 cannot compile for it."""
    arch = min_compute_arch()
    return arch is not None and arch < MIN_CUDA13_ARCH


def nvidia_gpu_names() -> list[str]:
    """NVIDIA display adapters the OS sees, driver or not."""
    names: list[str] = []
    if os.name == "nt":
        import subprocess

        try:
            output = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command",
                 "(Get-CimInstance Win32_VideoController).Name"],
                capture_output=True, text=True, timeout=20,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return names
        return [line.strip() for line in output.splitlines() if "nvidia" in line.lower()]
    devices = Path("/sys/bus/pci/devices")
    try:
        for device in devices.iterdir():
            try:
                vendor = (device / "vendor").read_text().strip()
                klass = (device / "class").read_text().strip()
            except OSError:
                continue
            if vendor == "0x10de" and klass.startswith("0x03"):
                names.append("NVIDIA GPU")
    except OSError:
        pass
    return names


def _toolkit_roots() -> list[Path]:
    roots = [os.environ.get("CUDA_PATH"), os.environ.get("CUDA_HOME")]
    if os.name != "nt":
        roots += ["/opt/cuda", "/usr/local/cuda"]
    return [Path(root) for root in roots if root]


def toolkit_major(root: Path | str) -> int | None:
    """CUDA major of a toolkit folder, from version.json or its NVRTC soname."""
    path = Path(root)
    version_file = path / "version.json"
    if version_file.is_file():
        try:
            payload = json.loads(version_file.read_text(encoding="utf-8"))
            version = str(payload.get("cuda", {}).get("version", ""))
            if version[:2].isdigit():
                return int(version.split(".", 1)[0])
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    lib_dir = path / ("bin" if os.name == "nt" else "lib64")
    if os.name == "nt":
        if any(lib_dir.glob("nvrtc64_13*.dll")):
            return 13
        if any(lib_dir.glob("nvrtc64_12*.dll")):
            return 12
    else:
        if (lib_dir / "libnvrtc.so.13").exists() or any(lib_dir.glob("libnvrtc.so.13*")):
            return 13
        if (lib_dir / "libnvrtc.so.12").exists() or any(lib_dir.glob("libnvrtc.so.12*")):
            return 12
    marker = path / MARKER
    if marker.is_file():
        try:
            major = json.loads(marker.read_text(encoding="utf-8")).get("major")
            if isinstance(major, int):
                return major
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    return None


def _nvrtc_library(root: Path | None = None) -> ctypes.CDLL | None:
    """Load NVRTC from `root`, or from the process search path when root is None."""
    candidates: list[str] = []
    if root is not None:
        if os.name == "nt":
            folder = root / "bin"
            candidates += [str(path) for path in sorted(folder.glob("nvrtc64_*.dll"), reverse=True)]
            candidates += [str(path) for path in sorted((folder / "x64").glob("nvrtc64_*.dll"), reverse=True)]
        else:
            folder = root / "lib64"
            candidates += [str(path) for path in sorted(folder.glob("libnvrtc.so.*"), reverse=True)]
            candidates.append(str(folder / "libnvrtc.so"))
    elif os.name == "nt":
        candidates = ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll"]
        for variable in ("CUDA_PATH", "CUDA_HOME"):
            root = os.environ.get(variable)
            if root:
                folder = Path(root) / "bin"
                candidates = ([str(path) for path in sorted(folder.glob("nvrtc64_*.dll"), reverse=True)]
                              + [str(path) for path in sorted((folder / "x64").glob("nvrtc64_*.dll"), reverse=True)]
                              + candidates)
    else:
        candidates = ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11", "libnvrtc.so"]
        for variable in ("CUDA_PATH", "CUDA_HOME"):
            root = os.environ.get(variable)
            if root:
                folder = Path(root) / "lib64"
                candidates = ([str(path) for path in sorted(folder.glob("libnvrtc.so.*"), reverse=True)]
                              + [str(folder / "libnvrtc.so")] + candidates)
    for candidate in candidates:
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            continue
    return None


def nvrtc_supported_archs(root: Path | str | None = None) -> list[int] | None:
    """Architectures this NVRTC can target, or None when that cannot be queried."""
    library = _nvrtc_library(None if root is None else Path(root))
    if library is None or not hasattr(library, "nvrtcGetNumSupportedArchs"):
        return None
    count = ctypes.c_int(0)
    try:
        if library.nvrtcGetNumSupportedArchs(ctypes.byref(count)) != 0 or count.value <= 0:
            return None
        archs = (ctypes.c_int * count.value)()
        if library.nvrtcGetSupportedArchs(archs) != 0:
            return None
    except AttributeError:
        return None
    return [int(value) for value in archs]


def nvrtc_supports_compute(major: int, minor: int, root: Path | str | None = None) -> bool | None:
    """Whether NVRTC can compile for this compute capability."""
    supported = nvrtc_supported_archs(root)
    if supported is None:
        toolkit = toolkit_major(root) if root is not None else None
        if toolkit is not None and toolkit >= 13 and (major * 10 + minor) < MIN_CUDA13_ARCH:
            return False
        return None
    return (major * 10 + minor) in supported


def toolkit_supports_gpus(root: Path | str) -> bool:
    """False when this toolkit is known to be unable to compile for a local GPU."""
    arch = min_compute_arch()
    if arch is None or arch >= MIN_CUDA13_ARCH:
        return True
    supported = nvrtc_supports_compute(arch // 10, arch % 10, root)
    if supported is not None:
        return supported
    major = toolkit_major(root)
    return major is None or major < 13


def system_toolkit_root() -> Path | None:
    """A CUDA toolkit the runtime would already find on its own."""
    for root in _toolkit_roots():
        if (root / "include" / "cuda_fp16.h").is_file():
            return root
    return None


def _system_toolkit() -> bool:
    """A CUDA toolkit the runtime would already find on its own."""
    return system_toolkit_root() is not None


def installed_majors() -> list[int]:
    """CUDA majors of complete private installs, oldest first."""
    return [major for major in sorted(PACKAGES)
            if (cuda_dir(major) / MARKER).is_file()]


def installed_major() -> int | None:
    """The CUDA major of a complete private install, newest first."""
    majors = installed_majors()
    return majors[-1] if majors else None


def required_cuda_major(driver: int) -> int:
    """CUDA major GPU setup should install for this driver and these GPUs."""
    driver_major = driver // 1000
    newest = max(major for major in PACKAGES if major <= driver_major)
    if needs_cuda12() and 12 in PACKAGES and driver_major >= 12:
        return 12
    return newest


def selected_major() -> int | None:
    """Private install the engine should use, or None when none can compile."""
    driver = driver_cuda_version()
    if driver is None:
        return None
    usable = [major for major in installed_majors() if major <= driver // 1000]
    if not usable:
        return None
    if needs_cuda12():
        return 12 if 12 in usable else None
    return usable[-1]


def engine_environment() -> dict[str, str]:
    """Variables that point the engine at the private install, if there is one."""
    major = selected_major()
    if major is None:
        return {}
    root = cuda_dir(major)
    env = {"CUDA_PATH": str(root), "CUDA_HOME": str(root)}
    if os.name != "nt":
        lib = str(root / "lib64")
        previous = os.environ.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = lib + (os.pathsep + previous if previous else "")
    return env


@dataclass
class GpuStatus:
    """What the page shows about NVIDIA support, and what it can offer."""

    state: str            # ready, needs-setup, needs-driver, old-driver, none
    title: str
    detail: str
    driver: str = ""      # "12.4"
    major: int = 0        # the CUDA major setup would install
    download_mb: int = 0
    gpus: list[str] = field(default_factory=list)


def status() -> GpuStatus:
    driver = driver_cuda_version()
    if driver is None:
        gpus = nvidia_gpu_names()
        if gpus:
            return GpuStatus("needs-driver", "Install the NVIDIA driver",
                             "This computer has an NVIDIA graphics card, but its "
                             "driver is not installed, so models would run on the "
                             "much slower CPU.", gpus=gpus)
        return GpuStatus("none", "No NVIDIA GPU", "Models run on the CPU.")
    shown = f"{driver // 1000}.{driver % 1000 // 10}"
    major = driver // 1000
    if major < min(PACKAGES):
        return GpuStatus("old-driver", "Update the NVIDIA driver",
                         f"The installed driver supports CUDA {shown}; Flyweight "
                         f"needs CUDA {min(PACKAGES)} or newer.", driver=shown)
    target = required_cuda_major(driver)
    current = selected_major()
    if current is not None:
        return GpuStatus("ready", "NVIDIA GPU ready",
                         f"Driver CUDA {shown}; GPU support installed by Flyweight.",
                         driver=shown, major=current)
    toolkit = system_toolkit_root()
    if toolkit is not None and toolkit_supports_gpus(toolkit):
        return GpuStatus("ready", "NVIDIA GPU ready",
                         f"Driver CUDA {shown}; using the installed CUDA toolkit.",
                         driver=shown, major=target)
    detail = ("Your NVIDIA driver is installed. One more download (from "
              "NVIDIA, via PyPI) lets Flyweight compile its GPU code.")
    if needs_cuda12():
        detail = ("This GPU needs the CUDA 12 compiler. One download (from NVIDIA, "
                  "via PyPI) installs that compiler and the headers.")
    return GpuStatus("needs-setup", "Finish GPU setup", detail,
                     driver=shown, major=target,
                     download_mb=95 if target == 12 else 60)


# -- installing -------------------------------------------------------------------


def _platform_tag() -> str:
    return "win_amd64" if os.name == "nt" else "manylinux"


def _wheel_for(name: str) -> tuple[str, str, int]:
    """(url, sha256, size) of the newest wheel of `name` for this platform."""
    with urllib.request.urlopen(PYPI_JSON.format(name=name), timeout=60) as response:
        data = json.load(response)
    tag = _platform_tag()
    for entry in data["urls"]:
        filename = entry["filename"]
        if tag in filename and ("x86_64" in filename or "amd64" in filename):
            return entry["url"], entry["digests"]["sha256"], int(entry["size"])
    raise RuntimeError(f"{name} has no wheel for this platform")


def target_path(member: str, root: Path) -> Path | None:
    """Where a wheel member goes in the toolkit-shaped folder, or None.

    `nvidia/<anything>/include/...` keeps its path under include/ (so CUDA
    13's include/cccl/ stays put and CUDA 12's cub/ lands beside cuda_fp16.h,
    both on the runtime's -I list). Libraries flatten into lib64/ (Linux) and
    DLLs into bin/ (Windows), the two places the runtime looks.
    """
    parts = member.split("/")
    if len(parts) < 4 or parts[0] != "nvidia" or member.endswith("/"):
        return None
    rest = parts[2:]
    if ".." in rest:
        return None
    if rest[0] == "include":
        return root.joinpath(*rest)
    name = rest[-1]
    # Only NVRTC itself; the .alt variants are an unused alternate build.
    if ".alt." in name:
        return None
    if rest[0] == "lib" and os.name != "nt" and name.startswith("libnvrtc"):
        return root / "lib64" / name
    if rest[0] == "bin" and os.name == "nt" and name.lower().startswith("nvrtc") \
            and name.lower().endswith(".dll"):
        return root / "bin" / name
    return None


def install(major: int, progress: Callable[[str, float], None] | None = None) -> Path:
    """Download and unpack NVRTC + headers for CUDA `major`; returns the folder.

    `progress(message, fraction)` is called as it goes. The folder is built
    beside its final name and renamed into place, so an interrupted install
    never looks complete.
    """
    report = progress or (lambda message, fraction: None)
    root = cuda_dir(major)
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"cuda-{major}-", dir=root.parent))
    try:
        wheels = []
        report("Looking up NVIDIA's packages…", 0.0)
        for name in PACKAGES[major]:
            wheels.append((name, *_wheel_for(name)))
        total = sum(size for *_, size in wheels) or 1
        done = 0
        versions = {}
        for name, url, digest, size in wheels:
            buffer = io.BytesIO()
            hasher = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=120) as response:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    buffer.write(chunk)
                    hasher.update(chunk)
                    done += len(chunk)
                    report(f"Downloading {name} ({done / 2**20:.0f} of "
                           f"{total / 2**20:.0f} MB)", 0.95 * done / total)
            if hasher.hexdigest() != digest:
                raise RuntimeError(f"{name} failed its checksum; try again")
            versions[name] = url.rsplit("/", 1)[-1]
            with zipfile.ZipFile(buffer) as archive:
                for member in archive.infolist():
                    destination = target_path(member.filename, staging)
                    if destination is None:
                        continue
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as source, destination.open("wb") as sink:
                        shutil.copyfileobj(source, sink)
        report("Finishing…", 0.97)
        if not (staging / "include" / "cuda_fp16.h").is_file():
            raise RuntimeError("the downloaded packages had no cuda_fp16.h")
        (staging / MARKER).write_text(json.dumps({"major": major, "wheels": versions}),
                                      encoding="utf-8")
        if root.exists():
            shutil.rmtree(root)
        os.replace(staging, root)
        report("GPU support installed.", 1.0)
        return root
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def remove() -> None:
    for major in PACKAGES:
        shutil.rmtree(cuda_dir(major), ignore_errors=True)


class Installer:
    """`install` on a thread, with progress the page can poll."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.message = ""
        self.fraction = 0.0
        self.error = ""

    def start(self, major: int, done: Callable[[], None] | None = None) -> bool:
        with self.lock:
            if self.running:
                return False
            self.running, self.message, self.fraction, self.error = True, "Starting…", 0.0, ""

        def progress(message: str, fraction: float) -> None:
            with self.lock:
                self.message, self.fraction = message, fraction

        def run() -> None:
            try:
                install(major, progress)
            except Exception as error:  # noqa: BLE001 - shown to the user
                with self.lock:
                    self.error = f"GPU setup failed: {error}"
            finally:
                with self.lock:
                    self.running = False
                if done:
                    done()

        threading.Thread(target=run, daemon=True).start()
        return True

    def snapshot(self) -> dict[str, object]:
        with self.lock:
            return {"running": self.running, "message": self.message,
                    "fraction": self.fraction, "error": self.error}


def status_dict() -> dict[str, object]:
    return asdict(status())


if __name__ == "__main__":  # python -m flyweight.gpu_setup [install|remove]
    if sys.argv[1:] == ["remove"]:
        remove()
    elif sys.argv[1:] == ["install"]:
        current = status()
        if current.state != "needs-setup":
            print(current.title + ": " + current.detail)
        else:
            print(install(current.major, lambda m, f: print(f"{f:4.0%} {m}")))
    else:
        print(json.dumps(status_dict(), indent=2))
