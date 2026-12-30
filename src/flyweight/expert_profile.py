"""Which experts a model's replies use, remembered between runs.

A mixture-of-experts model keeps only some of its experts on the GPU and moves
in the ones a reply turns out to need. After a start that cache is empty, so
the first few hundred tokens run most of their experts on the CPU. The engine
counts what its replies use; the counts are saved here, one small file a model,
and the next start fills the cache from them.

The file holds a number per layer and expert, nothing of what was said.
``FLYWEIGHT_EXPERT_PROFILE=0`` turns this off, a path keeps the file there.
"""

from __future__ import annotations

import hashlib
import os
import re
import struct
import sys
import tempfile
from array import array
from pathlib import Path
from typing import Any

from .gpu_setup import data_dir

MAGIC = b"FWEXPRT1"
# Uses kept from earlier runs: about 50,000 tokens of an eight-of-256 model
# with 40 layers. Beyond that the oldest fade, so a profile can still turn.
KEPT_USES = 16_000_000
# Uses that make a save worth the write: about 150 tokens of the same model.
SAVE_EVERY = 50_000


def profile_path(model_path: str | os.PathLike[str]) -> Path | None:
    """Where this model's counts live, or None when they are turned off."""
    setting = os.environ.get("FLYWEIGHT_EXPERT_PROFILE", "").strip()
    if setting == "0":
        return None
    if setting and setting != "1":
        return Path(setting)
    model = Path(model_path)
    try:
        size = model.stat().st_size
    except OSError:
        return None
    digest = hashlib.sha256(f"{model.name}\0{size}".encode()).hexdigest()[:12]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", model.stem)[:60]
    return data_dir() / "expert-profiles" / f"{stem}-{digest}.prof"


def read_profile(path: Path) -> array[float] | None:
    """The saved counts, or None when there are none that can be used."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    head = len(MAGIC) + 4
    if len(data) < head or data[: len(MAGIC)] != MAGIC:
        return None
    (count,) = struct.unpack_from("<I", data, len(MAGIC))
    if not count or len(data) != head + 4 * count:
        return None
    uses = array("f", data[head:])
    if sys.byteorder != "little":
        uses.byteswap()
    return uses


def write_profile(path: Path, uses: array[float]) -> None:
    """Replace the file in one step; a reader sees the old counts or the new."""
    stored = array("f", uses)
    if sys.byteorder != "little":
        stored.byteswap()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(MAGIC + struct.pack("<I", len(stored)) + stored.tobytes())
        os.replace(name, path)
    except BaseException:
        try:
            os.unlink(name)
        except OSError:
            pass
        raise


def merge(earlier: array[float] | None, run: array[float]) -> array[float]:
    """This run's counts on top of the earlier runs', which fade past KEPT_USES."""
    if earlier is None or len(earlier) != len(run):
        return array("f", run)
    before = sum(earlier)
    room = max(0.0, KEPT_USES - sum(run))
    keep = min(1.0, room / before) if before > 0 else 0.0
    return array("f", (old * keep + new for old, new in zip(earlier, run)))


class ExpertProfile:
    """One model's saved counts and the runtime that adds to them."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.earlier = read_profile(path)
        self.saved_uses = 0.0

    def load(self, runtime: Any) -> int:
        """Fill the runtime's GPU expert cache; the number of experts moved in."""
        if self.earlier is None:
            return 0
        try:
            return int(runtime.load_expert_profile(self.earlier))
        except Exception:  # noqa: BLE001 - another model's or a damaged file
            self.earlier = None
            return 0

    def save(self, runtime: Any) -> bool:
        """Write the counts if enough was added since the last time."""
        run = runtime.read_expert_profile()
        total = sum(run)
        if total - self.saved_uses < SAVE_EVERY:
            return False
        write_profile(self.path, merge(self.earlier, run))
        self.saved_uses = total
        return True
