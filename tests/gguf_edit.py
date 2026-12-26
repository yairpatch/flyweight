"""Read a small GGUF, change its metadata or tensors, and write it back.

The fixtures write valid models. This is for the tests that need one that is
almost valid.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

ALIGNMENT = 32
UINT32, STRING, ARRAY, UINT64 = 4, 8, 9, 10
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


@dataclass
class EditableTensor:
    name: str
    shape: list[int]
    type: int
    offset: int
    data: bytes = b""


class EditableGguf:
    def __init__(self, path: Path) -> None:
        self._bytes = Path(path).read_bytes()
        self._at = 8
        tensors, entries = self._take("<QQ")
        self.metadata: dict[str, tuple[int, bytes]] = {}
        for _ in range(entries):
            key = self._string()
            (kind,) = self._take("<I")
            start = self._at
            self._skip(kind)
            self.metadata[key] = (kind, self._bytes[start : self._at])
        self.tensors: dict[str, EditableTensor] = {}
        for _ in range(tensors):
            name = self._string()
            (rank,) = self._take("<I")
            shape = list(self._take(f"<{rank}Q"))
            kind, offset = self._take("<IQ")
            self.tensors[name] = EditableTensor(name, shape, kind, offset)
        payload = -(-self._at // ALIGNMENT) * ALIGNMENT
        # Every tensor runs up to the next one, padding included.
        starts = sorted({tensor.offset for tensor in self.tensors.values()})
        ends = dict(zip(starts, [*starts[1:], len(self._bytes) - payload]))
        for tensor in self.tensors.values():
            tensor.data = self._bytes[
                payload + tensor.offset : payload + ends[tensor.offset]
            ]

    def _take(self, layout: str) -> tuple:
        values = struct.unpack_from(layout, self._bytes, self._at)
        self._at += struct.calcsize(layout)
        return values

    def _string(self) -> str:
        (length,) = self._take("<Q")
        text = self._bytes[self._at : self._at + length]
        self._at += length
        return text.decode("utf-8", "surrogateescape")

    def _skip(self, kind: int) -> None:
        if kind == STRING:
            self._string()
        elif kind == ARRAY:
            element, count = self._take("<IQ")
            if element in _SIZES:
                self._at += _SIZES[element] * count
            else:
                for _ in range(count):
                    self._skip(element)
        else:
            self._at += _SIZES[kind]

    def integer(self, key: str) -> int:
        kind, payload = self.metadata[key]
        return struct.unpack("<I" if kind == UINT32 else "<Q", payload)[0]

    def set_integer(self, key: str, value: int) -> None:
        kind, _ = self.metadata[key]
        self.metadata[key] = (kind, struct.pack("<I" if kind == UINT32 else "<Q", value))

    def write(self, path: Path) -> Path:
        def string(text: str) -> bytes:
            raw = text.encode("utf-8", "surrogateescape")
            return struct.pack("<Q", len(raw)) + raw

        header = bytearray(
            struct.pack("<IIQQ", 0x46554747, 3, len(self.tensors), len(self.metadata))
        )
        for key, (kind, value) in self.metadata.items():
            header += string(key) + struct.pack("<I", kind) + value
        payload = bytearray()
        for tensor in self.tensors.values():
            header += string(tensor.name) + struct.pack("<I", len(tensor.shape))
            header += struct.pack(f"<{len(tensor.shape)}Q", *tensor.shape)
            header += struct.pack("<IQ", tensor.type, len(payload))
            payload += tensor.data
            payload += b"\0" * (-len(payload) % ALIGNMENT)
        header += b"\0" * (-len(header) % ALIGNMENT)
        path.write_bytes(bytes(header + payload))
        return path
