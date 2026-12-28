"""A vision tower that borrows expert cache slots reads pictures as a resident one.

With an expert cache, a qwen4exp runtime keeps its vision tower in host memory
and copies it into the cache's last slots only while a picture is encoded
(FLYWEIGHT_VISION_BORROW). The encoder must not notice: same kernels, same
weights, other addresses. Afterwards the slots hold no experts, and a reply
that used one anyway would come out different.

Each run is its own interpreter: the backend is chosen once per process.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from flyweight.v2 import V2Model
from tests.dense_gguf_fixture import ALIGNMENT, GGUF_FLOAT32, GGUF_STRING, GGUF_UINT32, _kv, _string
from tests.qwen4exp_gguf_fixture import Qwen4ExpSpec, build_qwen4exp_gguf, pack_bf16

BORROWS = "stays in RAM and borrows"
KEEPS = "keeping the image model in VRAM"
WIDTH, FFN, PATCH, GRID, HIDDEN = 32, 64, 4, 8, 64

SCRIPT = """
import json, sys
import numpy as np
from flyweight.v2 import PromptImage, V2Model
backend, budget = sys.argv[3], int(sys.argv[4])
V2Model.select_backend(backend)
rng = np.random.default_rng(3)
def picture(width, height):
    return rng.uniform(-1, 1, size=(height, width, 3)).astype(np.float32).tobytes()
wide, square = picture(24, 16), picture(16, 16)
text = [(7 * i + 3) % 88 + 6 for i in range(60)]
prompt = text[:20] + [7] * 6 + text[20:40] + [7] * 4 + text[40:]
images = [PromptImage(wide, 24, 16, 20, 6, 11), PromptImage(square, 16, 16, 46, 4, 12)]
def run(runtime, requests):
    replies = {runtime.task_submit(tokens, 12, images=pictures): []
               for tokens, pictures in requests}
    waiting = set(replies)
    while waiting:
        for task, token, kind in runtime.engine_step():
            if kind == 0:
                replies[task].append(token)
            elif kind in (1, 2):
                waiting.discard(task)
                if kind == 2:
                    raise SystemExit(runtime.task_error(task))
    return list(replies.values())
with V2Model(sys.argv[1], mmproj=sys.argv[2]) as model:
    with model.native_qwen_runtime(context_limit=256, vision_max_tokens=16,
                                   gpu_cache_bytes=budget, parallel_sequences=2) as runtime:
        runtime.prepare()
        out = {"rows": runtime.encode_image(wide, 24, 16).tobytes().hex()}
        out["pictures"] = run(runtime, [(prompt, images)])
        out["text"] = run(runtime, [(text, None)])
        out["together"] = run(runtime, [(text[5:], None), (text[:9] + prompt[20:], [
            PromptImage(wide, 24, 16, 9, 6, 11), PromptImage(square, 16, 16, 35, 4, 12)])])
        out["again"] = runtime.encode_image(wide, 24, 16).tobytes().hex()
print(json.dumps(out))
"""


def build_mmproj(path: Path, seed: int = 5) -> None:
    """A two-block `qwen3vl_merger` tower, with bf16 and f32 matrices."""
    rng = np.random.default_rng(seed)
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add(name: str, *shape: int, bf16: bool = False, scale: float = 0.2) -> None:
        # GGUF order: the row length first.
        data = rng.normal(0, scale, size=tuple(reversed(shape))).astype(np.float32)
        raw = pack_bf16(data)[0] if bf16 else data.tobytes()
        tensors.append((name, shape, 30 if bf16 else 0, raw))

    merged = WIDTH * 4
    add("v.patch_embd.weight", PATCH, PATCH, 3, WIDTH)
    add("v.patch_embd.weight.1", PATCH, PATCH, 3, WIDTH)
    add("v.patch_embd.bias", WIDTH)
    add("v.position_embd.weight", WIDTH, GRID * GRID)
    for block in range(2):
        for name, shape in (("ln1.weight", (WIDTH,)), ("ln1.bias", (WIDTH,)),
                            ("ln2.weight", (WIDTH,)), ("ln2.bias", (WIDTH,)),
                            ("attn_qkv.bias", (3 * WIDTH,)), ("attn_out.bias", (WIDTH,)),
                            ("ffn_up.bias", (FFN,)), ("ffn_down.bias", (WIDTH,))):
            add(f"v.blk.{block}.{name}", *shape)
        for name, shape in (("attn_qkv.weight", (WIDTH, 3 * WIDTH)),
                            ("attn_out.weight", (WIDTH, WIDTH)),
                            ("ffn_up.weight", (WIDTH, FFN)),
                            ("ffn_down.weight", (FFN, WIDTH))):
            add(f"v.blk.{block}.{name}", *shape, bf16=block == 0)
    add("v.post_ln.weight", WIDTH)
    add("v.post_ln.bias", WIDTH)
    add("mm.0.weight", merged, merged, bf16=True)
    add("mm.0.bias", merged)
    add("mm.2.weight", merged, HIDDEN)
    add("mm.2.bias", HIDDEN)

    metadata = [
        _kv("general.architecture", GGUF_STRING, _string("clip")),
        _kv("clip.projector_type", GGUF_STRING, _string("qwen3vl_merger")),
        _kv("clip.has_vision_encoder", 7, b"\1"),
        _kv("clip.use_gelu", 7, b"\1"),
        _kv("clip.vision.attention.layer_norm_epsilon", GGUF_FLOAT32, struct.pack("<f", 1e-6)),
    ]
    for key, value in (("image_size", PATCH * GRID), ("patch_size", PATCH),
                       ("embedding_length", WIDTH), ("feed_forward_length", FFN),
                       ("block_count", 2), ("attention.head_count", 2),
                       ("spatial_merge_size", 2), ("projection_dim", HIDDEN)):
        metadata.append(_kv(f"clip.vision.{key}", GGUF_UINT32, struct.pack("<I", value)))
    infos, payload = bytearray(), bytearray()
    for name, shape, kind, raw in tensors:
        infos += _string(name) + struct.pack("<I", len(shape))
        infos += b"".join(struct.pack("<Q", side) for side in shape)
        infos += struct.pack("<IQ", kind, len(payload))
        payload += raw + b"\0" * (-len(raw) % ALIGNMENT)
    body = (b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
            + b"".join(metadata) + bytes(infos))
    path.write_bytes(body + b"\0" * (-len(body) % ALIGNMENT) + bytes(payload))


class VisionBorrowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        root = Path(cls._directory.name)
        cls.model, cls.mmproj = root / "model.gguf", root / "mmproj.gguf"
        build_qwen4exp_gguf(cls.model, Qwen4ExpSpec(hidden=HIDDEN, expert_intermediate=256))
        build_mmproj(cls.mmproj)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def _run(self, backend: str, borrow: str, budget: int = 0) -> tuple[dict, str]:
        result = subprocess.run(
            [sys.executable, "-c", SCRIPT, str(self.model), str(self.mmproj), backend, str(budget)],
            env=dict(os.environ, FLYWEIGHT_VISION_BORROW=borrow),
            capture_output=True, text=True, timeout=600,
            cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        return json.loads(result.stdout.strip().splitlines()[-1]), result.stderr

    @unittest.skipUnless(V2Model.gpu_info()["available"], "the expert cache needs a GPU")
    def test_a_borrowed_tower_matches_a_resident_one(self) -> None:
        borrowed, trace = self._run("cuda", "1")
        self.assertIn(BORROWS, trace)
        resident, trace = self._run("cuda", "0")
        self.assertNotIn(BORROWS, trace)
        self.assertEqual(borrowed["again"], borrowed["rows"])
        self.assertEqual(borrowed, resident)

    def test_without_an_expert_cache_the_tower_stays_resident(self) -> None:
        # The CPU backend runs every expert in place: no slots to lend.
        asked, trace = self._run("cpu", "1")
        self.assertIn(KEEPS, trace)
        resident, trace = self._run("cpu", "0")
        self.assertNotIn(KEEPS, trace)
        self.assertEqual(asked, resident)


if __name__ == "__main__":
    unittest.main()
