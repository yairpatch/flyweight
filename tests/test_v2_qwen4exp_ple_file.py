"""Qwen4's n-gram table from a file of its own (``--ple``).

Publishers put ``per_layer_token_embd.weight`` alone in the last shard and
also ship it separately at several precisions, so a main shard is routinely
paired with a table that is not its sibling shard.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from flyweight.v2 import V2Error, V2Model

from tests.dense_gguf_fixture import DenseQwenSpec, build_dense_qwen35_gguf
from tests.qwen4exp_gguf_fixture import Qwen4ExpSpec, build_qwen4exp_gguf
from tests.split_gguf_fixture import split_gguf

TABLE = "per_layer_token_embd.weight"
PROMPT = [(5 * i + 2) % 80 + 6 for i in range(24)]


def _generate(path: Path, **kwargs) -> list[int]:
    generated: list[int] = []
    V2Model.select_backend("cpu")
    try:
        with V2Model(str(path), **kwargs) as model:
            with model.native_qwen_runtime(context_limit=128) as runtime:
                runtime.prepare()
                runtime.generate(
                    PROMPT, 8,
                    lambda token: (generated.append(token) or len(generated) < 8))
    finally:
        V2Model.select_backend("auto")
    return generated


class PleFileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory(prefix="flyweight-ple-")
        root = Path(cls._directory.name)
        cls.single = root / "single.gguf"
        build_qwen4exp_gguf(cls.single, Qwen4ExpSpec())
        # The published layout: everything in shard 1, the table in shard 2.
        (root / "published").mkdir()
        cls.main = split_gguf(cls.single, root / "published", shards=2,
                              alone_last=TABLE)
        cls.table_shard = cls.main.with_name("model-00002-of-00002.gguf")
        # The table under a name of its own, as the standalone downloads are.
        cls.table = root / "engram-Q8_0.gguf_file"
        shutil.copyfile(cls.table_shard, cls.table)
        # A main shard whose sibling is absent.
        (root / "alone").mkdir()
        cls.alone = root / "alone" / cls.main.name
        shutil.copyfile(cls.main, cls.alone)
        # Shards of two different cuts of the same model under one name.
        (root / "even").mkdir()
        even = split_gguf(cls.single, root / "even", shards=2)
        (root / "mixed").mkdir()
        cls.mixed = root / "mixed" / cls.main.name
        shutil.copyfile(cls.main, cls.mixed)
        shutil.copyfile(even.with_name("model-00002-of-00002.gguf"),
                        cls.mixed.with_name("model-00002-of-00002.gguf"))
        cls.expected = _generate(cls.single)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def test_published_layout_loads_on_its_own(self) -> None:
        self.assertEqual(len(self.expected), 8)
        self.assertEqual(_generate(self.main), self.expected)

    def test_table_file_stands_in_for_a_missing_shard(self) -> None:
        with self.assertRaises(V2Error):
            V2Model(str(self.alone)).close()
        self.assertEqual(_generate(self.alone, ple=self.table), self.expected)

    def test_table_file_replaces_the_models_own_table(self) -> None:
        self.assertEqual(_generate(self.single, ple=self.table), self.expected)
        self.assertEqual(_generate(self.main, ple=self.table), self.expected)

    def test_mixed_shards_are_named_and_the_table_file_gets_past_them(self) -> None:
        with self.assertRaisesRegex(V2Error, "not from the same split"):
            V2Model(str(self.mixed)).close()
        self.assertEqual(_generate(self.mixed, ple=self.table), self.expected)

    def test_a_file_without_the_table_is_refused(self) -> None:
        with self.assertRaisesRegex(V2Error, TABLE):
            V2Model(str(self.alone), ple=self.main).close()

    def test_other_architectures_refuse_a_table(self) -> None:
        dense = Path(self._directory.name) / "dense.gguf"
        build_dense_qwen35_gguf(dense, DenseQwenSpec(layers=2))
        with self.assertRaisesRegex(V2Error, "qwen4exp"):
            V2Model(str(dense), ple=self.table).close()


if __name__ == "__main__":
    unittest.main()
