"""A model whose tensors do not match its metadata is refused when it is opened.

Each family is loaded in a process of its own, so a check that goes missing
fails its test instead of taking the whole run down.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.gguf_edit import EditableGguf

ROOT = Path(__file__).resolve().parents[1]


def _build(family: str, path: Path) -> None:
    if family in ("dense", "qwenmoe"):
        from tests.dense_gguf_fixture import DenseQwenSpec, build_dense_qwen35_gguf

        experts = {"experts": 4, "experts_used": 2} if family == "qwenmoe" else {}
        build_dense_qwen35_gguf(path, DenseQwenSpec(layers=4, **experts))
    elif family == "laguna":
        from tests.laguna_gguf_fixture import build_laguna_gguf

        build_laguna_gguf(path)
    elif family == "muse":
        from tests.muse_gguf_fixture import build_muse_gguf

        build_muse_gguf(path)
    elif family == "lfm2":
        from tests.lfm2_gguf_fixture import build_lfm2_gguf

        build_lfm2_gguf(path)
    elif family in ("k2", "k2moe"):
        from tests.k2_horizon_gguf_fixture import K2HorizonSpec, build_k2_horizon_gguf

        routed = {"layers": 3, "experts": 4, "value_experts": 4, "attention_gate": True}
        build_k2_horizon_gguf(path, K2HorizonSpec(**(routed if family == "k2moe" else {})))
    elif family == "nemotron":
        from tests.nemotron_gguf_fixture import build_nemotron_gguf

        build_nemotron_gguf(path)
    elif family == "qwen4exp":
        from tests.qwen4exp_gguf_fixture import build_qwen4exp_gguf

        build_qwen4exp_gguf(path)
    elif family == "deepseek4":
        from tests.deepseek4_gguf_fixture import build_deepseek4_gguf

        build_deepseek4_gguf(path)
    elif family == "inkling2":
        from tests.inkling2_gguf_fixture import build_inkling2_gguf

        build_inkling2_gguf(path, seed=3)
    elif family == "mistral5":
        from tests import mistral5_gguf_fixture as mistral5

        mistral5.write_gguf(path, mistral5.make_spec())
    elif family == "dory2":
        from tests import dory2_gguf_fixture as dory2

        dory2.write_gguf(path, dory2.make_spec())
    else:
        from tests import raon1_gguf_fixture as raon

        raon.build(path.parent).replace(path)


FAMILIES = [
    "dense", "qwenmoe", "laguna", "muse", "lfm2", "k2", "k2moe", "nemotron",
    "qwen4exp", "deepseek4", "inkling2", "mistral5", "dory2", "raon",
]

# Opens each path it is given and reports what happened to it, one line each.
_CHILD = """
import json, sys
from flyweight import v2
v2.V2Model.select_backend("cpu")
family = sys.argv[1]
def load(path):
    model = v2.V2Model(path)
    try:
        if family == "raon": runtime = v2.RaonRuntime(model, capacity=16)
        elif family == "inkling2": runtime = v2.Inkling2Runtime(model, capacity=16)
        elif family == "mistral5": runtime = v2.Mistral5Runtime(model, capacity=16, mode="cpu")
        elif family == "dory2": runtime = v2.Dory2Runtime(model, capacity=16, mode="cpu")
        elif family == "deepseek4":
            from flyweight.deepseek4 import Deepseek4Runtime
            runtime = Deepseek4Runtime(model, 16)
        else:
            runtime = model.native_runtime(context_limit=32, mtp_drafts=0,
                                           expert_mode="cpu", cpu_threads=2)
        runtime.close()
    finally:
        model.close()
for line in sys.stdin:
    try:
        load(line.rstrip("\\n"))
        result = "loaded"
    except Exception as error:
        result = f"{type(error).__name__}: {error}"
    print("RESULT " + json.dumps(result), flush=True)
"""


def _load_all(family: str, paths: list[Path]) -> list[str]:
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2")
    environment["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, family],
        input="".join(f"{path}\n" for path in paths),
        capture_output=True, text=True, errors="replace", env=environment, timeout=300,
    )
    results = [
        json.loads(line[7:]) for line in done.stdout.splitlines() if line.startswith("RESULT ")
    ]
    assert done.returncode == 0 and len(results) == len(paths), (
        f"the process ended with {done.returncode} after {len(results)} of "
        f"{len(paths)} models: {done.stderr[-500:]}"
    )
    return results


def _kinds(model: EditableGguf):
    """One tensor of every kind: the layers repeat the same ones."""
    seen = set()
    for tensor in model.tensors.values():
        kind = re.sub(r"\.\d+\.", ".#.", tensor.name)
        if kind not in seen:
            seen.add(kind)
            yield tensor


@pytest.mark.parametrize("family", FAMILIES)
def test_a_tensor_that_does_not_match_the_metadata_is_refused(
    family: str, tmp_path: Path
) -> None:
    source = tmp_path / "valid.gguf"
    _build(family, source)
    paths, names = [EditableGguf(source).write(tmp_path / "copy.gguf")], ["the valid model"]
    for tensor in list(_kinds(EditableGguf(source))):
        if len(tensor.shape) < 2 or tensor.shape[-1] < 2 or tensor.type != 0:
            continue
        edited = EditableGguf(source)
        half = edited.tensors[tensor.name]
        half.shape[-1] //= 2
        elements = 1
        for extent in half.shape:
            elements *= extent
        half.data = half.data[: elements * 4]
        paths.append(edited.write(tmp_path / f"{len(paths)}.gguf"))
        names.append(tensor.name)
    results = dict(zip(names, _load_all(family, paths)))
    assert results.pop("the valid model") == "loaded"
    assert len(results) >= 5
    accepted = [name for name, result in results.items() if result == "loaded"]
    assert accepted == []


@pytest.mark.parametrize("family", FAMILIES)
def test_a_tensor_larger_than_its_bytes_is_refused(family: str, tmp_path: Path) -> None:
    source = tmp_path / "valid.gguf"
    _build(family, source)
    edited = EditableGguf(source)
    # The last tensor, so there is nothing after it to read instead.
    last = list(edited.tensors.values())[-1]
    last.shape = [*last.shape[:-1], last.shape[-1] * 4096]
    (result,) = _load_all(family, [edited.write(tmp_path / "large.gguf")])
    assert last.name in result and "truncated" in result


@pytest.mark.parametrize("family", ["qwenmoe", "laguna", "k2moe", "qwen4exp",
                                    "deepseek4", "inkling2", "raon"])
def test_routing_to_more_experts_than_there_are_is_refused(
    family: str, tmp_path: Path
) -> None:
    source = tmp_path / "valid.gguf"
    _build(family, source)
    edited = EditableGguf(source)
    used = next(key for key in edited.metadata if key.endswith(".expert_used_count"))
    count = next(key for key in edited.metadata if key.endswith(".expert_count"))
    edited.set_integer(used, edited.integer(count) + 1)
    (result,) = _load_all(family, [edited.write(tmp_path / "routes.gguf")])
    assert "expert" in result


@pytest.mark.parametrize("family", ["inkling2", "raon"])
def test_a_token_outside_the_vocabulary_changes_nothing(family: str, tmp_path: Path) -> None:
    from flyweight import v2

    path = tmp_path / "valid.gguf"
    _build(family, path)
    runtime_type = v2.RaonRuntime if family == "raon" else v2.Inkling2Runtime
    with v2.V2Model(path) as model:
        runtime = runtime_type(model, capacity=16)
        try:
            expected = list(runtime.eval([5, 6]))
            runtime.reset()
            with pytest.raises(v2.V2Error, match="vocabulary"):
                runtime.eval([5, 1 << 30])
            assert list(runtime.eval([5, 6])) == expected
        finally:
            runtime.close()


def test_a_sequence_longer_than_the_context_is_refused(tmp_path: Path) -> None:
    from flyweight import v2

    path = tmp_path / "valid.gguf"
    _build("inkling2", path)
    with v2.V2Model(path) as model:
        runtime = v2.Inkling2Runtime(model, capacity=8)
        try:
            runtime.eval([5] * 8)
            with pytest.raises(v2.V2Error, match="capacity"):
                runtime.eval([5])
        finally:
            runtime.close()


@pytest.mark.parametrize(
    "file, section, key, value, message",
    [
        ("tokenizer.json", ("model", "vocab"), "extra", 1 << 40, "token id"),
        ("config.json", ("text_config",), "linear_num_value_heads", 1 << 20, "value heads"),
        ("config.json", ("text_config",), "linear_value_head_dim", 1 << 20, "value heads"),
    ],
)
def test_a_checkpoint_directory_that_contradicts_itself_is_refused(
    file: str, section: tuple[str, ...], key: str, value: int, message: str, tmp_path: Path
) -> None:
    from tests import qwen35_hf_fixture

    qwen35_hf_fixture.build(tmp_path)
    document = json.loads((tmp_path / file).read_text(encoding="utf-8"))
    place = document
    for name in section:
        place = place[name]
    place[key] = value
    (tmp_path / file).write_text(json.dumps(document), encoding="utf-8")
    opened = (
        "import sys\nfrom flyweight import v2\n"
        "try: v2.V2Model(sys.argv[1]); print('loaded')\n"
        "except v2.V2Error as error: print(error)\n"
    )
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", FLYWEIGHT_HF_CACHE="off")
    environment["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    done = subprocess.run(
        [sys.executable, "-c", opened, str(tmp_path)],
        capture_output=True, text=True, errors="replace", env=environment, timeout=120,
    )
    assert done.returncode == 0, done.stderr[-500:]
    assert message in done.stdout


def test_the_halves_of_an_expert_may_have_different_types(tmp_path: Path) -> None:
    import numpy as np

    from flyweight import v2

    source = tmp_path / "valid.gguf"
    _build("raon", source)
    edited = EditableGguf(source)
    stacks = [t for t in edited.tensors.values() if t.name.endswith("ffn_up_exps.weight")]
    assert stacks
    for stack in stacks:
        count = int(np.prod(stack.shape))
        stack.data = np.frombuffer(stack.data, "<f4", count).astype("<f2").tobytes()
        stack.type = 1

    def logits(path: Path) -> list[np.ndarray]:
        with v2.V2Model(path) as model:
            runtime = v2.RaonRuntime(model, capacity=32)
            try:
                prompt = np.array(runtime.eval([5, 6, 7, 8, 9, 10, 11, 12]))
                return [prompt, np.array(runtime.eval([13]))]
            finally:
                runtime.close()

    expected = logits(source)
    for got, want in zip(logits(edited.write(tmp_path / "mixed.gguf")), expected):
        assert np.abs(got - want).max() < 1e-2 * np.abs(want).max()
