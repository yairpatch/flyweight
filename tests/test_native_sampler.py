"""The native sampler, which installs without numpy use, against numpy's rules."""
from __future__ import annotations

import ctypes
import random
from types import SimpleNamespace

import numpy as np
import pytest

from flyweight.v2 import _sample_from_logits_buffer, _sample_natively


def _buffer(values):
    return (ctypes.c_float * len(values))(*map(float, values))


def _native(logits, config, generated=None, generator=None):
    return _sample_natively(
        _buffer(logits), len(logits), config, generated, generator,
        temperature=float(getattr(config, "temperature", 0.0)),
        top_k=int(getattr(config, "top_k", 0)),
        top_p=float(getattr(config, "top_p", 0.0)),
        min_p=float(getattr(config, "min_p", 0.0)),
        presence_penalty=float(getattr(config, "presence_penalty", 0.0)),
        frequency_penalty=float(getattr(config, "frequency_penalty", 0.0)),
        repetition_penalty=float(getattr(config, "repetition_penalty", 1.0)),
        penalty_window=int(getattr(config, "penalty_window", 0)),
    )


LOGITS = np.random.default_rng(3).normal(0.0, 2.0, 500).astype(np.float32)


@pytest.mark.parametrize("penalties", [
    {},
    {"repetition_penalty": 1.3},
    {"presence_penalty": 0.7, "frequency_penalty": 0.4, "penalty_window": 3},
])
def test_greedy_picks_what_numpy_picks(penalties):
    config = SimpleNamespace(temperature=0.0, **penalties)
    generated = [int(i) for i in np.argsort(LOGITS)[-4:]] * 2
    want, _ = _sample_from_logits_buffer(_buffer(LOGITS), len(LOGITS), config, generated)
    got, _ = _native(LOGITS, config, generated)
    assert got == want


def test_greedy_takes_the_first_of_equal_peaks():
    got, _ = _native([1.0, 5.0, 2.0, 5.0], SimpleNamespace(temperature=0.0))
    assert got == 1


@pytest.mark.parametrize("config, allowed", [
    (SimpleNamespace(temperature=1.0, top_k=7), set(np.argsort(LOGITS)[-7:].tolist())),
    (SimpleNamespace(temperature=0.8, min_p=0.2),
     set(np.flatnonzero(np.exp((LOGITS - LOGITS.max()) / 0.8) >= 0.2).tolist())),
])
def test_draws_stay_inside_the_truncated_set(config, allowed):
    generator = random.Random(11)
    for _ in range(400):
        token, generator = _native(LOGITS, config, generator=generator)
        assert token in allowed


def test_nucleus_keeps_the_smallest_set_reaching_top_p():
    probabilities = np.exp(LOGITS - LOGITS.max())
    probabilities /= probabilities.sum()
    order = np.argsort(-probabilities)
    keep = int(np.searchsorted(np.cumsum(probabilities[order]), 0.6) + 1)
    allowed = set(order[:keep].tolist())
    generator = random.Random(5)
    seen = set()
    for _ in range(2000):
        token, generator = _native(LOGITS, SimpleNamespace(temperature=1.0, top_p=0.6),
                                   generator=generator)
        assert token in allowed
        seen.add(token)
    assert len(seen) > 1


def test_draws_follow_the_softmax():
    logits = np.array([0.0, 1.0, 2.0, -1.0], dtype=np.float32)
    want = np.exp(logits) / np.exp(logits).sum()
    generator = random.Random(7)
    counts = np.zeros(4)
    for _ in range(20000):
        token, generator = _native(logits, SimpleNamespace(temperature=1.0), generator=generator)
        counts[token] += 1
    np.testing.assert_allclose(counts / counts.sum(), want, atol=0.015)


def test_a_seed_repeats_its_draw():
    config = SimpleNamespace(temperature=1.0, seed=42)
    assert len({_native(LOGITS, config)[0] for _ in range(5)}) == 1


def test_numpy_min_p_draws_what_the_full_sort_draws():
    """min_p alone filters before sorting; the seeded draw must not move."""
    for seed in range(40):
        config = SimpleNamespace(temperature=0.9, top_p=1.0, top_k=0, min_p=0.05, seed=seed)
        got, _ = _sample_from_logits_buffer(_buffer(LOGITS), len(LOGITS), config)
        values = LOGITS / np.float32(0.9)
        values = values - values.max()
        probabilities = np.exp(values) / np.exp(values).sum()
        order = np.argsort(probabilities)[::-1]
        probabilities = probabilities[order]
        keep = int(np.count_nonzero(probabilities >= 0.05 * probabilities[0]))
        kept = probabilities[:keep] / probabilities[:keep].sum()
        want = order[np.random.default_rng(seed).choice(keep, p=kept)]
        assert got == want, seed
