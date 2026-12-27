"""Suite-wide options.

Four parity tests account for 81% of the suite's wall time (14 of 17
minutes): each builds a fixture, loads the native runtime and generates the
same tokens twice to compare them bit for bit, and the worst runs that on
the CPU backend, where every CUDA kernel is emulated. They are worth having
and not worth waiting for on every edit, so they are marked `slow` and
skipped unless asked for.

    pytest                 # ~3 minutes, everything else
    pytest --run-slow      # the full suite
    pytest -n auto         # in parallel; combines with --run-slow
    pytest --shard 2/3     # the second of three parts, for CI's Linux jobs
"""

from __future__ import annotations

import argparse

import pytest


def parse_shard(value: str) -> tuple[int, int]:
    index, _, count = value.partition("/")
    if not (index.isdecimal() and count.isdecimal() and 1 <= int(index) <= int(count)):
        raise argparse.ArgumentTypeError(f"expected I/N with 1 <= I <= N, not {value!r}")
    return int(index), int(count)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="also run the tests marked `slow` (minutes each)",
    )
    parser.addoption(
        "--shard",
        type=parse_shard,
        default=(1, 1),
        metavar="I/N",
        help="run only the I-th of N parts of the collected tests",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: exhaustive parity test measured in minutes; needs --run-slow",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    index, count = config.getoption("--shard")
    if count > 1:
        # Dealt out in name order, so a file's slow tests, which sit together,
        # land in different parts, and every test lands in exactly one.
        names = sorted({item.nodeid for item in items})
        mine = set(names[index - 1 :: count])
        config.hook.pytest_deselected(
            items=[item for item in items if item.nodeid not in mine]
        )
        items[:] = [item for item in items if item.nodeid in mine]
    if config.getoption("--run-slow"):
        return
    skip = pytest.mark.skip(reason="slow: pass --run-slow to include it")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
