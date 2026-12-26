"""Проверка определений через независимые прямые расчёты и инварианты."""

from itertools import pairwise

import numpy as np
import pytest

from sandpile import wavelets as w


@pytest.fixture
def signal():
    return np.random.default_rng(42).standard_normal(512).cumsum()


def test_filters():
    assert np.isclose(w.LOW.sum(), 1)
    assert np.isclose(w.HIGH.sum(), 0)
    assert np.isclose(w.HIGH @ np.arange(4), 0)
    assert np.isclose(w.HIGH @ w.LOW, 0)
    for a in [1, np.sqrt(2), 4, 8]:
        k = w.mexican_hat(a)
        assert np.isclose(abs(k).sum(), 1)
        assert np.isclose(k.sum(), 0)
        assert np.allclose(k, k[::-1])


def test_leaders_by_enumeration(signal):
    # Перебор всех потомков трёх соседних интервалов, без рекурсии максимумов.
    x = signal
    details = []
    for _ in range(4):
        blocks = np.lib.stride_tricks.sliding_window_view(x, 4)[::2]
        details.append(abs(blocks @ w.HIGH))
        x = blocks @ w.LOW
    for j, level in enumerate(w.leaders(signal)):
        direct = []
        for k in range(1, len(details[j]) - 1):
            values = [
                d[(k - 1) * 2 ** (j - i) : (k + 2) * 2 ** (j - i)]
                for i, d in enumerate(details[: j + 1])
            ]
            direct.append(max(max(v) for v in values))
        assert np.allclose(level.amplitude, direct)


@pytest.mark.parametrize("x", [np.zeros(256), np.ones(512), np.arange(256.0)])
def test_no_spurious_scaling(x):
    out = w.features(x, with_spectrum=True)
    for k in ("wl_c1", "wl_c2", "wt_c1", "wt_c2", "wt_span"):
        assert np.isnan(out[k])


def test_lineage_and_suprema(signal):
    levels = w.skeleton(signal)
    assert len(levels) == 7
    for lower, upper in pairwise(levels):
        p = upper.parent
        assert len(np.unique(p)) == len(p) > 0
        assert np.all(abs(lower.pos[p] - upper.pos) <= 1.5 * upper.scale)
        k = w.mexican_hat(upper.scale)
        peaks = abs(np.correlate(signal, k, "valid")[upper.pos - len(k) // 2])
        np.testing.assert_allclose(upper.amplitude, np.maximum(lower.amplitude[p], peaks))


def test_exact_partition_function():
    # Синтетическое дерево с числом линий 64/a и амплитудой a^0.7.
    levels = []
    for a in [1, 2, 4, 8]:
        n = 64 // a
        levels.append(w.Level(np.arange(n), np.full(n, a**0.7), a))
    sp = w.spectrum(levels)
    assert np.allclose(sp["tau"], 0.7 * sp["q"] - 1)
    assert np.allclose(sp["alpha"], 0.7)
    assert np.allclose(sp["f"], 1.0)
    assert sp["concave"]


def test_derivatives_and_cumulants(signal):
    levels = w.skeleton(signal)[::2]
    h = 1e-4
    sp = w.spectrum(levels, np.array([-h, 0.0, h]))
    out = w.estimate(levels)
    assert np.isclose(sp["alpha"][1], out["c1"])
    assert np.isclose((sp["alpha"][2] - sp["alpha"][0]) / (2 * h), out["c2"])
    assert np.isclose(sp["f"][1], -sp["tau"][1])


def test_affine_invariance(signal):
    a, b = w.features(signal), w.features(4 * signal + 3)
    for key in ["wl_c1", "wl_c2", "wt_c1", "wt_c2"]:
        assert np.isclose(a[key], b[key])


def test_min_count():
    lev = w.leaders(np.arange(128.0) ** 2)
    assert len(lev[-1].pos) == 4
    assert np.isnan(w.estimate(lev, min_count=5)["c1"])
