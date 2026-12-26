from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sandpile import data, study


def test_break():
    x = np.r_[np.zeros(40), np.full(15, 5)]
    s, gain = data.split_level(x)
    assert s == 40 and np.isclose(gain, 1)


def test_runs():
    np.testing.assert_array_equal(data.run_lengths([True, True, False, True]), [2, 1])
    ep = study.episodes({"x": np.array([3, 0, 2, 1, 0, 3])})
    assert ep.closed.tolist() == [False, True, False]
    assert ep.duration.tolist() == [1, 2, 1]
    assert ep.mass.tolist() == [3, 3, 3]


def test_declustering_and_training_only():
    x = np.zeros(10000)
    x[6000:8000] = 2
    x[[8000, 8001, 8065, 8130]] = 10
    threshold, idx, controls = study.mark_events(x, silence=64)
    assert threshold == 2
    np.testing.assert_array_equal(idx, [8000, 8130])
    assert np.all(x[controls] <= threshold)
    x[8100:] = 100
    assert study.mark_events(x)[0] == threshold


def test_no_event_or_future_in_features():
    x = np.random.default_rng(32).normal(size=1024)
    other = x.copy()
    other[800:] += 1e5
    lab = pd.DataFrame([dict(name="x", e=801, kind="event")])
    a, b = [study.event_windows({"x": s}, lab, (256,)) for s in [x, other]]
    pd.testing.assert_frame_equal(a, b)
    assert np.isclose(a.iloc[-1]["mean"], x[544:800].mean())
    assert np.isclose(a.iloc[0]["mean"], x[288:544].mean())


def test_scan_bounds():
    x = np.arange(322.0)
    g = study.scan({"x": x}, (128, 256), 32)
    assert g[g.w == 128].t.tolist() == list(range(128, 321, 32))
    assert np.isclose(g.iloc[-1]["mean"], x[64:320].mean())


def test_load_data_checks_manifest(tmp_path):
    """Проверка загрузки и сверки с манифестом на искусственном ряду из 10 000 шагов."""
    raw = tmp_path / "raw"
    raw.mkdir()
    sample = raw / "example.csv"
    values = np.arange(10_000) % 7
    np.savetxt(sample, values, fmt="%d")
    digest = sha256(sample.read_bytes()).hexdigest()
    (tmp_path / "manifest.csv").write_text(f"file,sha256\nexample.csv,{digest}\n")
    np.testing.assert_array_equal(data.load_data(raw)["example"], values)

    values[2] += 1
    np.savetxt(sample, values, fmt="%d")
    with pytest.raises(ValueError, match=r"manifest\.csv"):
        data.load_data(raw)


def test_data_and_catalogue():
    raw = Path(__file__).resolve().parents[1] / "data" / "raw"
    if not any(raw.glob("*.csv")):
        pytest.skip("Для проверки каталога нужны 39 исходных CSV в data/raw")
    d = data.load_data(raw)
    assert len(d) == 39
    assert sum((x == 0).sum() for x in d.values()) == 149361
    counts, lab = study.catalogue(d)
    assert counts.events.sum() == 148
    assert counts.loc[~counts.name.str.endswith("_ns"), "events"].sum() == 116
    assert not lab.duplicated(["name", "e"]).any()
    assert data.split_level(d["BTW"])[0] == 5405
    assert np.all(d["BTW"][:4353] == d["FE"][:4353])
