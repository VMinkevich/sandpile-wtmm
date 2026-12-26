"""Проверка результатов проекта без повторного запуска долгих расчётов."""

from base64 import b64decode
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"


def table(stem):
    files = list((OUT / "tables").glob(f"{stem}.csv*"))
    assert len(files) == 1, (stem, files)
    return pd.read_csv(files[0])


def main():
    nb = nbformat.read(ROOT / "notebooks/01_sandpile.ipynb", as_version=4)
    nbformat.validate(nb)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert [c.execution_count for c in code] == list(range(1, len(code) + 1))
    outputs = [o for c in code for o in c.outputs]
    assert not any(o.output_type == "error" or o.get("name") == "stderr" for o in outputs)
    figures = [o for o in outputs if "image/png" in o.get("data", {})]
    n_images = len(figures)
    assert n_images == len({o.metadata["name"] for o in figures}) == 12
    for figure in figures:
        pdf_data = b64decode(figure.data["application/pdf"])
        assert pdf_data.startswith(b"%PDF-") and pdf_data.rstrip().endswith(b"%%EOF")
    for pdf in [OUT / "pdf/sandpile.pdf", OUT / "pdf/sandpile-notebook.pdf"]:
        data = pdf.read_bytes()
        assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF"), pdf.name

    inv, roll = table("inventory"), table("rolling")
    assert len(inv) == 39 and inv.n.sum() == 390_000 and inv.zero_n.sum() == 149_361
    assert len(roll) == 46_488 and not roll.duplicated(["name", "w", "t"]).any()
    assert (roll.t >= roll.w).all() and (roll.t <= 10_000).all()
    for method in ["wl", "wt"]:
        ok = roll[f"{method}_n_min"] >= 4
        for k in ["c1", "c2"]:
            assert np.array_equal(ok, np.isfinite(roll[f"{method}_{k}"]))
    tail = roll[(~roll.name.str.endswith("_ns")) & (roll.t >= 6000 + roll.w)]
    assert len(tail[tail.w == 128]) == 3872
    assert tail[tail.w == 256][["wt_c2", "wl_c2"]].notna().all().all()
    assert table("event_counts").events.sum() == 148
    assert len(table("episode_deltas")) == 805
    labels = table("labels")
    events = labels[(~labels.name.str.endswith("_ns")) & (labels.kind == "event")]
    assert len(events) == 116 and events.name.nunique() == 31
    assert (events.e > 8000).all() and (events.value > events.threshold).all()
    events_by_window = table("event_deltas")
    main = events_by_window[
        (events_by_window.w == 256) & ~events_by_window.name.str.endswith("_ns")
    ]
    assert (main.kind == "event").sum() == 116 and (main.kind == "control").sum() == 992
    metrics = ["wl_c1", "wl_c2", "wt_c1", "wt_c2"]
    per_file = main.groupby(["name", "kind"])[metrics].median()
    contrast = per_file.xs("event", level="kind") - per_file.xs("control", level="kind")
    expected = table("contrasts").query("w == 256").set_index("metric").loc[metrics, "contrast"]
    np.testing.assert_allclose(contrast.median(), expected, atol=1e-8)
    repeats = table("control_sensitivity")
    assert repeats.seed.nunique() == 20 and len(repeats) == 80
    assert (repeats.contrast < 0).all()
    print(f"Проверено ячеек кода: {len(code)}, рисунков: {n_images}, окон: {len(roll)}.")
    print("Таблицы, события, контрасты и контрольные выборки согласованы.")


if __name__ == "__main__":
    main()
