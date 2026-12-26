"""Проверка результатов проекта без повторного запуска долгих расчётов."""

import re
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


def check_edition(notebook, suffix):
    """Check each edition and return the displayed data without translated headings."""
    nb = nbformat.read(ROOT / "notebooks" / notebook, as_version=4)
    nbformat.validate(nb)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code) == 23
    assert [c.execution_count for c in code] == list(range(1, len(code) + 1))
    outputs = [o for c in code for o in c.outputs]
    assert not any(o.output_type == "error" or o.get("name") == "stderr" for o in outputs)
    figures = [o for o in outputs if "image/png" in o.get("data", {})]
    n_images = len(figures)
    assert n_images == len({o.metadata["name"] for o in figures}) == 12
    for figure in figures:
        pdf_data = b64decode(figure.data["application/pdf"])
        assert pdf_data.startswith(b"%PDF-") and pdf_data.rstrip().endswith(b"%%EOF")
        name = figure.metadata["name"]
        if name in {"phase", "contrast"}:
            png = OUT / "figures" / f"{name}{suffix}.png"
            assert png.read_bytes() == b64decode(figure.data["image/png"]), png.name
    for stem in ["sandpile", "sandpile-notebook"]:
        pdf = OUT / "pdf" / f"{stem}{suffix}.pdf"
        data = pdf.read_bytes()
        assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF"), pdf.name

    # Only the headers differ between the two languages in the displayed tables.
    tables = [
        o.data["text/html"].split("<tbody>")[1].split("</tbody>")[0]
        for o in outputs
        if "text/html" in o.get("data", {})
    ]
    assert len(tables) == 28
    numbers = []
    for output in outputs:
        if output.output_type == "stream":
            # A different Python patch release does not change the study design.
            text = "\n".join(
                line for line in output.text.splitlines() if not line.startswith("Python ")
            )
        elif set(output.data) == {"text/plain"}:
            text = output.data["text/plain"]
        else:
            continue
        numbers.append(re.findall(r"[-+]?\d+(?:[.,]\d+)*", text))
    return [c.cell_type for c in nb.cells], [o.metadata.name for o in figures], tables, numbers


def main():
    ru = check_edition("01_sandpile.ipynb", "")
    en = check_edition("01_sandpile_en.ipynb", "-en")
    assert ru == en, "Notebook structures, figure names or numerical outputs differ"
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
    print(f"RU / EN · 23 code cells and 12 figures per notebook · {len(roll):,} windows.")
    print("Проверки пройдены для обеих версий. All checks passed for both editions.")


if __name__ == "__main__":
    main()
