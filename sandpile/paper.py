"""Сборка статьи из сохранённых результатов без повторного запуска эксперимента."""

import shutil
import subprocess
import sys
from base64 import b64decode
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "output" / "tables"
NOTEBOOK = ROOT / "notebooks" / "01_sandpile.ipynb"


def _num(v, digits=3):
    return "$" + f"{v:.{digits}f}".replace(".", "{,}") + "$"


def _write(dest, stem, rows):
    text = "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)
    (dest / f"{stem}.tex").write_text(text + "\n", encoding="utf-8")


def export_tables(dest):
    """Форматируем ровно те сводки, которые отображены в ноутбуке."""
    info = pd.read_csv(TABLES / "inventory.csv")
    counts = pd.read_csv(TABLES / "event_counts.csv")
    coverage = pd.read_csv(TABLES / "coverage.csv")
    shifts = pd.read_csv(TABLES / "shifts.csv")
    contrasts = pd.read_csv(TABLES / "contrasts.csv")
    thresholds = pd.read_csv(TABLES / "thresholds.csv")
    presplit = pd.read_csv(TABLES / "pre_split.csv")
    data = info.merge(counts, on="name", validate="one_to_one")
    _write(
        dest,
        "inventory",
        [
            [
                r"\textsf{" + r.name.replace("_", r"\_") + "}",
                _num(r.mean, 2),
                _num(r.zero_pct, 1),
                int(r.max),
                r.split,
                _num(r.gain, 2),
                _num(r.tail_ac1, 2),
                int(r.threshold),
                r.events,
            ]
            for r in data.itertuples()
        ],
    )
    _write(
        dest,
        "coverage",
        [
            [
                r.w,
                r.n,
                _num(r.wl, 1),
                _num(r.wt, 1),
                _num(r.concave, 1),
                _num(r.wl_r2, 2),
                _num(r.wt_r2, 2),
            ]
            for r in coverage[coverage.group == "main"].itertuples()
            if r.part == "all"
        ],
    )
    _write(
        dest,
        "stability",
        [
            [
                r.w,
                r.change[5:],
                f"{r.pairs}/{r.n}",
                *[_num(v, 4) for v in [r.wl_c1, r.wt_c1, r.wl_c2, r.wt_c2]],
            ]
            for r in shifts.itertuples()
            if r.group == "main" and r.change.startswith("shift")
        ],
    )
    labels = {"wl_c1": "$c_1$", "wl_c2": "$c_2$", "wt_c1": r"$\tau'(0)$", "wt_c2": r"$\tau''(0)$"}
    _write(
        dest,
        "event",
        [
            [
                r.w,
                labels[r.metric],
                r.files,
                _num(r.event, 4),
                _num(r.control, 4),
                _num(r.contrast, 4),
                _num(r.q25, 4),
                _num(r.q75, 4),
                r.positive,
            ]
            for r in contrasts.itertuples()
        ],
    )
    _write(
        dest,
        "threshold",
        [
            [_num(q * 100, 1), g.events.iloc[0], g.files.iloc[0], *[_num(v, 4) for v in g.contrast]]
            for q, g in thresholds.groupby("q")
        ],
    )
    _write(
        dest,
        "presplit",
        [
            [
                r.name,
                r.t,
                _num(100 * r.zero, 1),
                _num(r.wl_c1),
                _num(r.wl_c2),
                _num(r.wt_c1),
                _num(r.wt_c2),
                _num(r.wt_span) if r.wt_concave else "---",
            ]
            for r in presplit.itertuples()
            if r.name in ["BTW", "FE", "MA", "SFE"]
        ],
    )


def export_figures(dest):
    """Извлекаем векторные графики по именам, независимо от порядка ячеек."""
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            encoded = output.get("data", {}).get("application/pdf")
            if not encoded:
                continue
            name = output.metadata["name"]
            if not name.isidentifier():
                raise ValueError(f"Недопустимое имя графика {name!r}")
            (dest / f"{name}.pdf").write_bytes(b64decode(encoded))


def build_paper(compiler):
    """Все таблицы, рисунки и вспомогательные файлы живут только во время сборки."""
    target = ROOT / "output" / "pdf" / "sandpile.pdf"
    with TemporaryDirectory(prefix="sandpile-") as directory:
        work = Path(directory)
        generated = work / "generated"
        generated.mkdir()
        export_tables(generated)
        export_figures(generated)
        source = shutil.copy(ROOT / "report" / "sandpile.tex", work)
        subprocess.run([*compiler, source], cwd=work, check=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / target.name, target)


if __name__ == "__main__":
    build_paper(sys.argv[1:] or ["tectonic"])
