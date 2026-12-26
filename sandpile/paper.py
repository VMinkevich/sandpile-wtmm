"""Сборка статьи из сохранённых результатов без повторного запуска эксперимента."""

import argparse
import shutil
import subprocess
from base64 import b64decode
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "output" / "tables"


def _write(dest, stem, rows):
    text = "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)
    (dest / f"{stem}.tex").write_text(text + "\n", encoding="utf-8")


def export_tables(dest, *, english=False):
    """Форматируем ровно те сводки, которые отображены в ноутбуке."""

    def number(v, digits=3):
        value = f"{v:.{digits}f}"
        if not english:
            value = value.replace(".", "{,}")
        return f"${value}$"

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
                number(r.mean, 2),
                number(r.zero_pct, 1),
                int(r.max),
                r.split,
                number(r.gain, 2),
                number(r.tail_ac1, 2),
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
                number(r.wl, 1),
                number(r.wt, 1),
                number(r.concave, 1),
                number(r.wl_r2, 2),
                number(r.wt_r2, 2),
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
                *[number(v, 4) for v in [r.wl_c1, r.wt_c1, r.wl_c2, r.wt_c2]],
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
                number(r.event, 4),
                number(r.control, 4),
                number(r.contrast, 4),
                number(r.q25, 4),
                number(r.q75, 4),
                r.positive,
            ]
            for r in contrasts.itertuples()
        ],
    )
    _write(
        dest,
        "threshold",
        [
            [
                number(q * 100, 1),
                g.events.iloc[0],
                g.files.iloc[0],
                *[number(v, 4) for v in g.contrast],
            ]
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
                number(100 * r.zero, 1),
                number(r.wl_c1),
                number(r.wl_c2),
                number(r.wt_c1),
                number(r.wt_c2),
                number(r.wt_span) if r.wt_concave else "---",
            ]
            for r in presplit.itertuples()
            if r.name in ["BTW", "FE", "MA", "SFE"]
        ],
    )


def export_figures(dest, *, english=False):
    """Извлекаем векторные графики по именам, независимо от порядка ячеек."""
    name = "01_sandpile_en.ipynb" if english else "01_sandpile.ipynb"
    notebook = nbformat.read(ROOT / "notebooks" / name, as_version=4)
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            encoded = output.get("data", {}).get("application/pdf")
            if not encoded:
                continue
            name = output.metadata["name"]
            if not name.isidentifier():
                raise ValueError(f"Недопустимое имя графика {name!r}")
            (dest / f"{name}.pdf").write_bytes(b64decode(encoded))


def build_paper(compiler, *, english=False):
    """Все таблицы, рисунки и вспомогательные файлы живут только во время сборки."""
    stem = "sandpile-en" if english else "sandpile"
    target = ROOT / "output" / "pdf" / f"{stem}.pdf"
    with TemporaryDirectory(prefix="sandpile-") as directory:
        work = Path(directory)
        generated = work / "generated"
        generated.mkdir()
        export_tables(generated, english=english)
        export_figures(generated, english=english)
        source = shutil.copy(ROOT / "report" / f"{stem}.tex", work)
        subprocess.run([*compiler, source], cwd=work, check=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / target.name, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the paper from the saved analysis.")
    parser.add_argument("--en", action="store_true", help="Build the English edition")
    parser.add_argument("compiler", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    build_paper(args.compiler or ["tectonic"], english=args.en)
