"""Пересчёт показателей README из результатов отдельных окон и траекторий."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sandpile import study

TABLES = Path(__file__).resolve().parents[1] / "output" / "tables"
WIDTH = 256
COEFFICIENTS = ["wl_c1", "wt_c1", "wl_c2", "wt_c2"]


def window_metrics(*, english=False):
    """Доступность, чувствительность к сдвигу и ошибка на броуновских траекториях."""
    rolling = pd.read_csv(TABLES / "rolling.csv.gz")
    coverage = study.availability(rolling)
    late = coverage.query("group == 'main' and part == 'late'")
    if english:
        print(f"Total windows across all series and lengths — {len(rolling)}")
        print("Estimate availability in the main group, steps 6,001–10,000 (%)")
    else:
        print(f"Всего окон по всем рядам и длинам — {len(rolling)}")
        print("Доступность оценок в основной группе на шагах 6001–10 000, %")
    print(late[["w", "n", "wl", "wt", "both"]].round(1).to_string(index=False))

    distances = pd.read_csv(TABLES / "distances.csv")
    shifts = study.compare_shifts(distances)
    paired = shifts.query("group == 'main' and w == @WIDTH and change != 'ref'")
    print(
        f"\nMedian absolute changes after shifting a {WIDTH}-step window"
        if english
        else f"\nМедианы абсолютных изменений при сдвиге окна длиной {WIDTH}"
    )
    print(
        paired[["change", "pairs", *COEFFICIENTS]].to_string(
            index=False, float_format="{:.4f}".format
        )
    )

    brownian = pd.read_csv(TABLES / "brownian.csv").query("w == @WIDTH")
    truth = pd.Series({"wl_c1": 0.5, "wt_c1": 0.5, "wl_c2": 0, "wt_c2": 0})
    error = brownian[COEFFICIENTS] - truth
    print(
        f"\nBrownian motion RMSE ({len(brownian)} paths, W = {WIDTH})"
        if english
        else f"\nRMSE на броуновском движении ({len(brownian)} траекторий, W = {WIDTH})"
    )
    rmse = np.sqrt(error.pow(2).mean())
    print(rmse.to_frame().T.to_string(index=False, float_format="{:.4f}".format))


def event_metrics(*, english=False):
    """Сравнение с контролем на одних и тех же рядах для обоих методов."""
    windows = pd.read_csv(TABLES / "event_windows.csv.gz")
    main = windows[(windows.w == WIDTH) & ~windows.name.str.endswith("_ns")]
    delta = study.event_deltas(main)
    medians = delta.groupby(["name", "kind"])[["wl_c2", "wt_c2"]].median()
    contrast = (medians.xs("event", level="kind") - medians.xs("control", level="kind")).dropna()
    counts = delta.kind.value_counts()
    print(
        f"\nWindow length {WIDTH}. Bursts — {counts['event']}, control times — {counts['control']}"
        if english
        else f"\nОкно {WIDTH} шагов. Всплесков — {counts['event']}, контрольных моментов — {counts['control']}"
    )
    summary = contrast.quantile([0.25, 0.5, 0.75]).T
    summary.columns = ["Q1", "Median" if english else "Медиана", "Q3"]
    summary["Below control" if english else "Ниже контроля"] = (contrast < 0).sum()
    print(summary.to_string(float_format="{:.4f}".format))
    # Сравниваем знаки до округления, поскольку часть оценок близка к нулю.
    negative = (contrast < 0).all(axis=1).sum()
    positive = (contrast > 0).all(axis=1).sum()
    opposite = (contrast.wl_c2 * contrast.wt_c2 < 0).sum()
    print(
        f"Series — {len(contrast)}. Both negative — {negative}, "
        f"opposite signs — {opposite}, both positive — {positive}."
        if english
        else f"Всего рядов — {len(contrast)}. Оба контраста отрицательны — {negative}, "
        f"знаки различаются — {opposite}, оба положительны — {positive}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recompute the metrics in the README.")
    parser.add_argument("--en", action="store_true", help="Print English labels")
    args = parser.parse_args()
    window_metrics(english=args.en)
    event_metrics(english=args.en)
