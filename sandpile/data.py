"""Проверка данных и описательные статистики. Нумерация в таблицах с единицы."""

from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import correlate, welch


def load_data(directory="data/raw", *, check=True):
    """Читаем без заголовка. Пропуски, лишние столбцы и смена данных требуют проверки."""
    directory = Path(directory)
    series, hashes = {}, {}
    for path in sorted(directory.glob("*.csv")):
        values = pd.read_csv(path, header=None, skip_blank_lines=False)
        if values.shape != (10_000, 1):
            raise ValueError(f"{path}: размер {values.shape}, ожидалось (10000, 1)")
        x = values.to_numpy(dtype=float).ravel()
        if not (np.isfinite(x).all() and (x >= 0).all() and (x == np.floor(x)).all()):
            raise ValueError(f"{path}: требуются конечные неотрицательные целые")
        series[path.stem] = x
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    if not series:
        raise FileNotFoundError(f"В {directory} нет рядов")
    manifest = directory.parent / "manifest.csv"
    if check and hashes != pd.read_csv(manifest, index_col="file").sha256.to_dict():
        raise ValueError("Набор файлов или их контрольные суммы отличаются от manifest.csv")
    return series


def acf(x, lags=1):
    """Выборочная ACF с общим знаменателем, без поправки на число пар."""
    y = x - x.mean()
    if not np.any(y):
        return np.full(lags + 1, np.nan)
    r = correlate(y, y, mode="full")[len(y) - 1 :][: lags + 1]
    return r / r[0]


def run_lengths(mask):
    """Длины всех серий True с учётом обоих краёв."""
    diff = np.diff(np.r_[0, mask, 0].astype(int))
    return np.flatnonzero(diff == -1) - np.flatnonzero(diff == 1)


def split_level(x):
    """Ретроспективный разрез после s наблюдений, максимизирующий выигрыш в SSE."""
    n = len(x)
    s = np.arange(1, n)
    between = n * np.cumsum(x - x.mean())[:-1] ** 2 / (s * (n - s))
    i = between.argmax()
    return int(i + 1), between[i] / np.sum((x - x.mean()) ** 2)


def describe(series):
    """Полная статистика, включая поздний отрезок и длины нулевых участков."""
    rows = []
    for name, x in series.items():
        s, gain = split_level(x)
        zeros = run_lengths(x == 0)
        runs = run_lengths(x > 0)
        tail = x[6000:]
        rows.append(
            dict(
                name=name,
                family=name.split("_")[0],
                ns=name.endswith("_ns"),
                n=len(x),
                missing=np.isnan(x).sum(),
                unique=np.unique(x).size,
                zero_n=(x == 0).sum(),
                zero_pct=100 * np.mean(x == 0),
                mean=x.mean(),
                std=x.std(ddof=1),
                min=x.min(),
                median=np.median(x),
                q95=np.quantile(x, 0.95),
                q99=np.quantile(x, 0.99),
                max=x.max(),
                first=int(np.flatnonzero(x)[0] + 1),
                last_zero=int(np.flatnonzero(x == 0)[-1] + 1),
                max_zero_run=zeros.max(),
                active_runs=len(runs),
                longest_active=runs.max(),
                split=s,
                gain=gain,
                before=x[:s].mean(),
                after=x[s:].mean(),
                tail_mean=tail.mean(),
                tail_std=tail.std(ddof=1),
                tail_ac1=acf(tail)[1],
                tail_zero_pct=100 * np.mean(tail == 0),
                full_ac1=acf(x)[1],
            )
        )
    return pd.DataFrame(rows)


def common_prefixes(series):
    """Совпавшее начало может быть информативным, если в нём встречаются всплески."""
    pairs = []
    for a, b in combinations(series, 2):
        x, y = series[a], series[b]
        dif = np.flatnonzero(x != y)
        n = int(dif[0]) if len(dif) else len(x)
        pairs.append((a, b, n, np.count_nonzero(x[:n]), n == len(x)))
    return pd.DataFrame(pairs, columns=["left", "right", "prefix", "nonzero", "same"])


def block_stats(series, size=250):
    """Блоки с непересекающимися наблюдениями для карты активности."""
    rows = []
    for name, x in series.items():
        for i in range(0, len(x), size):
            v = x[i : i + size]
            rows.append((name, i + len(v), v.mean(), v.std(), np.mean(v > 0), v.max()))
    return pd.DataFrame(rows, columns=["name", "end", "mean", "sd", "active", "max"])


def dependence(x):
    """Локальный спектр Уэлча и ACF на отрезке 6001–10000."""
    tail = x[6000:]
    f, p = welch(tail, fs=1.0, nperseg=512, noverlap=256, detrend="constant")
    return acf(tail, 60), f[1:], p[1:]
