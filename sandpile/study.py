"""Дизайн эксперимента. Конец окна t соответствует срезу x[t-W:t] в Python."""

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .wavelets import features

WINDOWS = (128, 256, 512, 1024)
STEP = 32
BASE = ("BTW", "FE", "MA", "SFE")
METHODS = ("wl", "wt")
COEFS = ("wl_c1", "wl_c2", "wt_c1", "wt_c2")
SEED = 1729


def scan(series, widths=WINDOWS, step=STEP):
    """Все полные скользящие окна. Сохраняем и неудачные попытки оценивания."""
    rows = []
    for name, x in series.items():
        for w in widths:
            for t in range(w, len(x) + 1, step):
                v = x[t - w : t]
                rows.append(
                    dict(
                        name=name,
                        w=w,
                        t=t,
                        mean=v.mean(),
                        sd=v.std(),
                        zero=np.mean(v == 0),
                        **features(v, with_spectrum=True),
                    )
                )
    return pd.DataFrame(rows)


def write_table(frame, stem, directory="output/tables"):
    """Числовые таблицы в CSV. Большие таблицы сжимаем с постоянной меткой времени."""
    from pathlib import Path

    dest = Path(directory)
    dest.mkdir(exist_ok=True, parents=True)
    compress = len(frame) > 10_000
    file = dest / (stem + (".csv.gz" if compress else ".csv"))
    frame.to_csv(
        file,
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0} if compress else None,
    )


def availability(rolling):
    """Как часто на каждом масштабе есть минимум четыре положительные амплитуды."""
    rows = []
    for (ns, w), g in rolling.groupby([rolling.name.str.endswith("_ns"), "w"]):
        for part, h in [("all", g), ("late", g[g.t >= 6000 + w])]:
            ok = h[list(COEFS)].notna()
            rows.append(
                dict(
                    group="ns" if ns else "main",
                    w=w,
                    part=part,
                    n=len(h),
                    wl=100 * ok.wl_c1.mean(),
                    wt=100 * ok.wt_c1.mean(),
                    both=100 * ok.all(axis=1).mean(),
                    concave=100 * h.wt_concave.mean(),
                    wl_r2=h.wl_r2.median(),
                    wt_r2=h.wt_r2.median(),
                )
            )
    return pd.DataFrame(rows)


def stability(series, rolling):
    """Сравнение на общих парах. Все четыре окна, включая эталонное, внутри 6001–10000."""
    late = rolling[rolling.t >= 6000 + max(WINDOWS) + STEP].copy()
    ref = late[late.w == max(WINDOWS)].set_index(["name", "t"])
    subset = late[late.t % 128 == 0]
    rows = []
    for row in subset.itertuples():
        x, t, w = series[row.name], row.t, row.w
        record = dict(name=row.name, t=t, w=w)
        for label, other in [
            ("shift1", features(x[t - w - 1 : t - 1])),
            ("shift32", features(x[t - w - 32 : t - 32])),
            ("ref", ref.loc[(row.name, t)]),
        ]:
            for key in COEFS:
                record[f"{label}_{key}"] = abs(getattr(row, key) - other[key])
        rows.append(record)
    return pd.DataFrame(rows)


def compare_shifts(distances):
    """Для каждого критерия берём медиану индивидуальных медиан рядов."""
    rows = []
    for (ns, w), g in distances.groupby([distances.name.str.endswith("_ns"), "w"]):
        for label in ["shift1", "shift32", "ref"]:
            cols = [f"{label}_{key}" for key in COEFS]
            valid = g.dropna(subset=cols)
            stat = valid.groupby("name")[cols].median()
            med = stat.median()
            rows.append(
                dict(
                    group="ns" if ns else "main",
                    w=w,
                    change=label,
                    n=len(g),
                    pairs=len(valid),
                    series=len(stat),
                    **{k: med[c] for k, c in zip(COEFS, cols, strict=True)},
                )
            )
    return pd.DataFrame(rows)


def mark_events(x, q=0.99, silence=64):
    """Индексы событий и допустимых контрольных моментов, с нуля, порог по 6001–8000."""
    threshold = np.quantile(x[6000:8000], q, method="higher")
    hit = x > threshold
    past = np.r_[0, np.cumsum(hit)]
    t = np.arange(8000, len(x))
    eligible = t[past[t] - past[t - silence] == 0]
    return threshold, eligible[hit[eligible]], eligible[~hit[eligible]]


def catalogue(series, q=0.99, silence=64, n_controls=32, seed=SEED):
    """Случайные контрольные моменты в рядах с событиями. Выбор без повторений."""
    rng = np.random.default_rng(seed)
    summary, labels = [], []
    for name, x in series.items():
        u, actual, pool = mark_events(x, q, silence)
        controls = rng.choice(
            pool, size=min(len(pool), n_controls) if len(actual) else 0, replace=False
        )
        summary.append(
            dict(
                name=name,
                q=q,
                threshold=u,
                exceedances=(x[8000:] > u).sum(),
                events=len(actual),
                eligible_controls=len(pool),
            )
        )
        for kind, moments in [("event", actual), ("control", controls)]:
            for t in moments:
                labels.append(dict(name=name, q=q, kind=kind, e=t + 1, threshold=u, value=x[t]))
    return pd.DataFrame(summary), pd.DataFrame(labels)


def event_windows(series, labels, widths=(128, 256, 512), profile=True):
    """gap=0 означает последний отсчёт перед событием, gap=W — соседнее раннее окно."""
    rows = []
    for row in labels.itertuples():
        x = series[row.name]
        for w in widths:
            gaps = (256, 192, 128, 64, 32, 16, 8, 0) if profile and w == 256 else (w, 0)
            for gap in gaps:
                t = row.e - 1 - gap
                v = x[t - w : t]
                rows.append(
                    dict(
                        name=row.name,
                        kind=row.kind,
                        e=row.e,
                        w=w,
                        gap=gap,
                        mean=v.mean(),
                        sd=v.std(),
                        **features(v, with_spectrum=True),
                    )
                )
    return pd.DataFrame(rows)


def event_deltas(windows):
    """Одна разность на пару окон. Для сравнения методов требуется общая опора."""
    keys = ["name", "kind", "e", "w"]
    cols = list(COEFS) + ["mean", "sd"]
    near = windows[windows.gap == 0].set_index(keys)[cols]
    far = windows[windows.gap == windows.w].set_index(keys)[cols]
    return (near - far).dropna().reset_index()


def event_contrasts(delta, ns=False):
    """Разности медиан по типу момента внутри каждого ряда, затем сводка по файлам."""
    sub = delta[delta.name.str.endswith("_ns") == ns]
    med = sub.groupby(["w", "name", "kind"])[[*COEFS, "mean", "sd"]].median()
    if not len(med):
        return pd.DataFrame()
    evt = med.xs("event", level="kind")
    ctl = med.xs("control", level="kind")
    by_file = (evt - ctl).dropna()
    rows = []
    for w, frame in by_file.groupby(level="w"):
        for key in COEFS:
            x = frame[key]
            rows.append(
                dict(
                    w=w,
                    metric=key,
                    files=len(x),
                    event=evt.loc[x.index, key].median(),
                    control=ctl.loc[x.index, key].median(),
                    contrast=x.median(),
                    q25=x.quantile(0.25),
                    q75=x.quantile(0.75),
                    positive=int((x > 0).sum()),
                )
            )
    return pd.DataFrame(rows)


def sensitivity(series, quantiles=(0.975, 0.99, 0.995)):
    """Основное окно и несколько уровней порога, одинаковое правило разметки."""
    rows = []
    for q in quantiles:
        counts, lab = catalogue(series, q)
        lab = lab[~lab.name.str.endswith("_ns")]
        contrasts = event_contrasts(event_deltas(event_windows(series, lab, (256,), False)))
        contrasts["q"] = q
        contrasts["events"] = counts.loc[~counts.name.str.endswith("_ns"), "events"].sum()
        rows.append(contrasts)
    return pd.concat(rows, ignore_index=True)


def brownian_control(repeats=200):
    """Независимые траектории при каждом W. Для броуновского движения c1=1/2, c2=0."""
    rng = np.random.default_rng(SEED)
    rows = []
    for w in WINDOWS:
        for i in range(repeats):
            x = np.cumsum(rng.standard_normal(w))
            rows.append(dict(w=w, run=i, **features(x)))
    return pd.DataFrame(rows)


def masking_control(repeats=100):
    """На одной и той же траектории меняется только бернуллиевская маска наблюдения."""
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(repeats):
        # Постоянная положительная подложка и коррелированные флуктуации AR(1).
        v = lfilter([np.sqrt(1 - 0.9**2)], [1.0, -0.9], rng.normal(size=612))[100:] + 5
        u = rng.random(len(v))
        for p in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
            x = v * (u < p)
            rows.append(dict(run=i, p=p, **features(x)))
    return pd.DataFrame(rows)


def scale_sensitivity(series):
    """Сдвиг диапазона на октаву и изменение радиуса связи, те же окна W=512."""
    from .wavelets import estimate, leaders, skeleton

    rows = []
    for name, x in series.items():
        for t in range(6656, len(x) + 1, 256):
            v = x[t - 512 : t]
            wl, wt = leaders(v, 5), skeleton(v, 5)[::2]
            for label, levels in [("wl", wl), ("wt", wt)]:
                baseline = estimate(levels[:4])
                other = estimate(levels[1:5])
                alt = estimate(skeleton(v, link_radius=1.0)[::2]) if label == "wt" else {}
                rows.append(
                    dict(
                        name=name,
                        t=t,
                        method=label,
                        c1=baseline["c1"],
                        c2=baseline["c2"],
                        coarse_c1=other["c1"],
                        coarse_c2=other["c2"],
                        radius_c1=alt.get("c1", np.nan),
                        radius_c2=alt.get("c2", np.nan),
                    )
                )
    return pd.DataFrame(rows)


def episodes(series):
    """Все максимальные серии X>0. Исключаем незаконченные при ранжировании по массе."""
    rows = []
    for name, x in series.items():
        edges = np.diff(np.r_[0, x > 0, 0].astype(int))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
            rows.append(
                dict(
                    name=name,
                    e=a + 1,
                    end=b,
                    duration=b - a,
                    mass=x[a:b].sum(),
                    closed=(a > 0 and b < len(x)),
                )
            )
    frame = pd.DataFrame(rows)
    closed = frame[frame.closed]
    cutoff = closed.groupby("name").mass.quantile(0.95, interpolation="higher")
    frame["threshold"] = frame.name.map(cutoff)
    frame["large"] = frame.closed & (frame.mass >= frame.threshold)
    frame["kind"] = "episode"
    return frame


def pre_split(series, info, w=512):
    """Два непересекающихся окна до разреза для иллюстрации динамики режима."""
    rows = []
    for row in info.itertuples():
        x = series[row.name]
        for gap in [w, 0]:
            t = row.split - gap
            v = x[t - w : t]
            rows.append(
                dict(
                    name=row.name,
                    t=t,
                    gap=gap,
                    w=w,
                    zero=np.mean(v == 0),
                    **features(v, with_spectrum=True),
                )
            )
    return pd.DataFrame(rows)


def phase_curve(series, w=256):
    """Проверка роли фазы децимации, четыре правые границы в каждом ряду."""
    rows = []
    for name, x in series.items():
        for t in (7680, 8320, 8960, 9600):
            ref = features(x[t - w : t])
            for h in range(1, 33):
                other = features(x[t - w - h : t - h])
                rows.append(dict(name=name, t=t, h=h, **{k: abs(ref[k] - other[k]) for k in COEFS}))
    return pd.DataFrame(rows)


def spectrum_pairs(windows):
    """Сравнение размаха α только для пар с монотонной α(q) в обоих окнах."""
    sub = windows[(windows.w == 256) & windows.gap.isin([0, 256])].copy()
    sub["span"] = sub.wt_span.where(sub.wt_concave == 1)
    pairs = sub.pivot(index=["name", "kind", "e"], columns="gap", values="span")
    return (pairs[0] - pairs[256]).rename("change").reset_index()


def shift_summary(ranges):
    """Чувствительность к сдвигу октав и уменьшению радиуса привязки максимумов."""
    sub = ranges[~ranges.name.str.endswith("_ns")].copy()
    for col in ("c1", "c2"):
        for test in ("coarse", "radius"):
            sub[f"d_{test}_{col}"] = abs(sub[col] - sub[f"{test}_{col}"])
    return sub.groupby("method").median(numeric_only=True).reset_index()


def control_sensitivity(series, delta, repetitions=20):
    """Фиксируем реальные всплески и меняем только случайный выбор контрольных моментов."""
    events = delta[(delta.kind == "event") & (delta.w == 256) & ~delta.name.str.endswith("_ns")]
    # Разные выборки могут включать один контроль. Повторный расчёт ему не нужен.
    samples = []
    for seed in range(SEED, SEED + repetitions):
        _, labels = catalogue(series, seed=seed)
        controls = labels[(labels.kind == "control") & ~labels.name.str.endswith("_ns")]
        samples.append(controls[["name", "kind", "e"]].assign(seed=seed))
    joint = pd.concat(samples, ignore_index=True)
    unique = joint.drop_duplicates(["name", "e"])
    stats = event_deltas(event_windows(series, unique, widths=(256,), profile=False))
    pool = joint.merge(stats, on=["name", "kind", "e"], validate="many_to_one")
    rows = []
    for seed, sample in pool.groupby("seed"):
        result = event_contrasts(pd.concat([events, sample], ignore_index=True))
        rows.append(result.assign(seed=seed))
    return pd.concat(rows, ignore_index=True)
