"""Два мультифрактальных анализа в одном окне. Все масштабы идут от мелких к крупным."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import find_peaks
from scipy.special import logsumexp

SCALES = np.array([2, 4, 8, 16])
Q = np.linspace(-2, 2, 41)
# Фильтры db2 для скалярного произведения с блоком, нормировка L1 (сумма low = 1).
R = np.sqrt(3)
LOW = np.array([1 + R, 3 + R, 3 - R, 1 - R]) / 8
HIGH = LOW[::-1] * [1, -1, 1, -1]


@dataclass
class Level:
    """Объекты до логарифмирования и координаты центров или индексы блоков."""

    pos: np.ndarray
    amplitude: np.ndarray
    scale: float
    exposure: float = 1.0  # доля положений с полной поддержкой фильтра WTMM
    parent: np.ndarray | None = None  # индекс в предыдущем уровне WTMM


def _tolerance(v):
    """Защита от остатка округления фильтра даже при ненулевом постоянном уровне."""
    return max(1e-10 * np.ptp(v), 64 * np.finfo(float).eps * np.max(np.abs(v)))


def leaders(x, depth=4):
    """Лидер на 3λ. Сначала объединяем два дочерних дерева, затем три соседних блока."""
    v = np.asarray(x, dtype=float)
    tol = _tolerance(v)
    levels = []
    for j in range(1, depth + 1):
        if len(v) < 4:
            raise ValueError("Недостаточная длина для выбранной глубины db2")
        detail = np.abs(np.correlate(v, HIGH, "valid")[::2])
        v = np.correlate(v, LOW, "valid")[::2]
        detail[detail <= tol] = 0.0
        if j == 1:
            tree = detail
        else:
            children = tree[: 2 * len(detail)].reshape(-1, 2)
            tree = np.maximum(detail, children.max(axis=1))
        value = np.maximum.reduce([tree[:-2], tree[1:-1], tree[2:]])
        levels.append(Level(np.arange(1, 1 + len(value)), value, 2**j))
    return levels


@lru_cache(maxsize=32)
def mexican_hat(a):
    """Вторая производная гауссиана с обратным знаком. Дискретно убираем DC."""
    r = int(np.ceil(4 * a))
    u = np.arange(-r, r + 1) / a
    kernel = (1 - u**2) * np.exp(-(u**2) / 2)
    kernel -= kernel.mean()
    return kernel / np.abs(kernel).sum()


def _link(pos, sign, prev, prev_sign, radius):
    """Каждый максимум претендует на ближайший одноимённый. Один предок на линию."""
    choice = np.full(pos.size, -1, dtype=int)
    for polarity in [-1, 1]:
        ids = np.flatnonzero(prev_sign == polarity)
        now = np.flatnonzero(sign == polarity)
        if not len(ids) or not len(now):
            continue
        p = prev[ids]
        loc = p.searchsorted(pos[now])
        left, right = np.maximum(loc - 1, 0), np.minimum(loc, len(ids) - 1)
        use_left = np.abs(pos[now] - p[left]) <= np.abs(pos[now] - p[right])
        choice[now] = ids[np.where(use_left, left, right)]
    use = np.flatnonzero(choice >= 0)
    distance = np.abs(pos[use] - prev[choice[use]])
    # При конфликте выигрывают ближайший, затем левый. Остальные линии обрываются.
    order = np.lexsort((use, distance, choice[use]))
    order = order[distance[order] <= radius]
    winners = use[order]
    if len(winners):
        winners = np.sort(winners[np.r_[True, np.diff(choice[winners]) != 0]])
    return winners, choice[winners]


def skeleton(x, depth=4, link_radius=1.5):
    """WTMM с полушагами по октавам. Учитываем только линии от мельчайшего масштаба."""
    v = np.asarray(x, dtype=float)
    tol = _tolerance(v)
    out = []
    prev_sign = None
    for k in range(2 * depth - 1):
        a = 2 ** (k / 2)
        kernel = mexican_hat(a)
        r = len(kernel) // 2
        if len(v) <= 2 * r + 2:
            raise ValueError("Слишком короткое окно для масштаба WTMM")
        coeff = np.correlate(v, kernel, "valid")
        peaks = find_peaks(np.abs(coeff), height=(max(tol, 1e-300), None))[0]
        pos, sign, amp = peaks + r, np.sign(coeff[peaks]), np.abs(coeff[peaks])
        parent = None
        if prev_sign is not None:
            prev = out[-1]
            keep, parent = _link(pos, sign, prev.pos, prev_sign, link_radius * a)
            pos, sign = pos[keep], sign[keep]
            amp = np.maximum(amp[keep], prev.amplitude[parent])
        prev_sign = sign
        out.append(Level(pos, amp, a, (len(coeff) - 2) / len(v), parent))
    return out


def _slope(x, y):
    """Наклон МНК со свободным членом по первой оси (скаляры или сразу все q)."""
    dx = x - x.mean()
    return dx @ y / (dx @ dx)


def _fit(x, y):
    b = _slope(x, y)
    dy = y - y.mean()
    ss = dy @ dy
    resid = dy - b * (x - x.mean())
    return float(b), float(1 - resid @ resid / ss) if ss > 1e-24 else np.nan


def log_stats(levels):
    """Положительные амплитуды, среднее и второй центральный момент логарифма."""
    logs = [np.log(z.amplitude[z.amplitude > 0]) for z in levels]
    m = np.array([v.mean() if len(v) else np.nan for v in logs])
    var = np.array([v.var() if len(v) else np.nan for v in logs])
    return logs, m, var


def estimate(levels, min_count=4):
    """Коэффициенты в окрестности q=0. Результат пропускаем целиком при нехватке опоры."""
    n = min(np.count_nonzero(z.amplitude > 0) for z in levels)
    if n < min_count:
        return dict(n_min=n, c1=np.nan, c2=np.nan, r1=np.nan, r2=np.nan)
    _, m, var = log_stats(levels)
    scale = np.log([z.scale for z in levels])
    c1, r1 = _fit(scale, m)
    c2, r2 = _fit(scale, var)
    return dict(n_min=n, c1=c1, c2=c2, r1=r1, r2=r2)


def spectrum(levels, q=Q, min_count=4):
    """WTMM. τ, α=τ' и f=qα−τ на конечной сетке. Проверяем монотонность α."""
    logs, _, _ = log_stats(levels)
    if min(map(len, logs)) < min_count:
        raise ValueError("Недостаточно линий для оценки спектра")
    log_z, moment = [], []
    for z, v in zip(levels, logs, strict=True):
        exponent = np.outer(q, v)
        norm = logsumexp(exponent, axis=1)
        log_z.append(norm - np.log(z.exposure))
        moment.append(np.exp(exponent - norm[:, None]) @ v)
    scale = np.log([z.scale for z in levels])
    tau = _slope(scale, np.array(log_z))
    alpha = _slope(scale, np.array(moment))
    return dict(
        q=q, tau=tau, alpha=alpha, f=q * alpha - tau, concave=bool(np.all(np.diff(alpha) <= 1e-9))
    )


def features(x, depth=4, link_radius=1.5, with_spectrum=False):
    """Два метода на одних данных. Промежуточные полуоктавы нужны для связи WTMM."""
    wl = leaders(x, depth)
    wt = skeleton(x, depth, link_radius)[::2]
    result = {"zero_leaders": np.mean(wl[0].amplitude == 0)}
    for method, levels in [("wl", wl), ("wt", wt)]:
        result.update({f"{method}_{k}": v for k, v in estimate(levels).items()})
    if with_spectrum:
        result.update(wt_span=np.nan, wt_f0=np.nan, wt_concave=np.nan)
        if np.isfinite(result["wt_c1"]):
            s = spectrum(wt, np.linspace(-2, 2, 17))
            result.update(
                wt_span=s["alpha"][0] - s["alpha"][-1],
                wt_f0=s["f"][8],
                wt_concave=float(s["concave"]),
            )
    return result
