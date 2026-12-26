"""Иллюстрации для ноутбука и векторные оригиналы для LaTeX."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from .data import dependence
from .study import BASE, COEFS
from .wavelets import leaders, log_stats, skeleton, spectrum

BLUE = "#18558A"
ORANGE = "#B85417"
TEAL = "#00796C"
PURPLE = "#75528D"
GRAY = "#50657A"
INK = "#162F46"
PALETTE = (BLUE, ORANGE, TEAL, PURPLE)
LABELS = (r"WL · $c_1$", r"WL · $c_2$", r"WTMM · $\tau'(0)$", r"WTMM · $\tau''(0)$")
_language = "ru"


def _label(ru, en):
    return en if _language == "en" else ru


def _coefficient_title(k):
    if k == 1:
        return _label("А   Первый коэффициент", "A   First coefficient")
    return _label("Б   Второй коэффициент", "B   Second coefficient")


def _methods():
    return [("wl", _label("Лидеры", "WL"), BLUE, "o"), ("wt", "WTMM", ORANGE, "s")]


def style(language="ru"):
    """Set plot language and typography for the current notebook kernel."""
    global _language
    if language not in {"ru", "en"}:
        raise ValueError(f"Unknown plot language {language!r}")
    _language = language
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.3,
            "axes.labelsize": 9.5,
            "text.color": "black",
            "axes.labelcolor": "black",
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#93A3B4",
            "axes.grid": True,
            "axes.axisbelow": True,
            "xtick.color": "black",
            "ytick.color": "black",
            "grid.color": "#DBE4EA",
            "grid.linewidth": 0.52,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "legend.handlelength": 1.8,
            "figure.dpi": 120,
            "savefig.dpi": 220,
            "pdf.fonttype": 42,
            "pdf.compression": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "lines.linewidth": 1.6,
            "lines.markersize": 4,
        }
    )


def finish(fig, stem):
    """Показываем PNG в Jupyter и сохраняем векторный оригинал в той же ячейке."""
    from IPython.core.pylabtools import print_figure
    from IPython.display import display

    pdf = print_figure(
        fig,
        fmt="pdf",
        dpi=mpl.rcParams["savefig.dpi"],
        pad_inches=0.04,
        metadata={"CreationDate": None, "Creator": "Sandpile / Python"},
    )
    png = print_figure(fig, fmt="png")
    if stem in {"phase", "contrast"}:
        suffix = _label("", "-en")
        preview = Path("output/figures") / f"{stem}{suffix}.png"
        preview.parent.mkdir(exist_ok=True, parents=True)
        preview.write_bytes(png)
    display(
        {"image/png": png, "application/pdf": pdf, "text/plain": repr(fig)},
        metadata={"name": stem},
        raw=True,
    )
    plt.close(fig)


def traces(series, info):
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 3.9), layout="constrained", sharex=True)
    for ax, name, color in zip(axes.flat, BASE, PALETTE, strict=True):
        x = series[name]
        s = info.set_index("name").loc[name, "split"]
        ax.plot(np.arange(1, len(x) + 1), x, lw=0.38, color=color, alpha=0.68, rasterized=True)
        ax.plot(np.arange(50, len(x), 100), x.reshape(-1, 100).mean(1), color=INK, lw=1.2)
        ax.axvline(s, ls="--", color=INK, lw=0.9)
        ax.set(
            title=f"{name}     s = {s}", xlim=(0, len(x)), ylim=(-x.max() * 0.03, x.max() * 1.025)
        )
        ax.set_xticks(np.arange(0, 10001, 2000))
    for ax in axes[-1]:
        ax.set_xlabel(_label("Шаг, t", "Step, t"))
    for ax in axes[:, 0]:
        ax.set_ylabel(_label("Активность", "Activity"))
    return fig


def heatmap(blocks):
    matrix = blocks.pivot(index="name", columns="end", values="active")
    cmap = LinearSegmentedColormap.from_list("active", ["#F5F6F7", "#B6DDD4", "#32958F", "#144B79"])
    fig, ax = plt.subplots(figsize=(8.1, 6.15), layout="constrained")
    im = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=0,
        vmax=1,
        extent=(0, 10000, len(matrix) - 0.5, -0.5),
    )
    ax.set_yticks(range(len(matrix)), matrix.index, fontsize=7.6, fontfamily="DejaVu Sans Mono")
    for lab in ax.get_yticklabels():
        if lab.get_text().endswith("_ns"):
            lab.set_fontweight("bold")
    ax.grid(False)
    for i in [8.5, 18.5, 28.5]:
        ax.axhline(i, color="white", lw=1.7)
    ax.set(xlabel=_label("Шаг, t", "Step, t"), xticks=np.arange(0, 10001, 1000))
    ax.tick_params(axis="y", length=0)
    bar = fig.colorbar(
        im,
        ax=ax,
        shrink=0.72,
        aspect=32,
        pad=0.025,
        format=PercentFormatter(1),
        ticks=np.arange(0, 1.01, 0.2),
    )
    bar.set_label(
        _label("Доля шагов с ненулевой активностью", "Fraction of steps with positive activity"),
        labelpad=10,
    )
    return fig


def distribution(series):
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 4.65), layout="constrained")
    for name, color in zip(BASE, PALETTE, strict=True):
        x = series[name]
        ac, f, power = dependence(x)
        for ax, data in zip(axes[0], (x, x[6000:]), strict=True):
            values, counts = np.unique(data, return_counts=True)
            ax.step(values, np.cumsum(counts) / len(data), where="post", label=name, color=color)
        axes[1, 0].plot(np.arange(len(ac)), ac, color=color)
        axes[1, 1].loglog(f, power, color=color, lw=0.9)
    for i, subtitle in enumerate(
        [_label("Весь ряд", "Full series"), _label("Шаги 6001–10 000", "Steps 6,001–10,000")]
    ):
        ax = axes[0, i]
        ax.set(
            title=f"{_label('АБ', 'AB')[i]}   {subtitle}",
            xscale="symlog",
            xlabel=_label("Активность", "Activity"),
            xticks=[0, 1, 2, 5, 10, 25, 50, 100],
            ylim=(-0.03, 1.05),
        )
        ax.set_xticklabels(["0", "1", "2", "5", "10", "25", "50", "100"])
        ax.set_ylabel(r"$P(X\leq x)$")
    axes[0, 1].legend(loc="lower right", ncol=4, columnspacing=0.8, bbox_to_anchor=(1, 1.12))
    axes[1, 0].set(
        title=_label("В   Автокорреляция", "C   Autocorrelation"),
        xlabel=_label("Лаг, шагов", "Lag (steps)"),
        ylabel="ACF",
        xlim=(0, 60),
    )
    axes[1, 1].set(
        title=_label("Г   Спектр Уэлча", "D   Welch power spectrum"),
        xlabel=_label("Частота, циклов на шаг", "Frequency (cycles per step)"),
        ylabel=_label("Мощность / частота", "Power per unit frequency"),
    )
    return fig


def scale_diagram(x):
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 2.45), layout="constrained")
    for lev, (_, label, c, marker) in zip([leaders(x), skeleton(x)[::2]], _methods(), strict=True):
        _, mean, var = log_stats(lev)
        t = np.arange(4)
        for i, y in enumerate([mean, var]):
            ax = axes[i]
            line = np.polyval(np.polyfit(t, y, 1), t)
            ax.plot(t, line, color=c, lw=1.3, ls="--")
            ax.plot(t, y, marker, color=c, label=label, ms=5)
            ax.set(
                xticks=t,
                xticklabels=["2 / 1", "4 / 2", "8 / 4", "16 / 8"],
                xlabel=_label("Масштаб WL / WTMM", "Scale (WL / WTMM)"),
            )
            ax.margins(x=0.1)
    axes[0].set_title(_label(r"А   Среднее логарифма, $C_1$", r"A   Mean log amplitude, $C_1$"))
    axes[1].set_title(
        _label(r"Б   Дисперсия логарифма, $C_2$", r"B   Variance of log amplitudes, $C_2$")
    )
    axes[0].legend(loc="upper left")
    return fig


def wtmm_diagram(x, left):
    """На рисунке показаны те же родительские связи, что и в сумме по линиям."""
    v = x[left : left + 256]
    levels = skeleton(v)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(8.1, 2.9),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1.6]},
        layout="constrained",
    )
    axes[0].plot(np.arange(1, 257) + left, v, color=INK, lw=1.1)
    axes[0].set(ylabel=_label("Активность", "Activity"), xlim=(left + 1, left + 256))
    for i, z in enumerate(levels):
        if i:
            origin = levels[i - 1].pos[z.parent]
            axes[1].plot(
                1 + left + np.vstack((origin, z.pos)), [i - 1, i], color="#7395AC", lw=0.85
            )
        axes[1].scatter(
            z.pos + left + 1,
            np.full(len(z.pos), i),
            s=6 + 26 * z.amplitude / levels[-1].amplitude.max(),
            color=TEAL if i % 2 == 0 else BLUE,
            edgecolors="white",
            linewidths=0.32,
            zorder=3,
        )
    axes[1].set(
        yticks=[0, 2, 4, 6],
        yticklabels=[1, 2, 4, 8],
        ylim=(-0.4, 6.5),
        ylabel=_label("Масштаб a", "Scale a"),
        xlabel=_label("Шаг, t", "Step, t"),
    )
    return fig


def spectra(x, s, w=512):
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 2.65), layout="constrained")
    for end, color, marker in [(s - w, BLUE, "o"), (s, ORANGE, "s"), (len(x), TEAL, "^")]:
        z = spectrum(skeleton(x[end - w : end])[::2])
        axes[0].plot(z["q"], z["tau"], color=color, marker=marker, markevery=8, ms=3)
        axes[1].plot(
            z["alpha"],
            z["f"],
            color=color,
            marker=marker,
            markevery=8,
            ms=3,
            label=f"{end - w + 1}–{end}",
        )
        axes[1].scatter(z["alpha"][20], z["f"][20], marker=marker, s=30, color=color)
    axes[0].set(
        title=_label(r"А   Наклоны $\tau(q)$", r"A   Scaling exponents $\tau(q)$"),
        xlabel=_label("Порядок q", "Moment order q"),
        ylabel=r"$\tau(q)$",
    )
    axes[1].set(
        title=_label("Б   Спектр сингулярностей", "B   Singularity spectrum"),
        xlabel=r"$\alpha$",
        ylabel=r"$f(\alpha)$",
    )
    axes[1].legend(loc="lower left", bbox_to_anchor=(0.19, 0.0), fontsize=7.8)
    return fig


def rolling_plot(rolling, info, name="BTW", w=512):
    g = rolling[(rolling.name == name) & (rolling.w == w)]
    split = info.set_index("name").loc[name, "split"]
    fig, axes = plt.subplots(3, 1, figsize=(8.1, 4.8), layout="constrained", sharex=True)
    for ax in axes:
        ax.axvspan(split - 2 * w, split - w, color=BLUE, alpha=0.075, lw=0)
        ax.axvspan(split - w, split, color=ORANGE, alpha=0.09, lw=0)
        ax.axvline(split, ls="--", color=GRAY, lw=1.1)
        ax.set_xlim(0, 10000)
    axes[0].plot(g.t, 1 - g.zero, color=TEAL, label=_label("Активные шаги", "Active steps"))
    axes[0].plot(g.t, g.zero_leaders, color=PURPLE, label=_label("Нулевые лидеры", "Zero leaders"))
    axes[0].set_ylabel(_label("Доля", "Fraction"))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.32))
    for k in (1, 2):
        for method, label, c, _ in _methods():
            axes[k].plot(g.t, g[f"{method}_c{k}"], lw=1.15, color=c, label=label)
        axes[k].set_ylabel(
            [
                "",
                _label(r"$c_1$ и $\tau^{\prime}(0)$", r"$c_1$ and $\tau^{\prime}(0)$"),
                _label(r"$c_2$ и $\tau^{\prime\prime}(0)$", r"$c_2$ and $\tau^{\prime\prime}(0)$"),
            ][k]
        )
    axes[2].axhline(0, color=GRAY, lw=0.7)
    axes[2].legend(ncol=2, loc="upper right")
    axes[2].set_xlabel(_label("Последний шаг окна, t", "Window end, t"))
    return fig


def phase_plot(phase):
    g = phase[~phase.name.str.endswith("_ns")]
    med = g.groupby(["name", "h"])[list(COEFS)].median().groupby("h").median()
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 2.45), layout="constrained")
    for k, ax in enumerate(axes, 1):
        for method, label, color, marker in _methods():
            ax.plot(med.index, med[f"{method}_c{k}"], color=color, marker=marker, ms=3, label=label)
        ax.set(
            xticks=[1, 4, 8, 12, 16, 20, 24, 28, 32],
            xlabel=_label("Сдвиг h, шагов", "Shift h (steps)"),
            ylim=(0, None),
        )
        ax.set_title(_coefficient_title(k))
    axes[0].set_ylabel(_label("Медиана модуля изменения", "Median absolute change"))
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.12), ncol=2)
    return fig


def calibration(brownian, mask):
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 4.7), layout="constrained")
    for j, k in enumerate([1, 2]):
        for i, (frame, by) in enumerate([(brownian, "w"), (mask, "p")]):
            ax = axes[i, j]
            for method, label, c, marker in _methods():
                g = frame.groupby(by)[f"{method}_c{k}"]
                a = g.median()
                ax.plot(a.index, a, color=c, label=label, marker=marker)
                ax.fill_between(
                    a.index, g.quantile(0.25), g.quantile(0.75), color=c, alpha=0.12, lw=0
                )
            if i == 0:
                ax.axhline(0.5 if k == 1 else 0, ls="--", color=GRAY, lw=0.9)
                ax.set_xscale("log", base=2)
                ax.set_xticks(a.index, [str(w) for w in a.index])
                ax.set_xlabel(_label("Ширина окна W", "Window length W"))
            else:
                ax.set(
                    xlabel=_label("Вероятность сохранить значение p", "Retention probability p"),
                    xticks=[0.05, 0.25, 0.50, 0.75, 1],
                )
                ax.xaxis.set_major_formatter(PercentFormatter(1))
    for j, label in enumerate(
        [_label("первый", "first coefficient"), _label("второй", "second coefficient")]
    ):
        axes[0, j].set_title(
            _label(f"Броуновское движение · {label}", f"Brownian motion · {label}")
        )
        axes[1, j].set_title(_label(f"Маска AR(1) · {label}", f"Masked AR(1) · {label}"))
    axes[0, 0].set_ylabel(_label("Коэффициент", "Coefficient"))
    axes[1, 0].set_ylabel(_label("Коэффициент", "Coefficient"))
    axes[0, 1].legend(loc="lower right", bbox_to_anchor=(1, 1.12), ncol=2)
    return fig


def event_example(series, labels, name="FE", w=256):
    event = labels[(labels.name == name) & (labels.kind == "event")].iloc[0]
    x, e = series[name], int(event.e)
    t = np.arange(e - 2 * w, e + 80)
    fig, ax = plt.subplots(figsize=(8.1, 2.2), layout="constrained")
    ax.axvspan(
        e - 2 * w,
        e - w,
        color=BLUE,
        alpha=0.11,
        lw=0,
        label=_label("Раннее окно", "Earlier window"),
    )
    ax.axvspan(
        e - w, e, color=ORANGE, alpha=0.12, lw=0, label=_label("Ближнее окно", "Later window")
    )
    ax.plot(t, x[t - 1], lw=1.15, color=INK)
    ax.axhline(
        event.threshold,
        color=GRAY,
        lw=0.95,
        ls="--",
        label=_label(f"Порог {event.threshold:.0f}", f"Threshold {event.threshold:.0f}"),
    )
    ax.axvline(e, color=ORANGE, lw=1.05)
    ax.scatter(
        e, x[e - 1], color=ORANGE, s=22, zorder=5, label=_label(f"Событие {e}", f"Event at {e}")
    )
    ax.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    ax.set(
        xlabel=_label("Шаг, t", "Step, t"),
        ylabel=_label(f"Активность {name}", f"{name} activity"),
        xlim=(t.min(), t.max()),
        ylim=(0, None),
    )
    return fig


def profiles(windows):
    """Вычитаем раннее значение у каждого события до агрегирования."""
    sub = windows[(windows.w == 256) & ~windows.name.str.endswith("_ns")]
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 4.55), layout="constrained", sharex=True)
    for ax, key, label in zip(axes.flat, COEFS, LABELS, strict=True):
        for kind, title, color, marker in [
            ("event", _label("Всплеск", "Burst"), BLUE, "o"),
            ("control", _label("Контроль", "Control"), ORANGE, "s"),
        ]:
            p = sub[sub.kind == kind].pivot(index=["name", "e"], columns="gap", values=key)
            p = p.sub(p[256], axis=0).groupby("name").median()
            med = p.median().sort_index(ascending=False)
            ax.plot(np.arange(len(med)), med, marker=marker, ms=4, color=color, label=title)
        ax.axhline(0, ls=":", lw=0.8, color=GRAY)
        ax.set_xticks(np.arange(len(med)), med.index)
        ax.set_title(label)
    for ax in axes[-1, :]:
        ax.set_xlabel(_label("Пропущено шагов до события, g", "Gap before the event, g (steps)"))
    for ax in axes[:, 0]:
        ax.set_ylabel(_label("Изменение", "Change"))
    axes[0, 1].legend(loc="lower right", bbox_to_anchor=(1, 1.12), ncol=2)
    return fig


def contrast_plot(delta):
    g = delta[(delta.w == 256) & ~delta.name.str.endswith("_ns")]
    med = g.groupby(["name", "kind"])[list(COEFS)].median()
    diff = med.xs("event", level="kind") - med.xs("control", level="kind")
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 2.6), layout="constrained", sharey=True)
    for ax, k in zip(axes, [1, 2], strict=True):
        for j, (method, _, color, _) in enumerate(_methods()):
            y = 1 - j
            values = diff[f"{method}_c{k}"].sort_values()
            offset = 0.07 * (np.arange(len(values)) % 5 - 2)
            ax.scatter(values, y + offset, color=color, s=12, alpha=0.5, linewidths=0)
            ax.plot(values.quantile([0.25, 0.75]), [y, y], color=color, lw=4)
            ax.plot(values.median(), y, marker="D", color=INK, mec="white", mew=0.8, ms=6)
        ax.axvline(0, color=GRAY, ls="--", lw=0.85)
        ax.set(
            yticks=[0, 1],
            yticklabels=["WTMM", _label("Лидеры", "WL")],
            ylim=(-0.45, 1.45),
            xlabel=_label("Разность изменений", "Event minus control change"),
        )
        ax.set_title(_coefficient_title(k))
    return fig
