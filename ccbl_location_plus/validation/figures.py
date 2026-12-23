"""Aggregate figures only: no player is named or shown individually."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.ndimage import gaussian_filter

from .data import BOTTOM, HALF_WIDTH, TOP

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
DIVERGING = LinearSegmentedColormap.from_list("d", ["#c2500f", ORANGE, "#fbd5c0", "#efefef", "#b6d5f8", BLUE, "#0f4a96"])
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titleweight": "bold", "figure.facecolor": "white", "axes.axisbelow": True})


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def reliability_curves(curves, observed, path):
    """curves: [(label, n, mid, low, high)]; observed: label -> (typical pitches, split-half reliability)."""
    fig, axes = plt.subplots(1, len(curves), figsize=(5.2 * len(curves), 3.9), sharey=True, squeeze=False)
    for ax, (label, n, mid, low, high) in zip(axes[0], curves):
        ax.fill_between(n, low, high, color=BLUE, alpha=.16, lw=0, label="95% interval")
        ax.plot(n, mid, color=BLUE, lw=2, label="Estimated reliability")
        x, y = observed[label]
        ax.plot(x, y, "o", ms=8, color=ORANGE, mec="white", mew=2, label="Observed split-half")
        for level in (.5, .7):
            ax.axhline(level, color=MUTED, lw=.8, ls=(0, (4, 4)))
        ax.set(title=label, xlabel="Pitches", ylim=(0, 1), xlim=(0, max(max(n), 1.08 * x)))
        ax.grid(axis="y", color=GRID, lw=.8)
    axes[0][0].set_ylabel("Reliability")
    axes[0][-1].legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, path)


def metric_comparison(rel, ahead, path):
    """Two panels sharing the metric order, each with its own scale."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True)
    names = list(rel["Metric"])[::-1]
    for ax, t, cols, title, label in [(axes[0], rel, ("Reliability", "Low95", "High95"), "How repeatable is it?", "Split-half reliability"),
                                      (axes[1], ahead, ("Pearson", "Low95", "High95"), "Does it track later results?", "Correlation with later run value allowed")]:
        t = t.set_index("Metric").loc[names]
        colors = [BLUE if n == "Location+" else "#9c9c9c" for n in names]
        for i, (n, c) in enumerate(zip(names, colors)):
            v, lo, hi = (t.loc[n, k] for k in cols)
            ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round")
            ax.plot(v, i, "o", ms=9, color=c, mec="white", mew=2)
            ax.text(hi, i, f"  {v:.2f}", va="center", fontsize=9, color=INK)
        ax.axvline(0, color=MUTED, lw=.8)
        ax.set(title=title, xlabel=label, yticks=range(len(names)), yticklabels=names)
        ax.margins(x=.14)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.tick_params(length=0)
    fig.text(0, -.04, "Bars are 95% intervals. In the right panel, negative means fewer runs allowed later.", fontsize=9, color=MUTED)
    save(fig, path)


def surface(x, z, v, bandwidth=.17, step=.05, minimum=40):
    """Kernel-smoothed mean of v. Cells backed by fewer than `minimum` effective pitches are left blank."""
    xs, zs = np.arange(-2.5, 2.5 + step, step), np.arange(-.5, 5.5 + step, step)
    s = bandwidth / step
    k = np.histogram2d(z, x, bins=[zs, xs])[0]
    t = np.histogram2d(z, x, bins=[zs, xs], weights=v)[0]
    n = gaussian_filter(k, s)
    with np.errstate(invalid="ignore", divide="ignore"):
        effective = n ** 2 / (gaussian_filter(k, s / np.sqrt(2)) / (4 * np.pi * s ** 2))
        m = np.where(effective >= minimum, gaussian_filter(t, s) / n, np.nan)
    return xs, zs, m


def plate(ax, pitcher_view=False):
    """Zone and home plate in feet. PlateLocSide is positive to the PITCHER's right, so only the catcher's view is reversed.

    The zone is the standardized one used in the validation, not an individual batter's. Home plate is 17 inches
    wide with its front edge at ground level, where TrackMan measures the pitch. Its depth is foreshortened: the
    point is farther away from the pitcher and nearer to the catcher.
    """
    ax.add_patch(plt.Rectangle((-HALF_WIDTH, BOTTOM), 2 * HALF_WIDTH, TOP - BOTTOM, fill=False, ec=INK, lw=1.5, zorder=4))
    half, away = 8.5 / 12, 1 if pitcher_view else -1
    ax.add_patch(plt.Polygon([(-half, 0), (half, 0), (half, .15 * away), (0, .3 * away), (-half, .15 * away)], fc="white", ec=MUTED, lw=1.1, zorder=2))
    ax.set(aspect="equal", xlim=(-2.4, 2.4) if pitcher_view else (2.05, -2.05), ylim=(-.07, 4.25) if pitcher_view else (-.4, 4.9), xticks=[], yticks=[])
    for side in ax.spines.values():
        side.set_visible(False)


def supported(d, types=4, pitches=1000, games=30, pitchers=5):
    """The most common pitch types, right-handed pitchers, where BOTH batter sides have enough data."""
    d = d[d["PitcherHand"].eq("R")]
    ok = lambda p: len(p) >= pitches and p["_Group"].nunique() >= games and p["Player"].nunique() >= pitchers
    keep = [t for t in d["PitchType"].value_counts().index if all(ok(d[d["PitchType"].eq(t) & d["BatterHand"].eq(h)]) for h in "RL")]
    return keep[:types]


def heatmaps(d, path):
    """League-average Location+ by location. Returns the pitch types shown."""
    types = supported(d)
    if not types:
        return []
    d = d[d["PitcherHand"].eq("R")]
    fig, axes = plt.subplots(2, len(types), figsize=(2.75 * len(types) + 1, 7), squeeze=False, gridspec_kw={"wspace": .04, "hspace": .12})
    for col, t in enumerate(types):
        for row, (hand, name) in enumerate((("R", "right-handed batters"), ("L", "left-handed batters"))):
            ax, p = axes[row][col], d[d["PitchType"].eq(t) & d["BatterHand"].eq(hand)]
            xs, zs, m = surface(p["PlateLocSide"], p["PlateLocHeight"], p["Location+"])
            im = ax.pcolormesh(xs, zs, m, cmap=DIVERGING, norm=TwoSlopeNorm(100, 75, 125), shading="flat", rasterized=True)
            plate(ax)
            ax.set_title(f"{len(p):,} pitches", loc="center", fontsize=9, fontweight="normal", color=MUTED, pad=3)
            if row == 0:
                ax.text(.5, 1.09, t, ha="center", transform=ax.transAxes, fontsize=13, fontweight="bold", color=INK)
            if col == 0:
                ax.set_ylabel(f"vs {name}", fontsize=11, color=INK)
    bar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=.022, pad=.02, extend="both", ticks=[80, 90, 100, 110, 120])
    bar.set_label("Average Location+")
    bar.outline.set_visible(False)
    fig.suptitle("Where pitches grade well: right-handed pitchers, 2026", x=.125, y=1.0, ha="left", fontsize=14, fontweight="bold")
    fig.text(.125, .035, "Catcher's view. Blue is better for the pitcher, orange is worse.\nBlank areas had too few pitches to grade.", fontsize=9.5, color=MUTED)
    save(fig, path)
    return types


def calibration(tables, path):
    fig, axes = plt.subplots(1, len(tables), figsize=(4.6 * len(tables), 3.9), squeeze=False)
    for ax, (title, t) in zip(axes[0], tables):
        a, b = min(t["Predicted"].min(), t["Low95"].min()), max(t["Predicted"].max(), t["High95"].max())
        ax.plot([a, b], [a, b], color=MUTED, lw=.9, ls=(0, (4, 4)), label="Perfect calibration")
        ax.vlines(t["Predicted"], t["Low95"], t["High95"], color=BLUE, lw=2)
        ax.plot(t["Predicted"], t["Observed"], "o", ms=8, color=BLUE, mec="white", mew=2, label="Tenth of pitches (95% interval)")
        ax.set(title=title, xlabel="Predicted run value")
        ax.grid(color=GRID, lw=.8)
    axes[0][0].set_ylabel("Observed run value")
    fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper center", ncol=2, bbox_to_anchor=(.5, 0))
    save(fig, path)
