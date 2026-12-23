"""Aggregate figures only: no player is named or shown individually."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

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


def heatmaps(d, panels, path, minimum=30):
    """Mean Location+ of real pitches in half-foot-ish cells; cells under `minimum` pitches stay blank."""
    xs, zs = np.linspace(-2, 2, 17), np.linspace(0, 5, 21)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 4.3), sharey=True, squeeze=False)
    for ax, (title, mask) in zip(axes[0], panels):
        p = d[mask]
        k, _, _ = np.histogram2d(p["PlateLocSide"], p["PlateLocHeight"], bins=[xs, zs])
        s, _, _ = np.histogram2d(p["PlateLocSide"], p["PlateLocHeight"], bins=[xs, zs], weights=p["Score"])
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(k >= minimum, s / k, np.nan)
        im = ax.pcolormesh(xs, zs, m.T, cmap=DIVERGING, norm=TwoSlopeNorm(100, 70, 130), edgecolors="white", linewidth=.6)
        ax.add_patch(plt.Rectangle((-.83, 1.5), 1.66, 2, fill=False, ec=INK, lw=1.4))
        ax.set(title=f"{title}\n{len(p):,} pitches", xlabel="PlateLocSide (ft)", aspect="equal", xlim=(-2, 2), ylim=(0, 5))
        ax.tick_params(length=0)
    axes[0][0].set_ylabel("PlateLocHeight (ft)")
    bar = fig.colorbar(im, ax=axes[0].tolist(), fraction=.018, pad=.02, extend="both")
    bar.set_label("Mean Location+ (higher is better for the pitcher)")
    bar.outline.set_visible(False)
    save(fig, path)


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
