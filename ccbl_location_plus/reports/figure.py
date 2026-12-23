"""One-page Location+ report, styled to sit beside the CCBL Stuff+ report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import TwoSlopeNorm
from matplotlib.transforms import ScaledTranslation

from ..validation.figures import DIVERGING, GRID, INK, MUTED, plate

MAROON, PANEL = "#7a0019", "#f5f5f5"
# The CCBL Stuff+ colors. They are never used for grades, which have their own orange to blue scale.
COLORS = {"Four-Seam": "#D7191C", "Two-Seam": "#FDAE61", "Sinker": "#F28E2B", "Cutter": "#8B1A1A", "Slider": "#F1C40F", "Curveball": "#6EC5E9", "ChangeUp": "#2CA25F", "Splitter": "#1B9E9A"}
OTHER = "#7F8C8D"
LABELS = {"ChangeUp": "Changeup"}
FONTS = ["Arial", "Liberation Sans", "Inter", "DejaVu Sans"]
MIN_SHOWN, MAX_ROWS = 10, 5
GUIDE = {"Compare": "Enough pitches to compare", "Report": "Read with the range", "Small sample": "Small sample"}


def smooth(x, y, bandwidth=5.0, minimum=5.0):
    """Average Location+ by pitch number across outings; blank where fewer than five effective pitches support it."""
    at = np.arange(1, x.max() + 1)
    w = np.exp(-.5 * ((at[:, None] - x[None, :]) / bandwidth) ** 2)
    n = w.sum(1) ** 2 / (w ** 2).sum(1)
    return at, np.where(n >= minimum, (w @ y) / w.sum(1), np.nan)


def edges(x, xlim, ylim, inset=.06):
    """Split pitches into those inside the plot and those beyond it, which become triangles on the nearest edge."""
    a, b, v = (x[c].to_numpy(float) for c in ("PlateLocSide", "PlateLocHeight", "Location+"))
    over = {"<": xlim[0] - a, ">": a - xlim[1], "v": ylim[0] - b, "^": b - ylim[1]}
    side = np.array(list(over))[np.argmax(list(over.values()), axis=0)]
    side[np.max(list(over.values()), axis=0) <= 0] = "o"
    a, b = a.clip(xlim[0] + inset * (side != "o"), xlim[1] - inset * (side != "o")), b.clip(ylim[0] + inset * (side != "o"), ylim[1] - inset * (side != "o"))
    return [(a[side == m], b[side == m], v[side == m], m) for m in "o<>v^" if (side == m).any()]


def interval(r):
    return "Not enough pitches" if np.isnan(r["Low"]) else f"{r['Low']:.1f} to {r['High']:.1f}"


def grade(v):
    return "n/a" if np.isnan(v) else f"{v:.1f}"


def render(s, path, logos=(None, None), simulated=False):
    shown = [t for t in s["types"] if t["Pitches"] >= MIN_SHOWN][:MAX_ROWS]
    n, rows = len(shown), len(s["types"]) + 1
    top, table, gap, row, foot = 1.98, .35 * rows, .62, 2.0, .47
    height = top + table + gap + row * n + foot
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": FONTS}):
        fig = plt.figure(figsize=(11.6, height), facecolor="white")
        Y = lambda inches: 1 - inches / height
        text = lambda x, y, t, **k: fig.text(x, Y(y), t, **{"ha": "center", "va": "center", "color": INK, **k})

        fig.add_artist(plt.Rectangle((0, Y(.09)), 1, .09 / height, color=MAROON, transform=fig.transFigure))
        for x, logo in zip((.02, .88), logos):
            if logo:
                ax = fig.add_axes([x, Y(.985), .1, .86 / height])
                ax.imshow(plt.imread(logo))
                ax.axis("off")
        text(.5, .4, f"{s['name']} Location+ Report", size=25, weight="bold", color=MAROON)
        text(.5, .77, f"{s['dates'][0]} to {s['dates'][1]}", size=14.5, weight="bold", color=MAROON)
        o = s["overall"]
        cards = [("Location+", f"{o['Mean']:.1f}"), ("Stabilized", grade(o["Stabilized"])), ("95% Range", interval(o)), ("Pitches", f"{o['Pitches']:,}")]
        for i, (a, b) in enumerate(cards):
            ax = fig.add_axes([.032 + i * .2365, Y(1.68), .2265, .64 / height])
            ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], facecolor=MAROON if i == 0 else PANEL)
            for e in ax.spines.values():
                e.set_visible(False)
            ax.text(.5, .8, a.upper(), ha="center", va="center", size=9.5, weight="bold", color="white" if i == 0 else MAROON)
            ax.text(.5, .36, b, ha="center", va="center", size=23 if len(b) < 9 else 17 if len(b) < 17 else 12.5, weight="bold", color="white" if i == 0 else INK)

        text(.5, top - .1, "Pitch Arsenal Summary", size=14.5, weight="bold", color=MAROON)
        ax = fig.add_axes([.032, Y(top + .06 + table), .936, table / height])
        ax.set(xlim=(0, 1), ylim=(rows, 0))
        ax.axis("off")
        cols = [("Pitch", .1), ("Total", .3), ("Location+", .5), ("Stabilized", .7), ("95% Range", .9)]
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=MAROON, lw=0))
        for c, x in cols:
            ax.text(x, .52, c, ha="center", va="center", color="white", weight="bold", size=12.5)
        for i, t in enumerate(s["types"], 1):
            ax.add_patch(plt.Rectangle((0, i + .03), 1, .97, color=PANEL, lw=0))
            ax.add_patch(plt.Rectangle((0, i + .03), .008, .97, color=COLORS.get(t["Pitch"], OTHER), lw=0))
            for (_, x), v in zip(cols, (LABELS.get(t["Pitch"], t["Pitch"]), t["Pitches"], f"{t['Mean']:.1f}", grade(t["Stabilized"]), interval(t))):
                ax.text(x, i + .52, v, ha="center", va="center", size=11.5, color=MUTED if v in ("Not enough pitches", "n/a") else INK)

        base = top + table + gap
        text(.135, base - .33, "Pitch Locations", size=14.5, weight="bold", color=MAROON)
        text(.62, base - .33, "Location+ Throughout Outing", size=14.5, weight="bold", color=MAROON)
        text(.135, base - .1, "Pitcher's View", size=9.5, color=MUTED)
        norm = TwoSlopeNorm(100, 70, 130)
        p = s["pitches"]
        most = int(p["PitchNumber"].max())
        for i, t in enumerate(shown):
            x, color, y0 = p[p["PitchType"].eq(t["Pitch"])], COLORS.get(t["Pitch"], OTHER), base + i * row
            ax = fig.add_axes([.022, Y(y0 + row - .03), .225, (row - .05) / height])
            plate(ax)
            for side, height_, value, marker in edges(x, ax.get_xlim(), ax.get_ylim()):
                dots = ax.scatter(side, height_, c=value, cmap=DIVERGING, norm=norm, s=36 if marker == "o" else 26, marker=marker, lw=.65, edgecolor="#3a3a3a", zorder=3, clip_on=False)
            ax = fig.add_axes([.285, Y(y0 + row - .2), .683, (row - .56) / height])
            ax.annotate(LABELS.get(t["Pitch"], t["Pitch"]), (0, 1), (15, 5), xycoords="axes fraction", textcoords="offset points", size=12, weight="bold", color=INK)
            ax.plot([0], [1], marker="s", ms=8.5, color=color, transform=ax.transAxes + ScaledTranslation(5 / 72, 9.5 / 72, fig.dpi_scale_trans), clip_on=False)
            ax.scatter(x["PitchNumber"], x["Location+"].clip(50, 150), s=13, color=color, alpha=.5, lw=0)
            at, line = smooth(x["PitchNumber"].to_numpy(float), x["Location+"].to_numpy(float))
            ax.plot(at, line, color=color, lw=2.8, solid_capstyle="round", path_effects=[patheffects.Stroke(linewidth=4, foreground="#4a4a4a"), patheffects.Normal()])
            ax.axhline(100, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
            ax.set(xlim=(0, most + 1), ylim=(50, 150), yticks=[50, 100, 150])
            ax.set_ylabel("Location+", size=9.5, color=MUTED)
            ax.tick_params(length=0, labelsize=9.5, colors=MUTED, labelbottom=i == n - 1)
            ax.grid(color=GRID, lw=.7)
            for e in ("top", "right", "left"):
                ax.spines[e].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            if i == n - 1:
                ax.set_xlabel("Pitch # in outing", size=10, color=MUTED)
        end = base + n * row
        if n:
            ax = fig.add_axes([.052, Y(end + .245), .165, .09 / height])
            text(.1345, end + .085, "Location+", size=9, color=MUTED)
            bar = fig.colorbar(dots, cax=ax, orientation="horizontal", ticks=[70, 100, 130])
            bar.outline.set_visible(False)
            bar.ax.tick_params(length=0, labelsize=8.5, colors=MUTED, pad=2)
        if simulated:
            fig.text(.985, Y(.2), "SIMULATED EXAMPLE, NOT A REAL PLAYER", ha="right", va="center", size=8.5, weight="bold", color=MUTED)
        fig.savefig(path, dpi=150, facecolor="white")
        plt.close(fig)
