"""One-page Location+ report, styled to sit beside the CCBL Stuff+ report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from ..validation.figures import DIVERGING, GRID, INK, MUTED, plate

MAROON, PANEL = "#7a0019", "#f5f5f5"
COLORS = {"Four-Seam": "#0b3c5d", "Two-Seam": "#2e7d9a", "Sinker": "#1f7a5c", "Cutter": "#b5651d", "Slider": "#e74c3c", "Curveball": "#8e44ad", "ChangeUp": "#d9a400", "Splitter": "#4a5a6a", "Knuckleball": "#6d4c41"}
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


def interval(r):
    return "Not enough pitches" if np.isnan(r["Low"]) else f"{r['Low']:.1f} to {r['High']:.1f}"


def grade(v):
    return "n/a" if np.isnan(v) else f"{v:.1f}"


def render(s, path, logos=(None, None), simulated=False):
    shown = [t for t in s["types"] if t["Pitches"] >= MIN_SHOWN][:MAX_ROWS]
    n, rows = len(shown), len(s["types"]) + 1
    top, table, gap, row, foot = 2.55, .42 * rows, .8, 2.2, .95
    height = top + table + gap + row * n + foot
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": FONTS}):
        fig = plt.figure(figsize=(11.6, height), facecolor="white")
        Y = lambda inches: 1 - inches / height
        text = lambda x, y, t, **k: fig.text(x, Y(y), t, **{"ha": "center", "va": "center", "color": INK, **k})

        fig.add_artist(plt.Rectangle((0, Y(.09)), 1, .09 / height, color=MAROON, transform=fig.transFigure))
        for x, logo in zip((.02, .88), logos):
            if logo:
                ax = fig.add_axes([x, Y(1.16), .1, 1.0 / height])
                ax.imshow(plt.imread(logo))
                ax.axis("off")
        text(.5, .47, f"{s['name']} Location+ Report", size=25, weight="bold", color=MAROON)
        text(.5, .9, f"{s['dates'][0]} to {s['dates'][1]}", size=14.5, weight="bold", color=MAROON)
        o = s["overall"]
        cards = [("Location+", f"{o['Mean']:.1f}", "100 is average"), ("Stabilized", grade(o["Stabilized"]), "adjusted for sample size"), ("95% Range", interval(o), "of the stabilized grade"), ("Pitches", f"{o['Pitches']:,}", f"{s['games']} outing{'s' if s['games'] != 1 else ''}  |  {GUIDE[o['Guidance']]}")]
        for i, (a, b, c) in enumerate(cards):
            x = .032 + i * .2365
            ax = fig.add_axes([x, Y(2.2), .2265, .98 / height])
            ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], facecolor=MAROON if i == 0 else PANEL)
            for e in ax.spines.values():
                e.set_visible(False)
            light = "white" if i == 0 else INK
            ax.text(.5, .84, a.upper(), ha="center", va="center", size=9.5, weight="bold", color="white" if i == 0 else MAROON)
            ax.text(.5, .5, b, ha="center", va="center", size=24 if len(b) < 9 else 17 if len(b) < 17 else 12.5, weight="bold", color=light)
            ax.text(.5, .15, c, ha="center", va="center", size=9, color="#f0d5da" if i == 0 else MUTED)

        text(.5, top - .1, "Pitch Arsenal Summary", size=14.5, weight="bold", color=MAROON)
        ax = fig.add_axes([.032, Y(top + .12 + table), .936, table / height])
        ax.set(xlim=(0, 1), ylim=(rows, 0))
        ax.axis("off")
        cols = [("Pitch", .115), ("Total", .27), ("Location+", .405), ("Stabilized", .55), ("95% Range", .705), ("Sample", .885)]
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=MAROON, lw=0))
        for c, x in cols:
            ax.text(x, .52, c, ha="center", va="center", color="white", weight="bold", size=12.5)
        for i, t in enumerate(s["types"], 1):
            ax.add_patch(plt.Rectangle((0, i + .03), 1, .97, color=PANEL, lw=0))
            ax.add_patch(plt.Rectangle((0, i + .03), .006, .97, color=COLORS.get(t["Pitch"], MUTED), lw=0))
            for (_, x), v in zip(cols, (LABELS.get(t["Pitch"], t["Pitch"]), t["Pitches"], f"{t['Mean']:.1f}", grade(t["Stabilized"]), interval(t), GUIDE[t["Guidance"]])):
                ax.text(x, i + .52, v, ha="center", va="center", size=11.5, color=MUTED if v in ("Not enough pitches", "n/a", "Small sample") else INK)

        base = top + table + gap
        text(.135, base - .42, "Pitch Locations", size=14.5, weight="bold", color=MAROON)
        text(.62, base - .42, "Location+ Throughout Outing", size=14.5, weight="bold", color=MAROON)
        norm = TwoSlopeNorm(100, 70, 130)
        p = s["pitches"]
        most = int(p["PitchNumber"].max())
        for i, t in enumerate(shown):
            x, color, y0 = p[p["PitchType"].eq(t["Pitch"])], COLORS.get(t["Pitch"], MUTED), base + i * row
            ax = fig.add_axes([.022, Y(y0 + row - .06), .225, (row - .08) / height])
            inside = x["PlateLocSide"].abs().le(1.98) & x["PlateLocHeight"].between(-.12, 4.82)
            seen = x[inside]
            dots = ax.scatter(seen["PlateLocSide"], seen["PlateLocHeight"], c=seen["Location+"], cmap=DIVERGING, norm=norm, s=20, lw=.35, edgecolor="#8c8c8c", zorder=3)
            plate(ax)
            ax = fig.add_axes([.285, Y(y0 + row - .32), .683, (row - .62) / height])
            ax.set_title(LABELS.get(t["Pitch"], t["Pitch"]), color=color, loc="left", size=12, weight="bold", pad=4)
            ax.scatter(x["PitchNumber"], x["Location+"].clip(50, 150), s=11, color=color, alpha=.24, lw=0)
            at, line = smooth(x["PitchNumber"].to_numpy(float), x["Location+"].to_numpy(float))
            ax.plot(at, line, color=color, lw=2.8, solid_capstyle="round")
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
            ax = fig.add_axes([.052, Y(end + .13), .165, .1 / height])
            bar = fig.colorbar(dots, cax=ax, orientation="horizontal", ticks=[70, 100, 130])
            bar.outline.set_visible(False)
            bar.ax.tick_params(length=0, labelsize=8.5, colors=MUTED, pad=2)
        note = "Catcher's view. 100 is average for the pitch type, count, hands, season and park. Lines are smoothed across outings; points are single pitches.\nStabilized grades move toward the league average when the sample is small. Location+ grades where pitches went, not where they were aimed."
        fig.text(.285, Y(end + .47), note, size=8.6, color=MUTED, va="center", linespacing=1.5)
        if simulated:
            fig.text(.985, Y(.24), "SIMULATED EXAMPLE, NOT A REAL PLAYER", ha="right", va="center", size=8.5, weight="bold", color=MUTED)
        fig.savefig(path, dpi=150, facecolor="white")
        plt.close(fig)
