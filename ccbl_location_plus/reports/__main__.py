"""Private Location+ reports.

    python -m ccbl_location_plus.reports --data WORKBOOK --phase1 FOLDER --out PRIVATE_FOLDER --pitcher "First Last"
    python -m ccbl_location_plus.reports --data WORKBOOK --phase1 FOLDER --out PRIVATE_FOLDER --team FAL_COM
    python -m ccbl_location_plus.reports --data WORKBOOK --phase1 FOLDER --out PRIVATE_FOLDER --heatmaps
    python -m ccbl_location_plus.reports --example FILE.png
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    p = argparse.ArgumentParser(prog="ccbl_location_plus.reports", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--data", "--phase1", "--out", "--pitcher", "--team", "--logo-left", "--logo-right"):
        p.add_argument(a)
    p.add_argument("--season", type=int, default=2026, choices=(2025, 2026))
    p.add_argument("--minimum", type=int, default=50, help="fewest pitches for a team run")
    p.add_argument("--heatmaps", action="store_true", help="league heatmaps only; no player is identified")
    p.add_argument("--example", metavar="FILE", help="write the simulated example and stop")
    o = p.parse_args(argv)
    from .figure import GUIDE, render
    if o.example:
        from .example import sample
        render(sample(), o.example, simulated=True)
        return 0
    if not (o.data and o.phase1 and o.out):
        p.error("--data, --phase1 and --out are required")
    out = Path(o.out).resolve()
    if out == ROOT or ROOT in out.parents:
        raise SystemExit("--out must be outside the repository: reports name real players.")
    for f in filter(None, (o.data, o.logo_left, o.logo_right)):
        if not Path(f).is_file():
            raise SystemExit(f"File not found: {f}")
    from .data import find_pitcher, orientation_problem, pitcher_summary, scored
    store = scored(o.data, o.phase1, out)
    d = store["pitches"]
    if orientation_problem(d):
        print("WARNING: slider locations suggest PlateLocSide is reversed in this workbook. Check the view before using the plots.")
    if o.heatmaps:
        from ..validation.figures import heatmaps
        shown = heatmaps(d[d["Season"].eq(2026)], out / "location_heatmaps.png")
        print(f"Heatmaps: {', '.join(shown) or 'none had enough pitches'}")
    s = d[d["Season"].eq(o.season)]
    if o.pitcher:
        players = [find_pitcher(s, o.pitcher)]
    elif o.team:
        n = s[s["PitcherTeam"].astype(str).str.upper().eq(o.team.upper())].groupby("Player").size()
        players = list(n[n >= o.minimum].index)
        if not players:
            raise SystemExit(f"No {o.team} pitcher has {o.minimum}+ pitches in {o.season}.")
    elif o.heatmaps:
        return 0
    else:
        p.error("choose --pitcher, --team or --heatmaps")
    for player in players:
        x = pitcher_summary(store, player, o.season)
        path = out / f"{re.sub(r'[^A-Za-z0-9]+', '_', x['name']).strip('_')}_Location_Report_{o.season}.png"
        render(x, path, (o.logo_left, o.logo_right))
        print(f"{path}\n  {x['overall']['Pitches']:,} pitches in {x['games']} outings. Overall grade: {GUIDE[x['overall']['Guidance']].lower()}")
    print("These reports name real players. Keep them private.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
