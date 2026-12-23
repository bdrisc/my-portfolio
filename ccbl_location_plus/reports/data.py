"""Scored pitches and grades for reports, built once from the saved Phase 1 predictions and then cached privately."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit import clean
from ..pipeline import read_workbook
from ..validation import stats as S
from ..validation.data import CV, FORWARD, game_day, game_order, identify_pitchers, load

RATE, REPORT = 350, 150  # pitches: compare or rank, report with an interval
REPORT_TYPE = 100        # a pitch type; ranking pitch types is not supported by the data at any size
KEEP = ["Player", "Pitcher", "PitcherTeam", "Season", "Day", "_Group", "_Order", "_no", "_Row", "PitchType", "PitcherHand", "BatterHand", "PlateLocSide", "PlateLocHeight", "Location+"]


def guidance(n, pitch_type=False):
    if pitch_type:
        return "Report" if n >= REPORT_TYPE else "Small sample"
    return "Compare" if n >= RATE else "Report" if n >= REPORT else "Small sample"


def season_grades(x, draws=1000, splits=200):
    """The grades reviewed in Phase 2: same functions, thresholds and seeds."""
    out = {"league": float(x["Location+"].mean())}
    u = S.Units(x["Player"], x["_Group"], x[["Location+"]], 50)
    out["pitcher"] = S.grades(u, "Location+", S.reliability(u, splits)["Location+"], out["league"], draws).set_index("Unit")
    mean = x.groupby("PitchType")["Location+"].mean()
    c = x.assign(**{"Location+": x["Location+"] - x["PitchType"].map(mean)})
    v = S.Units(c["Player"] + "|" + c["PitchType"], c["_Group"], c[["Location+"]], 25)
    g = S.grades(v, "Location+", S.reliability(v, splits)["Location+"], 0.0, draws)
    shift = g["Unit"].str.rsplit("|", n=1).str[1].map(mean)
    for k in ["Mean", "BootLow95", "BootHigh95", "Low95", "High95", "Stabilized", "StabilizedLow95", "StabilizedHigh95"]:
        g[k] += shift
    out["type"] = g.set_index("Unit")
    return out


def scored(data, phase1, out):
    """2026 scores come from the model trained only on 2025; 2025 scores are held-out-game scores."""
    phase1, out = Path(phase1) / "private", Path(out)
    steps = [phase1 / "steps" / f"{n}.pkl" for n in (CV, FORWARD)]
    if not all(p.exists() for p in steps):
        raise SystemExit(f"Saved Phase 1 predictions were not found in {phase1 / 'steps'}")
    stamp = hashlib.sha256(b"".join(p.read_bytes() for p in steps) + Path(data).read_bytes()).hexdigest()
    cache = out / "report_cache.pkl"
    if cache.exists():
        old = pd.read_pickle(cache)
        if old["stamp"] == stamp:
            return old
    print("Preparing scored pitches and grades (first run only)...", flush=True)
    raw, _ = read_workbook(data, phase1)
    df, saved, eligible, _, same, gap = load(raw, phase1)
    if not same or gap > 1e-9:
        raise SystemExit("The saved predictions do not belong to this workbook. Nothing was produced.")
    df["Player"], _ = identify_pitchers(raw, df)
    df["_Order"], df["Day"] = game_order(df), game_day(df)
    cv, fw = saved[CV]["pred"]["Location+"], saved[FORWARD]["pred"]["Location+"]
    df["Location+"] = pd.concat([cv[df["Season"].reindex(cv.index).eq(2025)], fw]).reindex(df.index)
    d = df[eligible & df["Player"].notna()]
    d = d[[c for c in KEEP if c in d]].copy()
    result = {"stamp": stamp, "pitches": d, "grades": {s: season_grades(d[d["Season"].eq(s)]) for s in (2025, 2026)}}
    out.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(result, cache)
    return result


def orientation_problem(d):
    """PlateLocSide must be positive to the pitcher's right, so right-handers' sliders land left of left-handers'."""
    side = d[d["PitchType"].eq("Slider")].groupby("PitcherHand")["PlateLocSide"].agg(["mean", "size"]).reindex(["R", "L"])
    return bool((side["size"] >= 300).all() and side.loc["R", "mean"] > side.loc["L", "mean"] + .1)


def find_pitcher(d, name):
    """Accepts "First Last" or "Last, First"."""
    want = {clean(name), clean(", ".join(reversed(name.rsplit(" ", 1))))}
    hits = d.loc[d["Pitcher"].map(clean).isin(want), "Player"].unique()
    if len(hits) != 1:
        raise SystemExit(f"{'No pitcher matches' if not len(hits) else 'More than one pitcher matches'} {name!r} in that season.")
    return hits[0]


def pitcher_summary(store, player, season):
    """Everything one report needs."""
    d, g = store["pitches"], store["grades"][season]
    p = d[d["Player"].eq(player) & d["Season"].eq(season)].sort_values(["_Order", "_no", "_Row"], kind="stable")
    p = p.assign(Outing=p["_Order"], PitchNumber=p.groupby("_Order").cumcount() + 1)
    raw = p["Pitcher"].mode().iloc[0]
    name = " ".join(reversed([x.strip() for x in raw.split(",", 1)])) if "," in raw else raw

    def row(table, unit, x, is_type):
        r = {"Pitches": len(x), "Mean": float(x["Location+"].mean()), "Guidance": guidance(len(x), is_type), "Stabilized": np.nan, "Low": np.nan, "High": np.nan}
        if unit in table.index:
            t = table.loc[unit]
            r |= {"Stabilized": float(t["Stabilized"]), "Low": float(t["StabilizedLow95"]), "High": float(t["StabilizedHigh95"])}
        return r

    types = [{"Pitch": t, **row(g["type"], f"{player}|{t}", x, True)} for t, x in p.groupby("PitchType")]
    return {"name": name, "season": season, "team": p["PitcherTeam"].mode().iloc[0] if "PitcherTeam" in p else "", "pitches": p, "games": p["Outing"].nunique(), "overall": row(g["pitcher"], player, p, False),
            "types": sorted(types, key=lambda r: -r["Pitches"]), "dates": tuple(f"{x[:4]}-{x[4:6]}-{x[6:]}" for x in (p["Day"].min(), p["Day"].max()))}
