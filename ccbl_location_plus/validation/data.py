"""Saved Phase 1 artifacts, pitcher identity, zone definitions and chronological splits."""
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from ..audit import blank, clean, col, token
from ..pipeline import corrected_frame
from ..references import targets

CV, FORWARD = "S4 reconciled data (primary)", "F4 corrected forward (primary)"
HALF_WIDTH, BOTTOM, TOP = .83, 1.5, 3.5  # feet: the fixed zone used throughout the model
REGIONS = ["Heart%", "Edge%", "Chase%", "Waste%"]
COMMAND = ["Zone%", *REGIONS]


def load(raw, private):
    """Rebuild the reconciled frame (deterministic, no models) and attach the saved predictions after checking they belong to it."""
    missing = [n for n in (CV, FORWARD) if not (private / "steps" / f"{n}.pkl").exists()]
    if missing:
        raise SystemExit(f"Saved Phase 1 results not found in {private / 'steps'}: {missing}")
    df = corrected_frame(raw, {})
    saved = {n: pd.read_pickle(private / "steps" / f"{n}.pkl")["result"] for n in (CV, FORWARD)}
    eligible = df["Reason"].eq("eligible")
    incomplete = df["PAReason"].eq("incomplete") & df["RowReason"].isna() & df["FeatureReason"].isna()
    cv, fw = saved[CV], saved[FORWARD]
    same_rows = set(cv["pred"].index) == set(df.index[eligible | incomplete]) and set(fw["pred"].index) == set(df.index[(eligible | incomplete) & df["Season"].eq(2026)])
    T = targets(df[(df["PAReason"].isna() | df["PAReason"].eq("incomplete")) & df["RowReason"].isna()])
    y = T.transform(T.f, T.fit(T.f[T.f["Season"].eq(2025)], "common"), "common", 2025)
    gap = float((y.reindex(fw["y_all"].index) - fw["y_all"]).abs().max()) if same_rows else np.inf
    return df, saved, eligible, incomplete, same_rows, gap


def add_regions(d):
    """Distance from the zone center in half-zone units: 1 is the zone border. Bands follow the common attack-zone convention."""
    r = np.maximum(d["PlateLocSide"].abs() / HALF_WIDTH, (d["PlateLocHeight"] - (TOP + BOTTOM) / 2).abs() / ((TOP - BOTTOM) / 2))
    bands = {"Zone%": r <= 1, "Heart%": r <= .67, "Edge%": (r > .67) & (r <= 1.33), "Chase%": (r > 1.33) & (r <= 2), "Waste%": r > 2}
    return d.assign(**{k: 100.0 * v for k, v in bands.items()})


def identify_pitchers(raw, df):
    """One key per pitcher. A pitch whose two copies name different pitchers is kept only if the same team's previous and
    next undisputed pitches in that game agree on one of the two names."""
    name = token(col(df, "Pitcher"))
    pid = token(col(df, "PitcherId")).str.replace(r"\.0$", "", regex=True)
    uid = raw["PitchUID"].astype("string").str.strip()
    flagged = df.index[df["IdentityConflict"].astype(bool)]
    order = df.assign(_name=name, _team=token(col(df, "PitcherTeam"))).sort_values(["_Group", "_no", "_Row"], kind="stable")
    settled, unresolved = 0, []
    for i in flagged:
        copies = raw.loc[uid.eq(str(df.at[i, "PitchUID"]).strip()).fillna(False)]
        names = {clean(v) for v in copies["Pitcher"]} - {""}
        if len(names) <= 1:
            continue  # only an ID or the batter differs
        g = order[order["_Group"].eq(df.at[i, "_Group"]) & order["_team"].eq(clean(df.at[i, "PitcherTeam"]) if "PitcherTeam" in df else "")]
        at = g.index.get_loc(i)
        ok = ~g["IdentityConflict"].astype(bool)
        before, after = g["_name"].iloc[:at][ok.iloc[:at]], g["_name"].iloc[at + 1:][ok.iloc[at + 1:]]
        if len(before) and len(after) and before.iloc[-1] == after.iloc[0] and before.iloc[-1] in names:
            name[i] = before.iloc[-1]
            settled += 1
        else:
            unresolved.append(i)
    # spelling variants: same ID and nearly the same name
    merged = 0
    pairs = pd.DataFrame({"n": name, "i": pid})
    pairs = pairs[pairs["i"].ne("") & pairs["n"].ne("")].value_counts().reset_index(name="k")
    alias, strong = {}, 0
    for _, g in pairs.groupby("i"):
        top = g.loc[g["k"].idxmax(), "n"]
        for n in g["n"]:
            if n != top:
                if SequenceMatcher(None, n, top).ratio() >= .85:
                    alias[n] = top
                    merged += 1
                else:
                    strong += 1
    for _ in range(3):
        name = name.map(lambda n: alias.get(n, n) if alias.get(alias.get(n, n)) != n else min(n, alias[n]))
    key = name.where(name.ne("") & ~name.index.isin(unresolved))
    day = game_day(df)
    teams = pd.DataFrame({"k": key, "d": day, "t": token(col(df, "PitcherTeam"))}).dropna().groupby(["k", "d"])["t"].nunique()
    clash = set(teams[teams.gt(1)].index.get_level_values("k"))
    key = key.where(~key.isin(clash))
    elig = df["Reason"].eq("eligible")
    facts = {"Eligible pitches flagged for player identity": int((elig & df["IdentityConflict"].astype(bool)).sum()), "Flagged pitches settled by the pitches around them": settled, "Flagged pitches excluded from pitcher results": len(unresolved),
             "Name spellings merged (same ID, nearly identical name)": merged, "Names sharing an ID but clearly different (left separate)": strong, "Names appearing for two teams on one day (excluded)": len(clash),
             "Eligible pitches without a usable pitcher": int((elig & key.isna()).sum())}
    return key, facts


def game_day(df):
    return df["GameID"].astype("string").str.extract(r"^(20\d{6})-", expand=False)


def game_order(d):
    """Games in time order: date, then the sequence number within the date."""
    n = pd.to_numeric(d["GameID"].astype("string").str.extract(r"-(\d+)$", expand=False), errors="coerce").fillna(0)
    return game_day(d) + "-" + n.astype(int).astype(str).str.zfill(3) + "|" + d["_Group"].astype(str)


def own_midpoint(d):
    """True for each pitcher's early games: whole games, in time order, until half of his pitches are reached."""
    t = d.groupby(["Player", "_Order"]).size().rename("n").reset_index().sort_values(["Player", "_Order"])
    c = t.groupby("Player")["n"].cumsum() - t["n"]
    t["early"] = c < t.groupby("Player")["n"].transform("sum") / 2
    return d.set_index(["Player", "_Order"]).index.map(t.set_index(["Player", "_Order"])["early"]).to_numpy(dtype=bool)
