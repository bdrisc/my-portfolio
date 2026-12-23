"""Read-only Phase 1 audit of the CCBL Location+ v2 notebook (revision 3).

    python location_plus_phase1_audit.py --data "<workbook.xlsx>" --notebook "Location+_v2.ipynb" --out <new folder outside the repo>

Optional:
    --saved-workbook "<LocationPlus_v2.xlsx>"  compare with the results saved by the original run
    --baseline                 refit the five original models unchanged (needs xgboost)
    --refits                   --baseline plus diagnostic refits: leak-free references, common 2025 weights,
                               incomplete plate appearances, frozen forward test. Same algorithms and settings.
    --allow-notebook-change    run even if the notebook code differs from the audited version

Re-check and sanitize a finished run without repeating the audit or any model:
    python location_plus_phase1_audit.py --sanitize "<run folder>" --data "<workbook.xlsx>"

The notebook's code is hashed before any of it runs. Only its function definitions (cells 0-5) are used;
its main() is never called. Inputs are only read. Two folders are written inside --out:
    share/    aggregates only; identifiers are replaced by neutral labels, then the full scan must pass
    private/  folds, identifiers and predictions. Do not commit or upload.
Exit codes: 0 all required checks passed, 2 a required check failed, 1 could not run.
"""
import argparse, copy, hashlib, importlib.metadata as md, io, json, platform, re, sys, types, warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED = {"Pitches": 111432, "Groups": 400, "Duplicate rows removed": 1409}
EXPECTED_SOURCE = "abdcea04040c2754a52d08adc051cba973220a77eec708b0aae7126fa0b2adf4"
SAVED = {  # MAE, RMSE, R2 printed in the committed notebook
    "Grouped training-mean baseline": (.13468, .21621, -.00003),
    "Context only": (.13512, .21642, -.00199),
    "Simple zone/polynomial baseline": (.11911, .21263, .03281),
    "Location XGBoost": (.11372, .20900, .06553),
    "Location + shape (comparison only)": (.11424, .20919, .06381),
}
KEY = "_PAKey"
SHAPE_COLUMNS = ("RelSpeed", "InducedVertBreak", "HorzBreak", "SpinRate", "RelHeight", "RelSide", "Extension", "VertApprAngle", "HorzApprAngle")
TOL = 1e-9
WALK = {"walk", "bb", "baseonballs", "intentionalwalk"}
STRIKEOUT = {"strikeout", "so", "k"}
OUT_RESULTS = {"out", "fielderschoice", "fielderschoiceout", "sacrifice", "sacrificefly", "error"}
HITS = {"single": "Single", "double": "Double", "triple": "Triple", "homerun": "HomeRun"}
RESULTS = {**{k: "Out" for k in OUT_RESULTS}, **HITS}


def clean(v):
    return "" if pd.isna(v) else re.sub(r"[\s_]", "", str(v).strip().lower())


def token(s):
    return s.astype("object").map(clean).astype("object")


def read_notebook(path):
    cells = json.loads(Path(path).read_text(encoding="utf-8"))["cells"]
    sources = ["".join(c["source"]).replace("\r\n", "\n") for c in cells[:6]]
    return sources, hashlib.sha256("\n#--\n".join(sources).encode()).hexdigest()


def load_notebook(path, allow_change=False):
    """Hash first; execute only if the code is the audited version or the caller overrides."""
    sources, digest = read_notebook(path)
    if digest != EXPECTED_SOURCE and not allow_change:
        raise SystemExit(f"Notebook code differs from the audited version; nothing was executed.\n  expected {EXPECTED_SOURCE}\n  found    {digest}\n"
                         "Review the change, then pass --allow-notebook-change to continue.")
    stub = False
    try:
        import xgboost  # noqa: F401
    except ImportError:
        stub = True
        fake = types.ModuleType("xgboost")
        fake.XGBRegressor = object
        sys.modules["xgboost"] = fake
    ns = {"__name__": "location_notebook"}
    for i, s in enumerate(sources):
        exec(compile(s, f"cell_{i}", "exec"), ns)
    return ns, digest, stub


def col(df, name):
    return df[name] if name in df.columns else pd.Series(pd.NA, index=df.index, dtype="object")


def num(df, name):
    return pd.to_numeric(col(df, name), errors="coerce").astype(float)


def blank(s):
    return s.isna() | s.astype("string").str.strip().fillna("").eq("")


class Report:
    def __init__(self):
        self.js, self.gates = {}, []

    def section(self, name):
        self.name = name
        self.js[name] = {}

    def facts(self, d):
        self.js[self.name].update({k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()})

    def gate(self, name, ok, detail="", hard=True):
        """hard: a failure stops refits and gives exit code 2. Otherwise it is a difference to explain."""
        self.gates.append({"Check": name, "Result": "PASS" if ok else ("FAIL" if hard else "DIFFERS"), "Detail": str(detail)})
        return bool(ok)

    def failed(self):
        return any(g["Result"] == "FAIL" for g in self.gates)

    def table(self, title, t, limit=None):
        self.js[self.name][title] = json.loads(t.to_json(orient="records", double_precision=8))


def show(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.5f}"
    return str(v).replace("|", "/")


def render_md(js, limit=60):
    out = ["# Location+ Phase 1 data audit (aggregates only)", ""]

    def table(rows):
        if not rows:
            return ["None.", ""]
        cols = list(rows[0])
        t = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(show(x.get(c)) for c in cols) + " |" for x in rows[:limit]]
        return t + ([f"({len(rows) - limit} more rows in summary.json)"] if len(rows) > limit else []) + [""]

    for name, body in js.items():
        out += [f"## {name}", ""]
        if isinstance(body, list):
            out += ["FAIL = a required check failed. DIFFERS = the run is valid but does not match the saved notebook.", ""] + table(body)
            continue
        facts = []
        for k, v in [*body.items(), (None, [])]:
            if isinstance(v, list):
                if facts:
                    out += ["| Check | Value |", "|---|---:|"] + [f"| {a} | {b:,} |" if isinstance(b, int) and not isinstance(b, bool) else f"| {a} | {b if isinstance(b, float) else show(b)} |" for a, b in facts] + [""]
                    facts = []
                if k is not None:
                    out += [f"**{k}**", ""] + table(v)
            else:
                facts.append((k, v))
    return "\n".join(out)


# ---------------------------------------------------------------- targets
class Targets:
    """Separates fitting count references from applying them. Reproduces the notebook's estimator exactly.

    spec "season": each season's published weights, as in the notebook.
    spec "common": the 2025 weights for every season.
    """

    def __init__(self, ns, full):
        self.ns, self.prior = ns, ns["COUNT_EXPECTANCY_PRIOR"]
        f = full.copy()
        call = token(col(f, "PitchCall"))
        b, s = f["Balls"], f["Strikes"]
        live = f["TerminalEvent"].isna()
        ball = live & call.isin(ns["BALL_CALLS"]) & b.lt(3)
        strike = live & (call.isin(ns["STRIKE_CALLS"]) | call.isin(ns["FOUL_CALLS"])) & s.lt(2)
        hold = live & call.isin(ns["FOUL_CALLS"]) & s.eq(2)
        f["_valid"] = ball | strike | hold
        txt = lambda x: x.fillna(-1).astype(int).astype(str)
        f["_post"] = txt(b + ball.astype(int)) + "-" + txt(s + strike.astype(int))
        seasons = sorted(f["Season"].dropna().astype(int).unique())
        self.base = seasons[0]
        weights = {z: ns["event_run_values_for_season"](z) for z in seasons}
        event = f["TerminalEvent"].astype("object")
        season_value = pd.Series(np.nan, index=f.index)
        for z in seasons:
            m = f["Season"].eq(z).fillna(False).astype(bool)
            season_value[m] = event[m].map(weights[z]).astype(float)
        f["_t_season"], f["_t_common"] = season_value, event.map(weights[self.base]).astype(float)
        for k in ("season", "common"):
            f["_v_" + k] = f.groupby(KEY)["_t_" + k].transform("max")
        self.f = f

    def fit(self, rows, spec="season"):
        x = rows.loc[rows["_v_" + spec].notna()].drop_duplicates([KEY, "Count"])
        v = "_v_" + spec
        overall = x.groupby("Count")[v].mean()
        g = x.groupby(["Season", "Count"])[v].agg(["mean", "size"])
        pooled = overall.reindex(g.index.get_level_values("Count")).to_numpy()
        return (g["size"] * g["mean"] + self.prior * pooled) / (g["size"] + self.prior)

    def transform(self, rows, ref, spec="season", season=None):
        z = rows["Season"] if season is None else pd.Series(season, index=rows.index)
        look = lambda count: ref.reindex(pd.MultiIndex.from_arrays([z, count])).to_numpy(dtype=float)
        after = np.where(rows["_valid"], look(rows["_post"]), np.nan)
        after = np.where(rows["TerminalEvent"].notna() & rows["_t_" + spec].notna(), rows["_t_" + spec], after)
        return pd.Series(after - look(rows["Count"]), index=rows.index)

    def self_check(self):
        mine, old = self.transform(self.f, self.fit(self.f)), self.f["TargetRV"].astype(float)
        both = mine.notna() & old.notna()
        gap = float((mine[both] - old[both]).abs().max()) if both.any() else np.inf
        return gap, int(mine.notna().ne(old.notna()).sum())


def rebuild_events(ns, p, base=None):
    """Independent copy of the notebook's event rules, used only to prove the alias lists agree."""
    call, res, kbb, par = (token(col(p, c)) for c in ("PitchCall", "PlayResult", "KorBB", "PAResult"))
    e = res.map(RESULTS).astype("object")
    e[e.isna() & call.isin(ns["IN_PLAY_CALLS"]) & num(p, "OutsOnPlay").gt(0)] = "Out"
    e[call.eq("hitbypitch")] = "HBP"
    e[kbb.isin(WALK) | par.isin(WALK)] = "BB"
    e[kbb.isin(STRIKEOUT) | par.isin(STRIKEOUT)] = "Out"
    e[p["Balls"].eq(3) & call.isin(ns["BALL_CALLS"])] = "BB"
    e[p["Strikes"].eq(2) & call.isin(ns["STRIKE_CALLS"])] = "Out"
    return e


def alias_mismatches(ns, full):
    """Every distinct result combination in the data plus every known alias, one plate appearance each."""
    fields = [c for c in ["PitchCall", "PlayResult", "KorBB", "PAResult", "OutsOnPlay"] if c in full.columns]
    seen = full[fields + ["Balls", "Strikes"]].drop_duplicates()
    extra = [dict(PitchCall="InPlay", PlayResult=x) for x in RESULTS] + [dict(PitchCall=c, **{k: x}) for x in WALK | STRIKEOUT for k in ("KorBB", "PAResult") for c in ("BallCalled", "StrikeSwinging")]
    extra += [dict(PitchCall=c) for g in ("BALL_CALLS", "STRIKE_CALLS", "FOUL_CALLS", "IN_PLAY_CALLS") for c in ns[g]] + [dict(PitchCall="HitByPitch"), dict(PitchCall="InPlay", OutsOnPlay=1)]
    extra = pd.DataFrame([{**x, "Balls": b, "Strikes": k} for x in extra for b, k in ((0, 0), (3, 2))])
    bad = total = 0
    for p in (seen.reset_index(drop=True), extra):
        p = p.assign(**{KEY: np.arange(len(p)).astype(str), "PitchNo": 1})
        theirs = ns["identify_terminal_events"](p).astype("object").fillna("-")
        bad += int(theirs.ne(rebuild_events(ns, p).fillna("-")).sum())
        total += len(p)
    return bad, total


# ---------------------------------------------------------------- duplicate and re-exported games
def game_candidates(one, full_folds):
    """Pairs of GameUIDs that look like the same game. Candidates only: nothing is merged."""
    if "GameUID" not in one:
        return pd.DataFrame()
    g = one["GameUID"].astype("string")
    found = {}
    keys = {"radar": (["Pitcher", "RelSpeed", "PlateLocSide", "PlateLocHeight"], 3), "sequence": (["Date", "Pitcher", "Batter", "Inning", "PAofInning", "PitchofPA"], None)}
    for how, (names, digits) in keys.items():
        if not set(names) <= set(one.columns):
            continue
        k = one[names].copy()
        if digits:
            for c in names[1:]:
                k[c] = pd.to_numeric(k[c], errors="coerce").round(digits)
        ok = k.notna().all(axis=1) & g.notna()
        k = k[ok].astype(str).agg("|".join, axis=1)
        t = pd.DataFrame({"k": k, "g": g[ok]}).drop_duplicates()
        t = t[t["k"].duplicated(keep=False)]
        for _, games in t.groupby("k")["g"]:
            u = sorted(games)
            for i in range(len(u)):
                for j in range(i + 1, len(u)):
                    found.setdefault((u[i], u[j]), Counter())[how] += 1
    if "GameID" in one:
        ids = pd.DataFrame({"i": one["GameID"].astype("string"), "g": g}).dropna().drop_duplicates()
        for _, games in ids.groupby("i")["g"]:
            u = sorted(games)
            for i in range(len(u)):
                for j in range(i + 1, len(u)):
                    found.setdefault((u[i], u[j]), Counter())["same_id"] = 1
    size = g.value_counts()
    day = one.groupby(g)["Date"].first().astype(str) if "Date" in one else pd.Series(dtype=str)
    rows = []
    for (a, b), c in found.items():
        small = min(size[a], size[b])
        overlap = 100 * max(c["radar"], c["sequence"]) / small
        rows.append({"GameA": a, "GameB": b, "PitchesA": int(size[a]), "PitchesB": int(size[b]), "SharedRadar": c["radar"], "SharedSequence": c["sequence"], "SameGameID": bool(c["same_id"]),
                     "SameDate": day.get(a) == day.get(b), "OverlapPct": overlap, "DifferentFolds": full_folds.get(a) != full_folds.get(b)})
    t = pd.DataFrame(rows)
    if len(t):
        t["Band"] = np.select([t["OverlapPct"].ge(95), t["OverlapPct"].ge(50), t["OverlapPct"].ge(5)], ["95%+ shared (likely re-export)", "50-95% shared", "5-50% shared"], np.where(t["SameGameID"], "Same GameID, under 5% shared (possible split game)", "Under 5% shared (likely chance)"))
    return t


def audit(ns, raw_in, r, priv):
    global_clean = ns["_clean_token"]
    assert all(clean(v) == global_clean(v) for v in ["In_Play ", None, "Hit By Pitch", 3, np.nan])
    raw = ns["coalesce_duplicate_excel_columns"](raw_in)

    # ---- duplicates, all columns -------------------------------------------------
    r.section("Duplicates")
    uid = col(raw, "PitchUID").astype("string").str.strip()
    has = uid.notna() & uid.ne("")
    rep = has & uid.duplicated(keep=False)
    d = raw.loc[rep].astype("string").fillna("<blank>")
    differs = d.groupby(uid[rep]).nunique().gt(1) if rep.any() else pd.DataFrame()
    if "PitchUID" in differs:
        differs = differs.drop(columns="PitchUID")
    conflict = differs.any(axis=1) if len(differs) else pd.Series(dtype=bool)
    suffix = [c for c in raw_in.columns if pd.Series([str(c)]).str.contains(r"\.\d+$").iloc[0]]
    merged = 0
    for c in suffix:
        base = str(c).rsplit(".", 1)[0]
        if base in raw_in:
            a, b = raw_in[base], raw_in[c]
            merged += int((a.notna() & b.notna() & a.astype("string").ne(b.astype("string"))).sum())
    r.facts({"Raw rows": len(raw), "Blank PitchUID": int((~has).sum()), "Repeated PitchUIDs": int(uid[rep].nunique()),
             "Rows a keep-last rule removes": int((has & uid.duplicated()).sum()),
             "Largest number of copies": int(uid[rep].value_counts().max()) if rep.any() else 0,
             "Repeated PitchUIDs identical in every column": int((~conflict).sum()), "Repeated PitchUIDs that conflict": int(conflict.sum()),
             "Games touched": int(col(raw, "GameUID")[rep].nunique()),
             "Suffixed duplicate columns coalesced": len(suffix), "Coalesced cells where both copies disagree": merged})
    if len(differs):
        n = differs.sum().loc[lambda s: s > 0].sort_values(ascending=False)
        r.table("Columns that differ between copies", n.rename_axis("Column").reset_index(name="PitchUIDs"))
        differs.loc[conflict].to_csv(priv / "conflicting_pitchuids.csv")
    one = raw.loc[~(has & uid.duplicated(keep="last"))]
    if "GameUID" in raw and rep.any():
        per = pd.DataFrame({"g": raw["GameUID"].astype("string"), "rep": rep}).groupby("g")["rep"].agg(["sum", "size"])
        per = per[per["sum"].gt(0)]
        per["Pct"] = 100 * per["sum"] / per["size"]
        per.to_csv(priv / "games_with_repeated_pitchuids.csv")
        full_copy = per["Pct"].ge(99)
        r.facts({"Games where 99%+ of rows are repeated (whole game pasted twice)": int(full_copy.sum()), "...rows in those games": int(per.loc[full_copy, "size"].sum()), "Games only partly repeated": int((~full_copy).sum())})
        spans = raw.loc[rep].groupby(uid[rep])["GameUID"].nunique().gt(1)
        r.facts({"Repeated PitchUIDs spanning 2+ GameUIDs": int(spans.sum())})
    for label, keys in {
        "same radar readings under different PitchUIDs": ["RelSpeed", "SpinRate", "PlateLocSide", "PlateLocHeight", "RelHeight", "RelSide"],
        "same date, matchup and PA position": ["Date", "Pitcher", "Batter", "Inning", "Top/Bottom", "PAofInning", "PitchofPA"],
        "same GameUID and PitchNo": ["GameUID", "PitchNo"],
    }.items():
        if set(keys) <= set(one.columns):
            k = one[keys].dropna()
            m = k.duplicated(keep=False)
            games = one.loc[k.index[m]].groupby([k.loc[m, c] for c in keys])["GameUID"].nunique() if m.any() and "GameUID" in one else pd.Series(dtype=int)
            r.facts({f"After dedup, rows with {label}": int(m.sum()), f"...of those sets, spanning 2+ GameUIDs ({label})": int((games > 1).sum())})

    # ---- run the notebook's preparation, capturing the frame before exclusions ----
    seen = {}
    original = ns["build_missing_target_audit"]
    ns["build_missing_target_audit"] = lambda x: (seen.__setitem__("full", x.copy()), original(x))[1]
    model, _, inferred, count_table, quality, _, missing = ns["prepare_data"](raw_in)
    ns["build_missing_target_audit"] = original
    full = seen["full"]
    src = raw.loc[full.index]
    r.section("Reproduction of notebook preparation")
    q = dict(zip(quality["Metric"], quality["Value"]))
    got = {"Pitches": len(model), "Groups": model["_Group"].nunique(), "Duplicate rows removed": int(q.get("Duplicate rows removed", 0))}
    r.table("Against saved notebook output", pd.DataFrame([{"Quantity": k, "Notebook": v, "This run": int(got[k]), "Match": bool(got[k] == v)} for k, v in EXPECTED.items()]))
    r.table("Notebook quality table", quality.astype({"Value": "string"}))
    r.facts({"Counts were inferred": str(inferred)})
    r.table("Missing target reasons", missing)
    r.table("Count reference table", count_table)
    r.gate("Notebook pitches, groups and removals reproduced", all(got[k] == v for k, v in EXPECTED.items()), got, hard=False)
    v00 = count_table.loc[count_table["Count"].eq("0-0"), ["Season", "SeasonMean"]].copy()
    v00["RperPA constant"] = v00["Season"].map(lambda s: ns["CCBL_WOBA_CONSTANTS"][int(s)]["RperPA"])
    r.table("0-0 mean outcome against published R/PA", v00)

    # ---- folds, needed by the candidate table ----
    splits = list(ns["GroupKFold"](n_splits=min(ns["N_SPLITS"], model["_Group"].nunique())).split(model, model["TargetRV"], groups=model["_Group"]))
    fold = pd.Series(-1, index=model.index)
    for n, (_, te) in enumerate(splits):
        fold.iloc[te] = n + 1
    game_fold = fold.groupby(model["_Group"]).first()
    r.section("Candidate duplicate games (not merged)")
    cand = game_candidates(one, game_fold.to_dict())
    cand.to_csv(priv / "candidate_duplicate_games.csv", index=False)
    r.facts({"Candidate game pairs": len(cand)})
    if len(cand):
        r.table("Candidate pairs by overlap", cand.groupby("Band").agg(Pairs=("Band", "size"), SameDate=("SameDate", "sum"), SharedGameNumber=("SameGameID", "sum"), InDifferentFolds=("DifferentFolds", "sum"),
                PitchesInSmallerGame=("OverlapPct", lambda x: int(cand.loc[x.index, ["PitchesA", "PitchesB"]].min(axis=1).sum()))).reset_index())

    # ---- identifiers and seasons ----
    r.section("Games and seasons")
    g = pd.DataFrame({"u": col(src, "GameUID"), "i": col(src, "GameID")}).astype("string")
    pairs = g.dropna().drop_duplicates()
    size = model.groupby("_Group").size()
    r.facts({"Blank GameUID": int(blank(g["u"]).sum()), "Blank GameID": int(blank(g["i"]).sum()),
             "...blank GameUID but GameID present": int((blank(g["u"]) & ~blank(g["i"])).sum()),
             "GameIDs with 2+ GameUIDs": int(pairs.groupby("i")["u"].nunique().gt(1).sum()), "GameUIDs with 2+ GameIDs": int(pairs.groupby("u")["i"].nunique().gt(1).sum()),
             "Groups spanning 2+ seasons": int(full.groupby("_Group")["Season"].nunique().gt(1).sum()),
             "Median pitches per group": float(size.median()), "Groups under 150 pitches": int(size.lt(150).sum()), "Groups over 400 pitches": int(size.gt(400).sum())})
    years = {}
    for c in ["Date", "LocalDateTime", "UTCDate", "UTCDateTime"]:
        if c in src:
            years[c] = pd.to_datetime(src[c], errors="coerce", utc=True).dt.year
    if "GameID" in src:
        years["GameID"] = pd.to_numeric(src["GameID"].astype("string").str.extract(r"^(20\d{2})", expand=False), errors="coerce")
    y = pd.DataFrame(years).astype(float)
    r.facts({"Rows where season sources disagree": int(y.nunique(axis=1).gt(1).sum())})
    month = pd.to_datetime(col(src, "Date"), errors="coerce", utc=True).dt.strftime("%Y-%m").fillna("unparsed")
    r.table("Season source and month coverage", pd.DataFrame({"Season": full["Season"], "Source": full["_SeasonSource"], "Month": month, "g": full["_Group"]})
            .groupby(["Season", "Source", "Month"], dropna=False).agg(Pitches=("g", "size"), Games=("g", "nunique")).reset_index())
    for c in ["Level", "League", "Stadium"]:
        if c in src:
            r.table(f"{c} values", pd.DataFrame({"Season": full["Season"], c: src[c]}).groupby(["Season", c], dropna=False).size().reset_index(name="Pitches"))

    # ---- pitch types ----
    r.section("Pitch classification")
    used = pd.Series("none", index=src.index)
    for c in reversed(ns["PITCH_TYPE_PRIORITY"]):
        if c in src:
            used = used.mask(~blank(src[c]), c)
    r.table("Label source by season", pd.DataFrame({"Season": full["Season"], "Source": used}).value_counts().reset_index(name="Pitches"))
    good = ns["PUBLISHED_PITCH_TYPES"]
    norm = {c: src[c].map(ns["normalize_pitch_type"]) for c in ns["PITCH_TYPE_PRIORITY"] if c in src}
    unusable = ~full["PitchType"].isin(good)
    later = pd.Series(False, index=src.index)
    for s in norm.values():
        later |= s.isin(good)
    r.facts({"Pitches typed Undefined/Other/unmapped": int(unusable.sum()), "...in the modeled sample": int((~model["PitchType"].isin(good)).sum()),
             "...where another label column has a usable type": int((unusable & later).sum())})
    r.table("Resolved types outside the published set", full.loc[unusable, "PitchType"].value_counts().rename_axis("Type").reset_index(name="Pitches"))
    if {"MyPitchType", "TaggedPitchType"} <= set(norm):
        both = norm["MyPitchType"].isin(good) & norm["TaggedPitchType"].isin(good)
        r.facts({"Manual and tagged both usable": int(both.sum()), "...and they agree (%)": round(100 * float(norm["MyPitchType"][both].eq(norm["TaggedPitchType"][both]).mean()), 2) if both.any() else None})

    # ---- coordinates, handedness ----
    r.section("Coordinates and handedness")
    side, height = full["PlateLocSide"], full["PlateLocHeight"]
    r.facts({"Missing side or height": int((side.isna() | height.isna()).sum()), "Exactly (0, 0)": int((side.eq(0) & height.eq(0)).sum()),
             "Side outside -5 to 5 ft": int((side.notna() & ~side.between(-5, 5)).sum()), "Height outside -2 to 7 ft": int((height.notna() & ~height.between(-2, 7)).sum()),
             "Height below 0 ft (kept by notebook)": int(height.between(-2, 0, inclusive="left").sum())})
    r.table("Coordinate quantiles (ft)", pd.concat({(int(s), n): full.loc[full["Season"].eq(s), n].quantile([.001, .01, .5, .99, .999]).set_axis(["p0.1", "p1", "p50", "p99", "p99.9"]) for s in sorted(full["Season"].dropna().unique()) for n in ["PlateLocSide", "PlateLocHeight"]}, axis=1).T
            .rename_axis(["Season", "Axis"]).reset_index())
    hand = full.groupby(["PitcherHand", "BatterHand"]).size().reset_index(name="Pitches")
    r.table("Handedness", hand)
    known = full[full["PitcherHand"].isin(["L", "R"])]
    inpa = full[full["BatterHand"].isin(["L", "R"])]
    r.facts({"Pitchers recorded with both hands": int(known.groupby("Pitcher")["PitcherHand"].nunique().gt(1).sum()),
             "PAs where batter side changes": int(inpa.groupby(KEY)["BatterHand"].nunique().gt(1).sum())})
    r.table("Location measured, by pitch call", pd.DataFrame({"Call": token(col(src, "PitchCall")), "Missing": (side.isna() | height.isna())}).groupby("Call")["Missing"].agg(Pitches="size", MissingPct=lambda x: 100 * x.mean()).reset_index())

    # ---- plate appearances: recorded and inferred counts kept apart ----
    have = {c: c in src.columns for c in ("Balls", "Strikes")}
    recorded = all(have.values())
    w = full.copy()
    w["_no"], w["_call"] = num(w, "PitchNo"), token(col(src, "PitchCall"))
    w["_rb"], w["_rs"] = num(src, "Balls"), num(src, "Strikes")
    slim = pd.DataFrame({c: full[c] for c in ["_Group", "_RowOrder", "PitchofPA", "PitchCall"] if c in full}).assign(PitchNo=w["_no"])
    w["_ib"], w["_is"] = ns["infer_pre_pitch_counts"](slim)
    w = w.sort_values(["_Group", "_no", "_RowOrder"], kind="stable")
    pa = w.groupby(KEY, sort=False)
    last, first = ~w.duplicated(KEY, keep="last"), ~w.duplicated(KEY)
    r.section("Recorded counts")
    r.facts({"Balls column present": str(have["Balls"]), "Strikes column present": str(have["Strikes"]), "Counts used by the notebook": "recorded" if recorded else "inferred"})
    w["_break"] = False
    if recorded:
        b, s = w["_rb"], w["_rs"]
        nb, nst = b + w["_call"].isin(ns["BALL_CALLS"]), s + (w["_call"].isin(ns["STRIKE_CALLS"]) | (w["_call"].isin(ns["FOUL_CALLS"]) & s.lt(2)))
        xb, xs = pa["_rb"].shift(-1), pa["_rs"].shift(-1)
        testable = ~last & b.notna() & s.notna() & xb.notna() & xs.notna()
        w["_break"] = testable & ~(xb.eq(nb) & xs.eq(nst))
        r.facts({"Blank Balls or Strikes": int((b.isna() | s.isna()).sum()), "Outside 0-3 / 0-2 (silently clipped)": int(((b.notna() & ~b.between(0, 3)) | (s.notna() & ~s.between(0, 2))).sum()),
                 "PAs whose first recorded count is not 0-0": int((first & b.notna() & s.notna() & ~(b.eq(0) & s.eq(0))).sum()),
                 "Pitch-to-pitch steps": int((~last).sum()), "...not testable because a count is blank": int((~last & ~testable).sum()), "...next recorded count is not what the call implies": int(w["_break"].sum())})
        br = w.assign(NextB=xb, NextS=xs).loc[w["_break"]]
        r.table("Most common broken steps", br.groupby(["_call", "_rb", "_rs", "NextB", "NextS"], dropna=False).size().sort_values(ascending=False).reset_index(name="Steps"), 25)
    else:
        r.facts({"Recorded-count continuity": "not available; the notebook replaces BOTH columns with inferred counts when either is missing"})
    r.section("Inferred counts")
    r.facts({"Note": "Rebuilt from PitchCall and PitchofPA. Continuity is not tested because inferred counts are consistent by construction.",
             "Blank PitchofPA": int(num(w, "PitchofPA").isna().sum()), "PAs whose first inferred count is not 0-0": int((first & ~(w["_ib"].eq(0) & w["_is"].eq(0))).sum()),
             "PAs where the inferred count resets partway": int((~first & w["_ib"].eq(0) & w["_is"].eq(0)).groupby(w[KEY]).any().sum())})
    if recorded:
        okc = w["_rb"].notna() & w["_rs"].notna()
        same = w["_rb"].eq(w["_ib"]) & w["_rs"].eq(w["_is"])
        r.facts({"Recorded and inferred agree (%)": round(100 * float(same[okc].mean()), 3) if okc.any() else None, "Pitches where they differ": int((okc & ~same).sum()), "PAs where they differ": int(w.loc[okc & ~same, KEY].nunique())})
        r.table("Recorded versus inferred, where different", w.loc[okc & ~same].groupby(["_rb", "_rs", "_ib", "_is"]).size().sort_values(ascending=False).reset_index(name="Pitches").rename(columns={"_rb": "RecB", "_rs": "RecS", "_ib": "InfB", "_is": "InfS"}), 20)

    r.section("Plate appearances")
    contiguous = w[KEY].ne(w.groupby("_Group", sort=False)[KEY].shift())
    pos = num(w, "PitchofPA")
    r.facts({**{f"Blank {c}": int(blank(src[c]).sum()) for c in ["Inning", "Top/Bottom", "PAofInning", "PitchNo"] if c in src}, "Plate appearances": int(w[KEY].nunique()),
             "...with 2+ batters": int(pa["Batter"].nunique().gt(1).sum()) if "Batter" in w else None, "...split into non-adjacent runs of pitches": int(contiguous.groupby(w[KEY]).sum().gt(1).sum()),
             "...with 2+ rows sharing the terminal PitchNo": int(pa["TerminalEvent"].count().gt(1).sum()), "...with PitchofPA not running 1..n": int((pos.ne(pa.cumcount() + 1)).groupby(w[KEY]).any().sum())})
    w["_v0"] = w["Season"].map(count_table[count_table["Count"].eq("0-0")].set_index("Season")["CountRunValue"]).astype(float)
    w["_term"] = w["PostStateRV"].where(w["TerminalEvent"].notna())
    p = pa.agg(total=("TargetRV", "sum"), missing=("TargetRV", lambda x: x.isna().any()), term=("_term", "max"), v0=("_v0", "first"), broke=("_break", "any"), game=("_Group", "first"), n=("TargetRV", "size"))
    p["resid"] = p["total"] - (p["term"] - p["v0"])
    p["State"] = np.select([p["term"].isna(), p["missing"], p["resid"].abs().le(TOL)], ["No terminal event", "Terminal, but a pitch has no target", "Reconciles"], "Does not reconcile")
    r.table("Run-value reconciliation: sum of pitch RV = outcome - V(0-0)", p.groupby("State").agg(PAs=("n", "size"), Pitches=("n", "sum"), MeanAbsResidual=("resid", lambda x: x.abs().mean()), MaxAbsResidual=("resid", lambda x: x.abs().max()), WithBrokenCount=("broke", "sum")).reset_index())
    p.loc[p["State"].ne("Reconciles")].to_csv(priv / "unreconciled_pas.csv")
    kept = pd.Series(w.index.isin(model.index), index=w.index).groupby(w[KEY]).agg(["any", "all"])
    r.facts({"PAs only partly inside the modeled sample": int((kept["any"] & ~kept["all"]).sum())})
    incomplete = w[KEY].map(p["term"].isna()).astype(bool)

    # E10: what ends an incomplete plate appearance
    end = w.loc[last].copy()
    end["_i"], end["_h"] = col(end, "Inning").astype("string"), col(end, "Top/Bottom").astype("string")
    grp = end.groupby("_Group", sort=False)
    nxt = grp["_i"].shift(-1).fillna("END") + grp["_h"].shift(-1).fillna("")
    end["Position"] = np.where(nxt.eq(end["_i"].fillna("") + end["_h"].fillna("")), "Mid half-inning", np.where(nxt.eq("END"), "Last PA of game", "Last PA of half-inning"))
    end["LastCall"], end["LastPlayResult"] = end["_call"], token(col(end, "PlayResult"))
    inc = end.loc[incomplete.loc[end.index]]
    r.table("E10 incomplete PAs: position, final call and result", inc.groupby(["Season", "Position", "LastCall", "LastPlayResult"], dropna=False).size().sort_values(ascending=False).reset_index(name="PAs"), 30)
    keep = ~incomplete.reindex(model.index)
    tgt = model["TargetRV"].astype(float)
    r.table("E10 target with and without incomplete PAs", pd.DataFrame([{"Sample": n, "Pitches": int(m.sum()), "MeanTarget": float(tgt[m].mean()), "SDTarget": float(tgt[m].std(ddof=0)), "ZonePct": 100 * float(model.loc[m, "InZone"].mean())}
            for n, m in {"Including incomplete": keep | True, "Excluding incomplete": keep, "Incomplete only": ~keep}.items() if m.any()]))

    # ---- events ----
    r.section("Event mapping")
    bad, total = alias_mismatches(ns, full)
    r.gate("Event aliases match the notebook", bad == 0, f"{bad} mismatches in {total} distinct combinations")
    rb, rs = (num(src, "Balls"), num(src, "Strikes")) if recorded else (full["Balls"], full["Strikes"])
    outs, call, kbb, par, res = num(src, "OutsOnPlay"), token(col(src, "PitchCall")), token(col(src, "KorBB")), token(col(src, "PAResult")), token(col(src, "PlayResult"))
    hit = token(col(src, "TaggedHitType"))
    auto = token(col(src, "AutoHitType"))
    bunt = hit.str.contains("bunt") | auto.str.contains("bunt")
    assigned = full["TerminalEvent"].astype("object").where(full["TerminalEvent"].notna(), "(not terminal)")
    bip, walk, k = call.isin(ns["IN_PLAY_CALLS"]), kbb.isin(WALK) | par.isin(WALK), kbb.isin(STRIKEOUT) | par.isin(STRIKEOUT)
    ball, strike, foul = (call.isin(ns[c]) for c in ("BALL_CALLS", "STRIKE_CALLS", "FOUL_CALLS"))
    empty, batted, fc, sac = res.isin({"", "undefined"}), res.isin(set(RESULTS)), res.str.startswith("fielderschoice"), res.str.startswith("sacrifice")
    ibb = call.eq("ballintentional") | kbb.eq("intentionalwalk") | par.eq("intentionalwalk")
    e8 = bip & empty & ~walk & ~k & outs.gt(0)
    masks = {"E1 reached on error, in play": bip & res.eq("error"), "E2 fielder's choice, 0 outs": bip & fc & outs.eq(0), "E2 fielder's choice, 1+ outs": bip & fc & outs.gt(0), "E2 fielder's choice, outs blank": bip & fc & outs.isna(),
             "E3 sacrifice, tagged or auto bunt": sac & bunt, "E3 sacrifice, not a bunt": sac & ~bunt, "E4 intentional-ball or intentional-walk pitches": ibb, "E4 walk recorded before ball 4": walk & rb.lt(3),
             "E5 strikeout recorded on a ball call": k & ball, "E5 walk recorded on a strike call": walk & strike, "E5 strikeout recorded before strike 3": k & rs.lt(2), "E5 walk and strikeout both recorded": walk & k,
             "E5 ball 4 without a recorded walk": ball & rb.eq(3) & ~walk, "E5 strike 3 without a recorded strikeout": strike & rs.eq(2) & ~k,
             "E6 out/error/FC/sacrifice result, not in play": ~bip & batted & ~res.isin(set(HITS)), "E6 HIT result, not in play": ~bip & res.isin(set(HITS)), "E6 ...any of these used as the terminal value": ~bip & batted & assigned.eq(res.map(RESULTS)) & ~(k & assigned.eq("Out")) & ~(strike & rs.eq(2)),
             "E6 in play with a walk or strikeout recorded": bip & (walk | k), "E6 in play with a base-running result only": bip & res.isin({"stolenbase", "caughtstealing"}),
             "E7 interference calls": call.str.contains("interference"), "E8 in play, no result, no out recorded": bip & empty & ~walk & ~k & ~outs.gt(0), "E8 in play, no result, out recorded (notebook: Out)": e8,
             "E9 strikeout with a non-out PlayResult": k & ~res.isin({"", "undefined", "out"}), "E10 pitches in incomplete PAs": incomplete.reindex(full.index), "E11 PitchCall not recognized": ~(ball | strike | foul | bip | call.eq("hitbypitch"))}
    seasons = sorted(full["Season"].dropna().astype(int).unique())
    r.facts({"Counts used for the E4 and E5 checks": "recorded" if recorded else "inferred"})
    r.table("Decision counts by season", pd.DataFrame([{"Case": n, **{str(z): int((m & full["Season"].eq(z)).sum()) for z in seasons}, "Modeled": int(m.reindex(model.index).sum())} for n, m in masks.items()]))
    kind = pd.Series(np.select([bip, ball, strike, foul, call.eq("hitbypitch")], ["in play", "ball", "strike", "foul", "hit by pitch"], "other"), index=full.index)
    r.table("E6 PlayResult by type of call", pd.DataFrame({"PlayResult": res, "CallType": kind, "Assigned": assigned})[~empty].value_counts().reset_index(name="Pitches"), 60)
    q = pd.DataFrame({"HitType": hit.where(hit.ne(""), auto), "OutsOnPlay": outs, "FirstPAofHalf": num(src, "PAofInning").eq(1), "ExitSpeed": num(src, "ExitSpeed").notna()})
    o_now = num(w, "Outs")
    half = [w["_Group"], col(w, "Inning").astype("string"), col(w, "Top/Bottom").astype("string")]
    step = (o_now.groupby(half, dropna=False).shift(-1) - o_now).reindex(full.index)
    q["OutsAddedByNextPitch"] = step.map(lambda v: "no later pitch" if pd.isna(v) else str(int(v)))
    q["Batter out proven"] = np.where(q["FirstPAofHalf"], "yes: bases empty", "not from these fields")
    r.table("E8 evidence for in-play pitches with no result but an out recorded", q[e8].groupby(["HitType", "OutsOnPlay", "OutsAddedByNextPitch", "ExitSpeed", "Batter out proven"], dropna=False).size().sort_values(ascending=False).reset_index(name="Pitches"), 30)
    r.table("All result combinations", pd.DataFrame({"PitchCall": call, "KorBB": kbb, "PlayResult": res, "Assigned": assigned}).value_counts().reset_index(name="Pitches"), 80)

    # ---- folds, target self-check and target definitions (no refitting) ----
    r.section("Folds and target definitions")
    gf = pd.DataFrame({"g": model["_Group"], "Season": model["Season"], "Fold": fold})
    gf.groupby("g").agg(Season=("Season", "first"), Fold=("Fold", "first"), Pitches=("Fold", "size")).to_csv(priv / "legacy_game_folds.csv")
    split = int(gf.groupby("g")["Fold"].nunique().gt(1).sum())
    r.gate("No game crosses folds", split == 0 and fold.gt(0).all(), f"{split} games split")
    r.facts({"Fold map digest": hashlib.sha256(gf.groupby("g")["Fold"].first().to_csv(lineterminator="\n").encode()).hexdigest()[:16], "Groups tied on pitch count (fold order depends on sort)": int(size.duplicated(keep=False).sum())})
    r.table("Folds", gf.groupby("Fold").agg(Games=("g", "nunique"), Pitches=("g", "size"), Pct2026=("Season", lambda x: 100 * x.eq(2026).mean())).reset_index())
    T = Targets(ns, full)
    gap, pattern = T.self_check()
    r.gate("Target rebuilt within tolerance", gap <= TOL, f"largest gap {gap:.3g}, tolerance {TOL:g}")
    r.gate("Same pitches have a target as in the notebook", pattern == 0, f"{pattern} rows differ")
    finite = int((~np.isfinite(model["TargetRV"].astype(float))).sum())
    r.gate("Every modeled pitch has a finite target", finite == 0, f"{finite} non-finite of {len(model)}")
    T.f["_fold"] = T.f["_Group"].map(game_fold)
    m = T.f.loc[model.index]
    old = m["TargetRV"].astype(float)
    refs, clean_y = {}, {}
    for spec in ("season", "common"):
        y = pd.Series(np.nan, index=m.index)
        for n in sorted(fold.unique()):
            refs[spec, n] = T.fit(T.f[T.f["_fold"].notna() & T.f["_fold"].ne(n)], spec)
            y[fold.eq(n)] = T.transform(m[fold.eq(n)], refs[spec, n], spec)
        clean_y[spec] = y
        r.gate(f"Leak-free targets are finite ({spec} weights)", np.isfinite(y).all(), f"{int((~np.isfinite(y)).sum())} non-finite of {len(y)}")
    r.table("Event-weight specifications", pd.DataFrame([
        {"Specification": "Season-specific", "Weights": "2025 for 2025; 2026 for 2026", "Status": "External and retrospective: each season's constants were set with knowledge of that season, including held-out games"},
        {"Specification": "Common frozen 2025", "Weights": "2025 for both", "Status": "Retrospective for 2025. Historically available for 2026, if the 2025 constants were final before the 2026 season"},
        {"Specification": "Count references, cross-validation", "Weights": "n/a", "Status": "Estimated on training games only"},
        {"Specification": "Count references, forward test", "Weights": "n/a", "Status": "Estimated on 2025 only; historically available for 2026"}]))
    diffs = [("Leak-free references, season weights, vs original", clean_y["season"], old), ("Leak-free references, common 2025 weights, vs original", clean_y["common"], old)]
    seasons = sorted(m["Season"].astype(int).unique())
    if len(seasons) > 1:
        frozen = T.fit(T.f[T.f["Season"].eq(seasons[0])], "common")
        y = T.transform(m, frozen, "common", seasons[0])
        clean_y["frozen"] = y
        r.gate("Frozen forward targets are finite", np.isfinite(y).all(), f"{int((~np.isfinite(y)).sum())} non-finite of {len(y)}")
        diffs += [(f"Frozen {seasons[0]} weights and references on {z}, vs original", y[m["Season"].eq(z)], old[m["Season"].eq(z)]) for z in seasons]
    r.table("Change in target, no refitting", pd.DataFrame([{"Definition": n, "Pitches": len(y), "MeanAbsChange": float((y - o).abs().mean()), "MaxAbsChange": float((y - o).abs().max()), "Correlation": float(y.corr(o)), "SDTarget": float(y.std(ddof=0))} for n, y, o in diffs]))
    return types.SimpleNamespace(model=model, full=full, T=T, m=m, fold=fold, refs=refs, y=clean_y, old=old, complete=keep, candidates=cand, seasons=seasons)


# ---------------------------------------------------------------- refits (original algorithms and settings)
def configurations(ns, shape):
    c, z, l = ns["CONTEXT_CATEGORICAL"], ns["ZONE_NUMERIC"], ns["LOCATION_NUMERIC"]
    out = [("Grouped training-mean baseline", None, None), ("Context only", c, lambda: ns["make_xgb_pipeline"]([], c)), ("Simple zone/polynomial baseline", c + z, lambda: ns["make_ridge_pipeline"](z, c)),
           ("Location XGBoost", c + l, lambda: ns["make_xgb_pipeline"](l, c))]
    return out + ([("Location + shape (comparison only)", c + l + shape, lambda: ns["make_xgb_pipeline"](l + shape, c))] if shape else [])


def fit_predict(ns, shape, train, y, test):
    out = {}
    for name, features, factory in configurations(ns, shape):
        out[name] = np.full(len(test), y.mean()) if factory is None else factory().fit(train[features], y).predict(test[features])
    return pd.DataFrame(out, index=test.index)


def cross_validate(ns, a, shape, spec=None, rows=None):
    """spec None: original target. Otherwise both sides of each fold use references from that fold's training games."""
    rows = pd.Series(True, index=a.model.index) if rows is None else rows
    parts = []
    for n in sorted(a.fold.unique()):
        tr, te = rows & a.fold.ne(n), rows & a.fold.eq(n)
        y = a.old[tr] if spec is None else a.T.transform(a.m[tr], a.refs[spec, n], spec)
        parts.append(fit_predict(ns, shape, a.model[tr], y, a.model[te]))
        print(f"    fold {n} done", flush=True)
    return pd.concat(parts).reindex(a.model.index[rows])


def score(ns, step, actual, pred):
    t = pd.DataFrame([ns["regression_metrics"](n, actual.to_numpy(), pred[n].to_numpy()) for n in pred.columns])
    t.insert(0, "Step", step)
    return t.assign(RMSEvsMean=t["RMSE"] - t["RMSE"].iloc[0])


def compare_saved(perf):
    rows = []
    for name, saved in SAVED.items():
        x = perf.loc[perf["Model"].eq(name)]
        for metric, v in zip(("MAE", "RMSE", "R2"), saved):
            now = float(x[metric].iloc[0]) if len(x) else np.nan
            rows.append({"Model": name, "Metric": metric, "Saved": v, "ThisRun": now, "Difference": now - v, "Match": bool(abs(now - v) <= 5.1e-6)})
    return pd.DataFrame(rows)


def baseline(ns, a, r, priv):
    r.section("Original models refit, unchanged")
    scored, perf, shape = ns["fit_oof_models"](a.model.copy())
    fwd = ns["fit_forward_season_validation"](scored, shape)
    t = compare_saved(perf)
    r.table("Against saved notebook metrics", t)
    r.gate("All 15 saved metrics reproduced to 5 decimals", t["Match"].all(), f"{int(t['Match'].sum())} of {len(t)} match", hard=False)
    r.table("Forward test, original definition", fwd)
    r.facts({"Shape columns used": ", ".join(shape)})
    scored[[c for c in scored.columns if c.startswith("OOF_") or c in ("PitchUID", "TargetRV", "Season", "_Group")]].to_csv(priv / "legacy_oof_predictions.csv", index=False)
    return scored, shape


def refits(ns, a, scored, shape, r, priv):
    r.section("Diagnostic refits, algorithms and settings unchanged")
    names = [c[0] for c in configurations(ns, shape)]
    orig = scored[[c for c in ["OOF_ContextRV", "OOF_ZoneBaselineRV", "OOF_LocationRV", "OOF_FullRV"]][: len(names) - 1]].copy()
    orig.insert(0, "mean", 0.0)
    for n in a.fold.unique():
        orig.loc[a.fold.eq(n), "mean"] = a.old[a.fold.ne(n)].mean()
    orig.columns = names
    print("  leak-free references, original mappings and sample")
    leak = cross_validate(ns, a, shape, "season")
    steps = [score(ns, "A original predictions, original target", a.old, orig), score(ns, "B original predictions, leak-free target", a.y["season"], orig), score(ns, "C LEAK-FREE REFIT, leak-free target", a.y["season"], leak), score(ns, "C2 leak-free refit, original target", a.old, leak)]
    t = pd.concat(steps, ignore_index=True)
    r.table("Isolating reference leakage (mappings and sample unchanged)", t)
    pick = lambda q: t[t["Step"].str.startswith(q)].set_index("Model")
    r.table("Leakage effect", pd.DataFrame([{"Model": n, **{f"{k} target (B-A)": pick("B ").loc[n, k] - pick("A ").loc[n, k] for k in ("RMSE", "R2")}, **{f"{k} predictions (C-B)": pick("C ").loc[n, k] - pick("B ").loc[n, k] for k in ("RMSE", "R2")},
            "MeanAbsPredictionChange": float((leak[n] - orig[n]).abs().mean())} for n in names]))
    print("  common frozen 2025 weights")
    common = cross_validate(ns, a, shape, "common")
    r.table("R6 common frozen 2025 weights, leak-free references", score(ns, "Refit, common-weight target", a.y["common"], common))
    c = a.complete
    if (~c).any():
        print("  excluding incomplete plate appearances")
        only = cross_validate(ns, a, shape, "season", c)
        y = a.y["season"]
        r.table("E10 sensitivity to incomplete plate appearances", pd.concat([score(ns, "Trained and scored on all pitches", y, leak), score(ns, "Trained on all, scored on complete PAs", y[c], leak[c]), score(ns, "Trained and scored on complete PAs", y[c], only)], ignore_index=True))
    if len(a.seasons) > 1:
        print("  forward test")
        tr, te = a.m["Season"].eq(a.seasons[0]).astype(bool), a.m["Season"].eq(a.seasons[-1]).astype(bool)
        p0, p1 = (fit_predict(ns, shape, a.model[tr], y[tr], a.model[te]) for y in (a.old, a.y["frozen"]))
        r.table("Forward test: original against frozen 2025 definition", pd.concat([score(ns, "Original training target, original 2026 target", a.old[te], p0), score(ns, "Original training target, frozen 2026 target", a.y["frozen"][te], p0), score(ns, "Frozen training target, frozen 2026 target", a.y["frozen"][te], p1)], ignore_index=True))
    leak.to_csv(priv / "leak_free_oof_predictions.csv")
    r.gate("All refit predictions are finite", np.isfinite(leak.to_numpy()).all() and np.isfinite(common.to_numpy()).all())


def saved_workbook(path, model, r, scored=None):
    r.section("Saved LocationPlus_v2 workbook")
    book = pd.ExcelFile(path)
    for sheet in ["OOF Performance", "2025 to 2026 Validation", "Count Run Values"]:
        if sheet in book.sheet_names:
            r.table(sheet, book.parse(sheet))
    if "Pitch Level OOF" in book.sheet_names and "PitchUID" in model:
        old = book.parse("Pitch Level OOF").dropna(subset=["PitchUID"]).set_index("PitchUID")
        new = (model if scored is None else scored).dropna(subset=["PitchUID"]).set_index("PitchUID")
        both = old.index.intersection(new.index)
        rows = [{"Column": c, "MaxAbsDiff": float((old.loc[both, c] - new.loc[both, c]).abs().max())} for c in ["TargetRV", "OOF_ContextRV", "OOF_ZoneBaselineRV", "OOF_LocationRV", "OOF_FullRV"] if c in old and c in new]
        r.facts({"Saved pitches": len(old), "Matched to this run": len(both)})
        r.table("Largest difference from this run", pd.DataFrame(rows))


# ---------------------------------------------------------------- privacy
SENSITIVE = re.compile(r"^(pitcher|batter|catcher|umpire.*|.*uid|.*id|.*name)$", re.I)
GENERIC = {"unknown", "undefined", "other", "false", "true"}
NUMBER = re.compile(r"-?\d+(\.\d+)?(e[-+]?\d+)?")
SPLIT = r"[^\s|\",:()\[\]]+"
# Shapes that are treated as identifiers even when the value is missing from every sensitive column.
SHAPES = re.compile(r"\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b|\b20\d{6}-\w+-\d+\b", re.I)
PERSON = re.compile(r"[^\W\d_][^\W\d_'. -]*(?:[ '.-][^\W\d_]+)*\.?, ?[^\W\d_][^\W\d_'. -]*(?:[ '.-][^\W\d_]+)*\.?")
# Published TrackMan categories, written out here on purpose: nothing is learned from the workbook.
VOCABULARY = set(RESULTS) | WALK | STRIKEOUT | set("""
ballcalled ballindirt ballintentional pitchout strikecalled strikeswinging strikeswingingblocked foulball foulballfieldable foulballnotfieldable foultip
inplay inplaynoout inplayrun hitbypitch catchersinterference battersinterference stolenbase caughtstealing ball strike foul
groundball linedrive flyball popup bunt left right switch both top bottom
fastball fourseam four-seam fourseamfastball twoseam two-seam twoseamfastball oneseamfastball sinker cutter slider sweeper curveball changeup splitter knuckleball""".split())


def sensitive_column(c):
    return bool(SENSITIVE.match(re.sub(r"\.\d+$", "", str(c))))


class Identifiers:
    """Every testable value in every sensitive column. No column is exempt."""

    def __init__(self, raw):
        self.single, self.phrase, self.rows, self.untested = {}, {}, Counter(), 0
        self.headers = {str(c).lower() for c in raw.columns if re.fullmatch(r"[\w./-]+", str(c))}
        for c in raw.columns:
            if not sensitive_column(c):
                continue
            v = raw[c].dropna().astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True)
            for x, n in v.value_counts().items():
                self.rows[str(c), x] = int(n)
                if x in GENERIC or len(x) < 4 or (x.isdigit() and len(x) < 7):
                    self.untested += x not in GENERIC
                    continue
                if re.search(r"[\s,|:()\[\]]", x):
                    flipped = " ".join(reversed([p.strip() for p in x.split(",")]))
                    # category columns are printed with spaces and underscores removed
                    for f in {x, flipped, clean(x), clean(flipped)}:
                        if len(f) > 4 or f == x:
                            self.phrase.setdefault(f, {}).setdefault(x, set()).add(str(c))
                else:
                    for f in {x.strip(".-_"), clean(x).strip(".-_")} - {""}:
                        self.single.setdefault(f, {}).setdefault(x, set()).add(str(c))


def words(text):
    return {t.strip(".-_") for t in re.findall(SPLIT, text)}


def privacy_violations(texts, raw, headers=(), ids=None):
    """The strict scan: any name or identifier from the workbook anywhere in the text. Returns counts, never values."""
    ids = ids or Identifiers(raw)
    low = "\n".join(texts).lower()
    found = {(c, x) for t in words(low) & ids.single.keys() for x, cs in ids.single[t].items() for c in cs}
    found |= {(c, x) for p, vals in ids.phrase.items() if p in low for x, cs in vals.items() for c in cs}
    out = Counter(c for c, _ in found)
    for title, cols, n in headers:
        if any(SENSITIVE.match(x) for x in cols) or n > 1000:
            out[f"table '{title}'"] += 1
    return dict(out)


class Sanitizer:
    """Judges each match by its value AND where it sits. Anything without positive evidence of coincidence is replaced."""

    def __init__(self, ids):
        self.ids, self.alias, self.matches = ids, {}, []
        source = "\n".join(p.read_text(encoding="utf-8") for p in sorted(Path(__file__).parent.glob("*.py")))
        self.source, self.source_words = source.lower(), words(source.lower().replace("'", " ")) | set(re.findall(r"[a-z]+", source.lower()))

    def find(self, leaf):
        forms = [str(leaf).lower()] if isinstance(leaf, str) else [json.dumps(leaf), show(leaf), str(leaf)]
        hits = {}
        for f in forms:
            for t in words(f) & self.ids.single.keys():
                hits[t] = self.ids.single[t]
            for p in self.live:
                if p in f:
                    hits[p] = self.ids.phrase[p]
        return hits

    def evidence(self, text, leaf, where):
        """Reason this occurrence is coincidental, or None."""
        whole = str(leaf).strip().lower()
        if NUMBER.fullmatch(text) and NUMBER.fullmatch(whole) and where != "label" and ("." in text or len(text.lstrip("-")) < 7):
            return "equals a computed statistic"
        if text in self.ids.headers:
            return "is a workbook column heading"
        if where == "label":
            return "is part of a fixed report label" if text in self.source_words else None
        if clean(text) in VOCABULARY:
            return "is a standard TrackMan category"
        if whole.count(" ") >= 2 and whole in self.source and text in self.source_words:
            return "is part of a fixed report label"
        return None

    def leaf(self, v, path, where="value"):
        """Returns (value to share, copy with approved coincidences masked for the strict scan)."""
        if v is None or isinstance(v, bool):
            return v, v
        hits = self.find(v)
        whole, short_id = str(v).strip().lower(), False
        if isinstance(v, str) and where != "label" and re.fullmatch(r"\d{5,6}", whole) and path[-1] != "Value":
            fields = {c for (c, x) in self.ids.rows if x == whole}  # too short for the strict scan, but an ID used as a category
            if fields:
                hits = {whole: {whole: fields}}
                short_id = True
        shaped = set()
        if isinstance(v, str) and where != "label":
            shaped = {m.lower() for m in SHAPES.findall(v)}
            parts = [x.strip() for x in whole.split(",")]
            if not hits and len(whole.split()) <= 5 and PERSON.fullmatch(v.strip()) and whole not in self.source and not set(parts) <= self.ids.headers:
                shaped.add(whole)
            for x in shaped:
                hits.setdefault(x, {x: {"(shape of a name or ID)"}})
        shared = masked = v
        for text in sorted(hits, key=len, reverse=True):
            why = None if short_id or text in shaped else self.evidence(text, v, where)
            for x, cs in hits[text].items():
                for c in cs:
                    self.matches.append({"Field": c, "Value": x, "Section": path[0], "Location": " > ".join(path), "Class": "coincidental" if why else "identifier (replaced)", "Evidence": why or "no evidence of coincidence", "WorkbookRows": self.ids.rows[c, x]})
            pattern = re.compile((r"(?<![a-z0-9])%s(?![a-z0-9])" if text in self.ids.single else "%s") % re.escape(text), re.I)
            if not why:
                key = next(iter(sorted(hits[text])))
                name = self.alias.setdefault(key, f"[redacted {len(self.alias) + 1}]")
                shared = pattern.sub(name, str(shared))
                masked = pattern.sub(name, str(masked))
            elif isinstance(v, str):
                masked = pattern.sub("~", str(masked))
            else:
                masked = "~"
        return shared, masked

    def walk(self, v, path):
        if isinstance(v, dict):
            a, b = {}, {}
            for k, x in v.items():
                ka, kb = self.leaf(k, path + (k,), "label")
                xa, xb = self.walk(x, path + (k,))
                while ka in a:
                    ka += " (2)"
                while kb in b:  # masking may make two labels equal
                    kb += "~"
                a[ka], b[kb] = xa, xb
            return a, b
        if isinstance(v, list):
            pairs = [self.walk(x, path) for x in v]
            return [p[0] for p in pairs], [p[1] for p in pairs]
        return self.leaf(v, path)

    def run(self, js):
        low = json.dumps(js, ensure_ascii=False).lower()
        self.live = [p for p in self.ids.phrase if p in low]
        self.matches = []
        return self.walk(js, ())


def numbers(v):
    if isinstance(v, dict):
        return [n for x in v.values() for n in numbers(x)]
    if isinstance(v, list):
        return [n for x in v for n in numbers(x)]
    return [repr(v)] if isinstance(v, (int, float)) and not isinstance(v, bool) else []


def texts_of(js):
    return render_md(js), json.dumps(js, indent=1, default=str, ensure_ascii=False)


def publish(js, raw, out):
    """Sanitize, then require the strict scan to pass. Returns (folder, final status, summary)."""
    js = json.loads(json.dumps(js, default=str))
    label = "Shareable output contains no names or identifiers"
    js["Status"] = [g for g in js["Status"] if g["Check"] not in (label, "Numerical results preserved")]
    js.pop("Privacy review", None)
    ids = Identifiers(raw)
    first = Sanitizer(ids)
    shared, _ = first.run(js)
    detail = pd.DataFrame(first.matches, columns=["Field", "Value", "Section", "Location", "Class", "Evidence", "WorkbookRows"])
    changed = Counter(numbers(js)) - Counter(numbers(shared))
    group = detail.drop_duplicates(["Field", "Value", "Section", "Class", "Evidence"]).groupby(["Field", "Class", "Evidence", "Section"])
    rows = group.agg(DistinctValues=("Value", "size"), WorkbookRows=("WorkbookRows", "sum")).reset_index().rename(columns={"Section": "ReportSection"})
    shared["Privacy review"] = {
        "Distinct values replaced": len(first.alias), "Coincidental matches kept (field and value pairs)": int(detail[detail["Class"].eq("coincidental")][["Field", "Value"]].drop_duplicates().shape[0]),
        "Field values too short to test (under 4 characters or under 7 digits)": ids.untested,
        "Matches by field and reason": json.loads(rows.to_json(orient="records"))}
    n = len(first.alias)
    shared["Status"].append({"Check": "Numerical results preserved", "Result": "DIFFERS" if changed else "PASS", "Detail": f"{sum(changed.values())} of {len(numbers(js))} numbers replaced"})
    shared["Status"].append({"Check": label, "Result": "PASS", "Detail": f"{n} values replaced; strict scan clean after masking approved coincidences"})
    second = Sanitizer(ids)
    _, masked = second.run(shared)
    left = [m for m in second.matches if m["Class"] != "coincidental"]
    heads = [(t, list(v[0]), len(v)) for sec, body in shared.items() if isinstance(body, dict) for t, v in body.items() if isinstance(v, list) and v]
    found = privacy_violations(texts_of(masked), raw, heads, ids)
    for m in left:
        found[m["Field"]] = found.get(m["Field"], 0) + 1
    priv = out / "private"
    base = "privacy_matches"
    k = 1
    while (priv / f"{base}{'' if k == 1 else f'_{k}'}.csv").exists():
        k += 1
    tag = "" if k == 1 else f"_{k}"
    detail.assign(ReplacedBy=detail["Value"].map(first.alias).fillna("")).drop_duplicates().to_csv(priv / f"{base}{tag}.csv", index=False, encoding="utf-8-sig")
    if found:
        shared["Status"][-1].update(Result="FAIL", Detail="blocked; see private/privacy_findings.json")
        (priv / f"privacy_findings{tag}.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
        root, stem = priv, "blocked_share"
    else:
        root, stem = out, "share"
    dest, k = root / stem, 1
    while dest.exists():
        k += 1
        dest = root / f"{stem}_{k}"
    dest.mkdir(parents=True)
    for name, t in zip(("audit_summary.md", "audit_summary.json"), texts_of(shared)):
        (dest / name).write_text(t, encoding="utf-8")
    return dest, shared["Status"], rows


def finish(r, raw, out, caught):
    r.section("Warnings")
    w = Counter((x.category.__name__, re.sub(r"\s+", " ", str(x.message))[:200]) for x in caught)
    r.table("Warnings raised", pd.DataFrame([{"Type": k[0], "Message": k[1], "Times": n} for k, n in w.most_common()], columns=["Type", "Message", "Times"]))
    dest, r.gates, rows = publish({"Status": r.gates, **r.js}, raw, out)
    return dest, rows


def report_end(gates, rows, dest, priv):
    print("\n" + "\n".join(f"{g['Result']:8} {g['Check']}  {g['Detail']}" for g in gates))
    if len(rows):
        print("\nPrivacy matches (values are only in the private folder):\n" + rows.to_string(index=False))
    print(f"\nReport: {dest}\nKeep private: {priv}")
    return 2 if any(g["Result"] == "FAIL" for g in gates) else 0


def sanitize_run(run, data):
    """Sanitize a finished run. Reads the saved report and the workbook; fits nothing and changes neither."""
    run = Path(run)
    source = next((p for p in (run / "private" / "blocked_share" / "audit_summary.json", run / "share" / "audit_summary.json") if p.is_file()), None)
    if source is None:
        raise SystemExit(f"No audit_summary.json found in {run}")
    js = json.loads(source.read_text(encoding="utf-8"))
    blob = Path(data).read_bytes()
    if hashlib.sha256(blob).hexdigest() != js["Fingerprints"]["Workbook SHA-256"]:
        raise SystemExit("This is not the workbook that produced the run, so its names cannot be checked. Nothing was written.")
    print("Reading workbook to rebuild the list of names and identifiers (no models are run)...", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = pd.read_excel(io.BytesIO(blob))
    js["Fingerprints"]["Sanitized by script SHA-256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dest, gates, rows = publish(js, raw, run)
    return report_end(gates, rows, dest, run / "private")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True), p.add_argument("--notebook"), p.add_argument("--out"), p.add_argument("--saved-workbook"), p.add_argument("--sanitize", metavar="RUN_FOLDER")
    p.add_argument("--baseline", action="store_true"), p.add_argument("--refits", action="store_true"), p.add_argument("--allow-notebook-change", action="store_true")
    o = p.parse_args(argv)
    if not Path(o.data).is_file():
        raise SystemExit(f"File not found: {o.data}")
    if o.sanitize:
        return sanitize_run(o.sanitize, o.data)
    if not (o.notebook and o.out):
        p.error("--notebook and --out are required unless --sanitize is used")
    out = Path(o.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new folder.")
    for f in filter(None, (o.data, o.notebook, o.saved_workbook)):
        if not Path(f).is_file():
            raise SystemExit(f"File not found: {f}")
    ns, source, stub = load_notebook(o.notebook, o.allow_notebook_change)
    if (o.baseline or o.refits) and stub:
        raise SystemExit("--baseline and --refits need xgboost installed.")
    priv = out / "private"
    priv.mkdir(parents=True)
    r = Report()
    r.gate("Notebook code is the audited version", source == EXPECTED_SOURCE, "" if source == EXPECTED_SOURCE else "changed; override used", hard=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        print("Reading workbook (this can take several minutes)...", flush=True)
        data = Path(o.data).read_bytes()
        before = hashlib.sha256(data).hexdigest()
        raw = pd.read_excel(io.BytesIO(data))
        del data
        r.section("Fingerprints")
        versions = {}
        for k in ["numpy", "pandas", "scikit-learn", "scipy", "xgboost", "openpyxl"]:
            try:
                versions[k] = md.version(k)
            except md.PackageNotFoundError:
                versions[k] = "not installed"
        r.facts({"Audit script SHA-256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "Workbook SHA-256": before, "Notebook code digest": source, "Python": platform.python_version(), "Platform": platform.platform(), **versions,
                 "Rows": len(raw), "Columns": len(raw.columns), "Column names": ", ".join(map(str, raw.columns))})
        print("Auditing...", flush=True)
        a = audit(ns, raw, r, priv)
        scored = None
        if o.baseline or o.refits:
            if r.failed():
                print("A required check failed, so the models were not refitted.")
            else:
                print("Refitting the original models...", flush=True)
                scored, shape = baseline(ns, a, r, priv)
                if o.refits:
                    print("Diagnostic refits...", flush=True)
                    refits(ns, a, scored, shape, r, priv)
        if o.saved_workbook:
            print("Comparing with the saved workbook...", flush=True)
            saved_workbook(o.saved_workbook, a.model, r, scored)
        r.gate("Workbook unchanged by this run", hashlib.sha256(Path(o.data).read_bytes()).hexdigest() == before)
    dest, rows = finish(r, raw, out, caught)
    print(f"\nWarnings captured: {len(caught)} (listed in the report)")
    return report_end(r.gates, rows, dest, priv)


if __name__ == "__main__":
    sys.exit(main())
