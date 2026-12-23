"""python -m ccbl_location_plus.validation --data "<workbook.xlsx>" --phase1 "<Phase 1 output folder>" --out "<new folder outside the repo>" """
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .. import audit as A
from ..models import CTX, LOC
from ..pipeline import environment, read_workbook
from . import figures, stats as S
from .data import COMMAND, CV, FORWARD, add_regions, game_order, identify_pitchers, load, own_midpoint

THRESHOLDS = [50, 100, 150, 200, 300]
CURVE = np.arange(10, 401, 5)
MIN_EACH_SIDE = 50  # fixed before any result was seen
PREDICTORS = ["Location+", *COMMAND]
SHARES = ["Zone%", "Heart%", "Edge%", "Chase%"]  # Waste% is what remains


def by_subgroup(d, base, pred, y, label, draws):
    rows, scored = [], d.loc[y.index]
    groups = {"All": pd.Series("All", index=base.index), "Season": base["Season"].astype(str), "Pitch type": base["PitchType"], "Pitcher hand": base["PitcherHand"], "Batter hand": base["BatterHand"], "Count": base["Count"]}
    for kind, g in groups.items():
        for v in sorted(g.dropna().unique()):
            ix = y.index[g.reindex(y.index).eq(v)]
            total = int(g.eq(v).sum())
            pitchers = scored.loc[ix, "Player"].nunique()
            if len(ix) == 0:
                continue
            row = {"Evaluation": label, "Group": kind, "Value": v, "Coverage %": 100 * len(ix) / total}
            if pitchers < S.MIN_PITCHERS:
                rows.append({**row, "Pitches": len(ix), "Sample": "withheld: under 5 pitchers"})
                continue
            m = S.subgroup(y[ix], pred.loc[ix, LOC], pred.loc[ix, CTX], scored.loc[ix, "_Group"], draws)
            enough = m["Pitches"] >= S.MIN_PITCHES and m["Games"] >= S.MIN_GAMES
            rows.append({**row, **m, "Sample": "ok" if enough else "INSUFFICIENT"})
    return rows


def calibration_table(y, p, games, draws=500):
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    rows = []
    for b in sorted(q.unique()):
        m = q.eq(b)
        t = pd.DataFrame({"y": y[m], "g": games[m]}).groupby("g")["y"].agg(["sum", "size"]).to_numpy()
        w = np.random.default_rng(42).multinomial(len(t), np.full(len(t), 1 / len(t)), size=draws)
        r = (w @ t[:, 0]) / (w @ t[:, 1])
        rows.append({"Tenth": int(b) + 1, "Pitches": int(m.sum()), "Predicted": float(p[m].mean()), "Observed": float(y[m].mean()), "Low95": float(np.percentile(r, 2.5)), "High95": float(np.percentile(r, 97.5))})
    return pd.DataFrame(rows)


def means(d, unit="Player"):
    return d.groupby(unit)[["Location+", *COMMAND]].mean().join(d.groupby(unit).size().rename("Pitches"))


def before_after(d, pas, early):
    """Predictors from early games, outcomes from later games of the same pitchers. No pitch or game is on both sides."""
    a, b = d[early], d[~early]
    assert not set(zip(a["Player"], a["_Group"])) & set(zip(b["Player"], b["_Group"]))
    t = means(a).rename(columns={"Pitches": "EarlyPitches"})
    t["Earlier run value"] = 100 * a.groupby("Player")["RV"].mean()
    t["Later run value"], t["LatePitches"] = 100 * b.groupby("Player")["RV"].mean(), b.groupby("Player").size()
    side = pas.set_index(["Player", "_Group"]).index.isin(pd.MultiIndex.from_frame(a[["Player", "_Group"]].drop_duplicates()))
    late = pas.set_index(["Player", "_Group"]).index.isin(pd.MultiIndex.from_frame(b[["Player", "_Group"]].drop_duplicates()))
    for name, m in (("Earlier", side), ("Later", late)):
        g = pas[m].groupby("Player")["BB"]
        t[f"{name} walk rate"], t[f"{name}PA"] = 100 * g.mean(), g.size()
    return t


def needed_text(x):
    return "not reached" if not np.isfinite(x) or x > 5000 else int(np.ceil(x / 5) * 5)


def run(data, phase1, out, draws=1000, splits=200):
    phase1, out = Path(phase1), Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new folder.")
    if not (phase1 / "private" / "steps").is_dir():
        raise SystemExit(f"{phase1} is not a finished Phase 1 output folder.")
    private = out / "private"
    private.mkdir(parents=True)
    r = A.Report()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw, sha = read_workbook(data, phase1 / "private")
        print("Rebuilding the reconciled pitch table (no models are fitted)...", flush=True)
        df, saved, eligible, incomplete, same, gap = load(raw, phase1 / "private")
        r.gate("Saved predictions belong to this workbook and code", same, f"{int(eligible.sum())} eligible pitches")
        r.gate("Saved forward targets are reproduced", gap <= 1e-9, f"largest gap {gap:.3g}")
        r.section("Fingerprints")
        r.facts({"Workbook SHA-256": sha, "Saved results used": f"{CV}; {FORWARD}", "Pitch-level models fitted in this run": 0, **environment()})
        if r.failed():
            return finish(r, raw, out, caught, [])

        lost = phase1 / "private" / "missing_pitches.csv"
        if lost.exists():
            uid = pd.read_csv(lost, dtype=str)["PitchUID"]
            now = df[df["PitchUID"].astype(str).isin(set(uid))]
            r.section("Pitch missing since the original run")
            r.table("As it stands in the current workbook", pd.DataFrame([{"PitchCall": A.clean(x.get("PitchCall")) or "blank", "PlayResult": A.clean(x.get("PlayResult")) or "blank", "KorBB": A.clean(x.get("KorBB")) or "blank",
                    "OutsOnPlay": A.clean(x.get("OutsOnPlay")) or "blank", "Corrected status": x["Reason"]} for _, x in now.iterrows()]))
        key, identity = identify_pitchers(raw, df)
        r.section("Pitcher identity")
        r.facts(identity)
        df = add_regions(df.assign(Player=key))
        df["_Order"] = game_order(df)
        cv, fw = saved[CV], saved[FORWARD]
        for s in (cv, fw):
            s["y"] = s["y_all"][eligible.reindex(s["y_all"].index)]
        # 2026 scores come only from the frozen 2025 model; 2025 scores are held-out-game scores whose models also saw 2026
        scores = pd.concat([cv["pred"].loc[df["Season"].reindex(cv["pred"].index).eq(2025), "Location+"], fw["pred"]["Location+"]])
        df["Location+"] = scores.reindex(df.index)
        df["RV"] = fw["y_all"].reindex(df.index)
        d = df[eligible]
        named = d[d["Player"].notna()]
        d26, d25 = named[named["Season"].eq(2026)], named[named["Season"].eq(2025)]
        r.gate("Identity-disputed pitches are out of every pitcher result", not (set(named.index) & set(df.index[df["Player"].isna()])), f"{len(d) - len(named)} eligible pitches left out")

        print("Subgroups and calibration...", flush=True)
        r.section("Subgroup validation")
        r.facts({"Error reduction %": "reduction in squared error of the location model relative to context only, on the same pitches; positive is better",
                 "Coverage %": "eligible pitches as a share of all de-duplicated pitches carrying that label", "Insufficient": f"under {S.MIN_PITCHES} pitches or {S.MIN_GAMES} games",
                 "Intervals": "whole games resampled; not adjusted for the number of subgroups examined"})
        rows = by_subgroup(d, df, cv["pred"], cv["y"], "Grouped CV", draws) + by_subgroup(d, df[df["Season"].eq(2026)], fw["pred"], fw["y"], "Forward 2026", draws)
        r.table("Location model by subgroup", pd.DataFrame(rows))

        r.section("Calibration")
        cal, slopes = [], []
        for label, s in (("Grouped CV", cv), ("Forward 2026", fw)):
            p, games = s["pred"].loc[s["y"].index, LOC], df["_Group"].reindex(s["y"].index)
            t = calibration_table(s["y"], p, games)
            cal.append((label, t))
            b, a = np.polyfit(p, s["y"], 1)
            slopes.append({"Evaluation": label, "Slope": b, "Intercept": a, "RMSE": float(np.sqrt(((s["y"] - p) ** 2).mean()))})
        fold = df["_Group"].map(pd.read_csv(next((phase1 / "private").glob("frozen_folds_*.csv")), dtype={"GameUID": str}).set_index("GameUID")["Fold"]).reindex(cv["y"].index)
        p, adj = cv["pred"].loc[cv["y"].index, LOC], pd.Series(np.nan, index=cv["y"].index)
        for n in sorted(fold.dropna().unique()):
            b, a = np.polyfit(p[fold.ne(n)], cv["y"][fold.ne(n)], 1)
            adj[fold.eq(n)] = a + b * p[fold.eq(n)]
        r.table("Overall slope (1 is ideal)", pd.DataFrame(slopes))
        r.facts({"Grouped CV RMSE after a linear correction learned on the other folds": float(np.sqrt(((cv["y"] - adj) ** 2).mean())), "Note": "The correction is a check only. It is not applied to any score. No forward correction is attempted, because the saved 2025 predictions come from models that also saw 2026."})
        for label, t in cal:
            r.table(f"Tenths of predicted value, {label}", t)

        print("Reliability...", flush=True)
        r.section("Pitcher reliability")
        r.facts({"Method": f"each pitcher's games are split at random into two halves {splits} times; reliability is stepped up to the full sample. Pitchers need 2+ games and 10+ pitches in each half",
                 "2026 scores": "from the model frozen on 2025, so no 2026 result influenced them", "2025 scores": "from held-out games, but their models also trained on 2026 games; descriptive only, not evidence of prediction over time"})
        fits, obs, need = {}, {}, []
        metric_rel = None
        for season, x in ((2026, d26), (2025, d25)):
            rows = []
            for k in THRESHOLDS:
                u = S.Units(x["Player"], x["_Group"], x[["Location+"]], k)
                if len(u.names) < 10:
                    rows.append({"Season": season, "Minimum pitches": k, "Pitchers": len(u.names), "Sample": "INSUFFICIENT"})
                    continue
                f = S.reliability(u, splits)["Location+"]
                rows.append({"Season": season, "Minimum pitches": k, "Pitchers": f["units"], "Median pitches": float(np.median(u.total)), "Half-to-half r": f["r"], "Reliability": f["sb"], "Low95": f["sb_low"], "High95": f["sb_high"], "Sample": "ok" if f["units"] >= 30 else "INSUFFICIENT"})
                if k == 50:
                    fits[season] = (u, f)
                    obs[f"Pitchers, {season}"] = (float(np.median(u.total)), f["sb"])
            r.table(f"Split-half reliability of mean Location+, {season}", pd.DataFrame(rows))
        # pitcher and pitch type together, centered on the league mean of the type so type differences do not inflate reliability
        type_fits = {}
        for season, x in ((2026, d26), (2025, d25)):
            x = x.assign(**{"Location+": x["Location+"] - x.groupby("PitchType")["Location+"].transform("mean")})
            u = S.Units(x["Player"] + "|" + x["PitchType"], x["_Group"], x[["Location+"]], 25)
            rows = []
            if len(u.names) >= 10:
                f = S.reliability(u, splits)["Location+"]
                type_fits[season] = (u, f)
                obs[f"Pitcher and pitch type, {season}"] = (float(np.median(u.total)), f["sb"])
                rows.append({"Pitch type": "All types (centered by type)", "Units": f["units"], "Median pitches": float(np.median(u.total)), "Reliability": f["sb"], "Low95": f["sb_low"], "High95": f["sb_high"], "Sample": "ok" if f["units"] >= 30 else "INSUFFICIENT"})
            for t, g in x.groupby("PitchType"):
                v = S.Units(g["Player"], g["_Group"], g[["Location+"]], 25)
                if len(v.names) < 20:
                    rows.append({"Pitch type": t, "Units": len(v.names), "Sample": "INSUFFICIENT"})
                    continue
                h = S.reliability(v, splits)["Location+"]
                rows.append({"Pitch type": t, "Units": h["units"], "Median pitches": float(np.median(v.total)), "Reliability": h["sb"], "Low95": h["sb_low"], "High95": h["sb_high"], "Sample": "ok" if h["units"] >= 30 else "INSUFFICIENT"})
            r.table(f"Pitcher and pitch type reliability, 25+ pitches, {season}", pd.DataFrame(rows))
        for label, store in (("Pitcher", fits), ("Pitcher and pitch type", type_fits)):
            for season, (u, f) in store.items():
                for level in (.5, .7):
                    a, lo, hi = S.pitches_needed(f, level)
                    need.append({"Grade": label, "Season": season, "Reliability": f"{level:.2f}", "Pitches needed": str(needed_text(a)), "Low95": str(needed_text(lo)), "High95": str(needed_text(hi)), "Units with that many pitches": int((u.total >= a).sum())})
        r.table("Estimated pitches needed", pd.DataFrame(need))
        table = []
        for season, (_, f) in fits.items():
            mid, lo, hi = S.curve(f, THRESHOLDS)
            table += [{"Season": season, "Pitches": n, "Estimated reliability": a, "Low95": b, "High95": c} for n, a, b, c in zip(THRESHOLDS, mid, lo, hi)]
        r.table("Reliability curve, pitchers", pd.DataFrame(table))

        r.section("Year to year")
        r.facts({"Caution": "2025 scores come from models that also trained on 2026 games. This describes stability; it is not a forecast test."})
        a, b = means(d25), means(d26)
        both = a.join(b, how="inner", lsuffix=" 2025", rsuffix=" 2026")
        rows = []
        for k in (50, 100, 150):
            t = both[(both["Pitches 2025"] >= k) & (both["Pitches 2026"] >= k)]
            for m in (PREDICTORS if len(t) >= 10 else ["Location+"]):
                rows.append({"Minimum pitches each year": k, "Metric": m, "Matched pitchers": len(t), **(S.correlation(t[f"{m} 2025"], t[f"{m} 2026"]) if len(t) >= 10 else {}), "Sample": "ok" if len(t) >= 30 else "INSUFFICIENT"})
        r.table("Same pitchers in both seasons", pd.DataFrame(rows))

        print("Command metrics and later performance...", flush=True)
        r.section("Command metric benchmarks, 2026")
        r.facts({"Zone": "fixed for every batter: 0.83 ft either side of center, 1.5 to 3.5 ft high", "Distance": "largest of the horizontal and vertical distance from the zone center, in half-zone units (1 = border)",
                 "Zone%": "distance up to 1", "Heart%": "up to 0.67", "Edge%": "0.67 to 1.33, straddling the border", "Chase%": "1.33 to 2", "Waste%": "over 2; the last four add to 100%",
                 "What this is not": "All of these describe where pitches went. None knows the intended target, so none measures command in the strict sense."})
        u = S.Units(d26["Player"], d26["_Group"], d26[PREDICTORS], 50)
        f = S.reliability(u, splits)
        metric_rel = pd.DataFrame([{"Metric": m, "Pitchers": f[m]["units"], "Reliability": f[m]["sb"], "Low95": f[m]["sb_low"], "High95": f[m]["sb_high"], "Pitches for 0.50": str(needed_text(S.pitches_needed(f[m], .5)[0])), "Pitches for 0.70": str(needed_text(S.pitches_needed(f[m], .7)[0]))} for m in PREDICTORS])
        r.table("Repeatability, pitchers with 50+ pitches", metric_rel)
        pas = df[df["last_in_pa"].astype(bool) & df["PAReason"].isna() & df["Player"].notna() & df["Season"].eq(2026)][["Player", "_Group", "TerminalEvent"]]
        pas = pas.assign(BB=pas["TerminalEvent"].eq("BB").astype(float))
        t = means(d26).join((100 * pas.groupby("Player")["BB"].mean()).rename("Walk rate")).join(pas.groupby("Player").size().rename("PA"))
        t = t[(t["Pitches"] >= 50) & (t["PA"] >= 15)]
        r.table("Same-sample correlation with Location+ (descriptive)", pd.DataFrame([{"Metric": m, "Pitchers": len(t), **S.correlation(t["Location+"], t[m])} for m in [*COMMAND, "Walk rate"]]))
        region = d26.melt(id_vars=["Location+", "Player"], value_vars=COMMAND[1:], var_name="Region", value_name="in")
        region = region[region["in"].gt(0)].groupby("Region").agg(Pitches=("Player", "size"), MeanLocationPlus=("Location+", "mean"), SD=("Location+", "std")).reindex(COMMAND[1:]).reset_index()
        r.table("Mean Location+ by region", region)

        r.section("Later performance, 2026")
        r.facts({"Design": f"each pitcher's 2026 games are cut in time order at half of his pitches; early games supply predictors, later games supply outcomes. {MIN_EACH_SIDE}+ pitches on each side, fixed in advance",
                 "Scores": "model frozen on 2025", "Main test": "does early Location+ add to Zone%, Heart%, Edge% and Chase% in predicting later run value allowed? All else here is secondary",
                 "Regression": "weighted least squares; predictors in SD units; held-out R2 leaves out one pitcher at a time; intervals resample pitchers", "Direction": "run value is runs per 100 pitches allowed; a useful Location+ has a negative coefficient"})
        shares, plus = SHARES, "Location+"
        ahead = None
        cut = d26.groupby("_Order").size().sort_index().cumsum()
        cutoff = cut.index[(cut >= cut.iloc[-1] / 2).to_numpy()][0] if len(cut) else ""
        splits_ = [("Own midpoint", own_midpoint(d26), MIN_EACH_SIDE), ("Own midpoint, 100+ each side", own_midpoint(d26), 100), ("One calendar date for all", (d26["_Order"].str[:8] <= cutoff[:8]).to_numpy(), MIN_EACH_SIDE)]
        summary, fitted = [], []
        for label, early, k in splits_:
            z = before_after(d26, pas, early)
            z = z[(z["EarlyPitches"] >= k) & (z["LatePitches"] >= k)]
            if len(z) < 30:
                summary.append({"Split": label, "Outcome": "Later run value", "Pitchers": len(z), "Sample": "INSUFFICIENT"})
                continue
            for outcome, prior, weight in (("Later run value", "Earlier run value", "LatePitches"), ("Later walk rate", "Earlier walk rate", "LaterPA")):
                q = z.dropna(subset=[outcome, prior])
                q = q[q[weight] >= (k if weight == "LatePitches" else 10)]
                if len(q) < 30:
                    summary.append({"Split": label, "Outcome": outcome, "Pitchers": len(q), "Sample": "INSUFFICIENT"})
                    continue
                models = {"Intercept only": [], "Zone% only": ["Zone%"], "Location+ only": [plus], "Command shares": shares, "Command shares and Location+": [*shares, plus], "Command shares and earlier result": [*shares, prior], "Command shares, earlier result and Location+": [*shares, prior, plus]}
                m, c = S.nested(q, outcome, weight, models, [("Intercept only", "Location+ only", plus), ("Command shares", "Command shares and Location+", plus), ("Command shares and earlier result", "Command shares, earlier result and Location+", plus)])
                fitted.append(m.assign(Split=label, Outcome=outcome)[["Split", "Outcome", *m.columns]])
                summary += c.assign(Split=label, Outcome=outcome, Sample="ok")[["Split", "Outcome", *c.columns, "Sample"]].to_dict("records")
                if label == "Own midpoint":
                    corr_ = pd.DataFrame([{"Metric": x, "Outcome": outcome, "Pitchers": len(q), **S.correlation(q[x], q[outcome])} for x in [*PREDICTORS, prior]])
                    r.table(f"Each early metric alone against {outcome.lower()}", corr_)
                    ahead = corr_ if outcome == "Later run value" else ahead
        r.table("What Location+ adds", pd.DataFrame(summary))
        if fitted:
            r.table("Held-out fit of each model", pd.concat(fitted, ignore_index=True))
            n = int(fitted[0]["Pitchers"].iloc[0])
            r.facts({"Smallest correlation this design could detect (80% power, two-sided 5%)": float(np.tanh((1.96 + .84) / np.sqrt(max(n - 3, 1))))})

        print("Grade uncertainty...", flush=True)
        r.section("Grade uncertainty")
        r.facts({"Interval": "whole games resampled within pitcher; the standard error is never allowed below the league-wide noise estimate, because few games understate it",
                 "Stabilized grade": "pulled toward the league mean (or the league mean of that pitch type) by estimated reliability", "Where": "player-level files are written only to the private folder"})
        rows = []
        for label, season, (u, f) in [("Pitcher", s, v) for s, v in fits.items()] + [("Pitcher and pitch type", s, v) for s, v in type_fits.items()]:
            x = d26 if season == 2026 else d25
            g = S.grades(u, "Location+", f, float(x["Location+"].mean()) if label == "Pitcher" else 0.0, draws)
            if label != "Pitcher":  # back to the usual scale
                g[["Player", "PitchType"]] = g["Unit"].str.rsplit("|", n=1, expand=True)
                shift = g["PitchType"].map(x.groupby("PitchType")["Location+"].mean())
                for c in ["Mean", "BootLow95", "BootHigh95", "Low95", "High95", "Stabilized", "StabilizedLow95", "StabilizedHigh95"]:
                    g[c] += shift
            names = x.groupby("Player")["Pitcher"].agg(lambda v: v.mode().iloc[0])
            g.insert(0, "Name", g["Unit"].str.split("|").str[0].map(names))
            g.sort_values("Stabilized", ascending=False).to_csv(private / f"{label.lower().replace(' ', '_')}_grades_{season}.csv", index=False, encoding="utf-8-sig")
            g["Band"] = pd.cut(g["Pitches"], [0, 49, 99, 149, 199, 299, 10 ** 6], labels=["25 to 49", "50 to 99", "100 to 149", "150 to 199", "200 to 299", "300 or more"])
            for b_, h in g.groupby("Band", observed=True):
                base = {"Grade": label, "Season": season, "Pitch band": str(b_), "Units": len(h)}
                rows.append(base if len(h) < S.MIN_PITCHERS else {**base, "Median 95% margin": float(1.96 * h["SE"].median()), "Median reliability": float(h["Reliability"].median()), "Share clearly above or below average %": float(100 * ((h["StabilizedLow95"] > 100) | (h["StabilizedHigh95"] < 100)).mean())})
        r.table("Typical uncertainty by sample size", pd.DataFrame(rows))
        rec = []
        for label, store in (("Pitcher", fits), ("Pitcher and pitch type", type_fits)):
            if 2026 not in store:
                continue
            u, f = store[2026]
            show_, solid = (S.pitches_needed(f, x)[0] for x in (.5, .7))
            for use, n in (("Report with its interval", show_), ("Compare or rank", solid)):
                ok = np.isfinite(n) and (u.total >= n).sum() >= 30
                rec.append({"Grade": label, "Use": use, "Target reliability": "0.50" if use.startswith("Report") else "0.70", "Minimum pitches": str(int(np.ceil(n / 25) * 25)) if np.isfinite(n) and n < 5000 else "not reached", "Pitchers or units that qualify": int((u.total >= n).sum()), "Supported by this data": "yes" if ok else "no: too few units reach it"})
        r.table("Recommended minimums, from 2026 reliability", pd.DataFrame(rec))

        r.section("Sensitivity")
        rows = []
        manual = named["LabelSource"].eq("MyPitchType")
        everything = df[(eligible | incomplete) & df["Player"].notna()]
        for season in (2025, 2026):
            base = means(named[named["Season"].eq(season)])
            base = base[base["Pitches"] >= 50]
            for label, alt in (("Manual pitch labels only", named[manual]), ("Incomplete plate appearances added", everything)):
                o = means(alt[alt["Season"].eq(season)]).reindex(base.index)
                e = (o["Location+"] - base["Location+"]).dropna()
                rows.append({"Season": season, "Change": label, "Pitchers": len(e), "Correlation of grades": S.corr(base.loc[e.index, "Location+"], o.loc[e.index, "Location+"]), "Mean absolute change": float(e.abs().mean()), "Largest change": float(e.abs().max())})
            x = named[manual & named["Season"].eq(season)]
            u = S.Units(x["Player"], x["_Group"], x[["Location+"]], 50)
            if len(u.names) >= 10:
                f = S.reliability(u, splits)["Location+"]
                rows.append({"Season": season, "Change": "Reliability with manual labels only", "Pitchers": f["units"], "Reliability": f["sb"], "Low95": f["sb_low"], "High95": f["sb_high"]})
        r.table("Effect on pitcher grades, 50+ pitches", pd.DataFrame(rows))
        r.table("Score spread against the training scale", pd.DataFrame([{"Fit": "Forward" if n["Fold"] == 0 else f"CV fold {n['Fold']}", "Held-out mean": n["TestMeanScore"], "Held-out SD (training is 15)": n["TestSDScore"]} for n in cv["norm"] + fw["norm"]]))

        plots = []
        if fits:
            cs = [(f"Pitchers, {s}", CURVE, *S.curve(f, CURVE)) for s, (_, f) in fits.items() if s == 2026] + [(f"Pitcher and pitch type, {s}", CURVE, *S.curve(f, CURVE)) for s, (_, f) in type_fits.items() if s == 2026]
            plots.append(("reliability_curves.png", lambda p: figures.reliability_curves(cs, obs, p)))
        if ahead is not None:
            plots.append(("command_metric_comparison.png", lambda p: figures.metric_comparison(metric_rel, ahead[ahead["Metric"].isin(PREDICTORS)], p)))
        plots.append(("calibration.png", lambda p: figures.calibration(cal, p)))
        view = d26.assign(Score=d26["Location+"])
        top = view["PitchType"].value_counts().index[:2]
        panels = [(f"{t}, {n}", view["PitchType"].eq(t) & view["PitcherHand"].eq("R") & view["BatterHand"].eq(b)) for t in top for b, n in (("R", "RHP to RHB"), ("L", "RHP to LHB"))]
        panels = [(t, m) for t, m in panels if view.loc[m, "Player"].nunique() >= S.MIN_PITCHERS]
        if panels:
            plots.append(("location_heatmaps.png", lambda p: figures.heatmaps(view, panels, p)))
        r.gate("Workbook unchanged by this run", hashlib.sha256(Path(data).read_bytes()).hexdigest() == sha)
    return finish(r, raw, out, caught, plots)


def finish(r, raw, out, caught, plots):
    dest, rows = A.finish(r, raw, out, caught)
    md = dest / "audit_summary.md"
    md.write_text(md.read_text(encoding="utf-8").replace("# Location+ Phase 1 data audit (aggregates only)", "# Location+ Phase 2 validation (aggregates only)", 1), encoding="utf-8")
    md.replace(dest / "validation_summary.md")
    (dest / "audit_summary.json").replace(dest / "validation_summary.json")
    for name, draw in plots:
        draw(dest / name)
    return A.report_end(r.gates, rows, dest, out / "private")
