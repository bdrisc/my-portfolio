"""One local run: reproduce the baseline, reconcile the data, refit under controlled changes, publish aggregates."""
import hashlib
import json
import platform
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import audit as A
from .evaluate import bootstrap, metrics, score, transition
from .models import CTX, FULL, LOC, MEAN, NAMES, RIDGE, add_location_features, fit_predict
from .plate_appearances import PA_REASONS, build, classify, excluded_events
from .reconcile import USABLE_TYPES, reconcile
from .references import targets

SAVED_NAMES = dict(zip(A.SAVED, NAMES))
SAVED_COLUMNS = {CTX: "OOF_ContextRV", RIDGE: "OOF_ZoneBaselineRV", LOC: "OOF_LocationRV", FULL: "OOF_FullRV"}


# ------------------------------------------------------------------ data
def read_workbook(path, private):
    blob = Path(path).read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    cache = private / f"workbook_{sha[:16]}.pkl"
    if cache.exists():
        return pd.read_pickle(cache), sha
    print("Reading workbook (several minutes the first time; cached privately afterwards)...", flush=True)
    raw = pd.read_excel(A.io.BytesIO(blob))
    raw.to_pickle(cache)
    return raw, sha


def legacy_frame(ns, raw):
    """The original notebook's own preparation, before and after its exclusions."""
    seen, original = {}, ns["build_missing_target_audit"]
    ns["build_missing_target_audit"] = lambda x: (seen.__setitem__("full", x.copy()), original(x))[1]
    try:
        model = ns["prepare_data"](raw)[0]
    finally:
        ns["build_missing_target_audit"] = original
    return seen["full"], model


def legacy_with_corrected_events(full):
    """Original rows, counts and PA keys; only the event definitions change."""
    f = full.copy()
    c = classify(f, f["Balls"], f["Strikes"])
    order = A.num(f, "PitchNo")
    end = order.where(c["Event"].notna()).groupby(f["_PAKey"]).transform("max")
    last = c["Event"].notna() & order.eq(end)
    final = order.eq(order.groupby(f["_PAKey"]).transform("max"))
    drop = excluded_events(c, f["_PAKey"], last | (final & c["Intentional"])).notna() | c["Problem"].eq("event_conflict").groupby(f["_PAKey"]).transform("any")
    f["TerminalEvent"] = c["Event"].where(last).where(~drop)
    return f, drop


def corrected_frame(raw, rep):
    df, more, alternatives = reconcile(raw)
    rep.update(more)
    df = add_location_features(build(df, alternatives, rep))
    x, z = df["PlateLocSide"], df["PlateLocHeight"]
    feature = pd.Series(None, index=df.index, dtype="object")
    feature[~df["PitchType"].isin(USABLE_TYPES)] = "pitch_type_unresolved"
    feature[~(x.between(-5, 5) & z.between(-2, 7)) | (x.eq(0) & z.eq(0))] = "location_out_of_range"
    feature[x.isna() | z.isna()] = "location_missing"
    df["FeatureReason"] = feature
    df["Reason"] = df["RowReason"].where(df["RowReason"].notna(), df["PAReason"].where(df["PAReason"].notna(), feature)).astype("object")
    df["Reason"] = df["Reason"].where(df["Reason"].notna(), "eligible")
    return df


# ------------------------------------------------------------------ fitting
class Runner:
    def __init__(self, folds, private, tag):
        self.folds, self.dir, self.tag = folds, private / "steps", tag
        self.dir.mkdir(exist_ok=True)

    def cached(self, name, key, work):
        path = self.dir / f"{name}.pkl"
        if path.exists():
            old = pd.read_pickle(path)
            if old["key"] == key:
                print(f"  {name}: reusing saved result", flush=True)
                return old["result"]
        print(f"  {name}: fitting", flush=True)
        result = work()
        pd.to_pickle({"key": key, "result": result}, path)
        return result

    def digest(self, frame, *more):
        h = hashlib.sha256(self.tag.encode())
        columns = [c for c in frame.columns if c in {"_PAKey", "Season", "Count", "TerminalEvent", "PitchType", "BatterHand", "PitcherHand", "Park", "_Group", "PlateLocSide", "PlateLocHeight", *A.SHAPE_COLUMNS}]
        h.update(pd.util.hash_pandas_object(frame[columns].astype(str), index=True).to_numpy().tobytes())
        for m in more:
            h.update(m.to_numpy().tobytes() if hasattr(m, "to_numpy") else str(m).encode())
        h.update(self.folds.to_csv().encode())
        return h.hexdigest()

    def cross_validate(self, name, T, rows, extra=None, spec="season", leaky=False):
        """rows: pitches trained on and scored. extra: pitches predicted but never used for training."""
        predict = rows if extra is None else rows | extra
        f = T.f
        fold = f["_Group"].map(self.folds)

        def work():
            preds, ys, norms = [], [], []
            for n in sorted(self.folds.unique()):
                refs = T.fit(f if leaky else f[fold.notna() & fold.ne(n)], spec)
                tr, te = f[rows & fold.ne(n)], f[predict & fold.eq(n)]
                p, norm = fit_predict(tr, T.transform(tr, refs, spec).to_numpy(), te)
                preds.append(p), ys.append(T.transform(te, refs, spec))
                norms.append({"Specification": name, "Fold": int(n), **norm, "TestMeanScore": float(p["Location+"].mean()), "TestSDScore": float(p["Location+"].std(ddof=0))})
                print(f"    fold {n}", flush=True)
            return {"pred": pd.concat(preds), "y_all": pd.concat(ys), "norm": norms}

        out = self.cached(name, self.digest(f, rows, predict, spec, leaky), work)
        order = f.index[predict]
        out["pred"], y = out["pred"].reindex(order), out["y_all"].reindex(order)
        out["y"], out["y_all"] = y[rows[rows].index], y
        return out

    def forward(self, name, T, rows, extra=None, frozen=True):
        """Train on the first season. frozen: its weights and references also define the second season's target."""
        f = T.f
        season = f["Season"].astype("Int64")
        predict = rows if extra is None else rows | extra

        def work():
            tr, te = f[rows & season.eq(2025)], f[predict & season.eq(2026)]
            if frozen:
                refs = T.fit(f[season.eq(2025).fillna(False)], "common")
                y, yt = T.transform(tr, refs, "common", 2025), T.transform(te, refs, "common", 2025)
            else:
                refs = T.fit(f)
                y, yt = T.transform(tr, refs), T.transform(te, refs)
            p, norm = fit_predict(tr, y.to_numpy(), te)
            return {"pred": p, "y_all": yt, "norm": [{"Specification": name, "Fold": 0, **norm, "TestMeanScore": float(p["Location+"].mean()), "TestSDScore": float(p["Location+"].std(ddof=0))}]}

        out = self.cached(name, self.digest(f, rows, predict, "forward", frozen), work)
        out["y"] = out["y_all"][rows.reindex(out["y_all"].index)]
        return out


# ------------------------------------------------------------------ reporting helpers
def explain_missing_pitch(saved_path, raw, full, model):
    """Which saved pitches are absent now, and why. Returns aggregates to share and a private detail table."""
    old = pd.read_excel(saved_path, sheet_name="Pitch Level OOF").dropna(subset=["PitchUID"])
    gone = old[~old["PitchUID"].isin(set(model["PitchUID"].dropna()))]
    facts, notes, detail = {"Saved pitches": len(old), "Absent from the current modeled sample": len(gone)}, [], []
    for _, o in gone.head(20).iterrows():
        now = full[full["PitchUID"].eq(o["PitchUID"])]
        if now.empty:
            why, changed = ("row is no longer in the workbook" if not raw["PitchUID"].eq(o["PitchUID"]).any() else "row present but removed before targets were built"), ""
        else:
            x = now.iloc[-1]
            tests = {"no target value": pd.isna(x["TargetRV"]), "location missing or out of range": not (-5 <= x["PlateLocSide"] <= 5 and -2 <= x["PlateLocHeight"] <= 7), "game identifier missing": pd.isna(x["_Group"])}
            why = "; ".join(k for k, v in tests.items() if v) or "eligible now; identifier formatting differs"
            changed = "; ".join(f"{c}: {A.clean(o[c]) or 'blank'} to {A.clean(x[c]) or 'blank'}" for c in ["PitchCall", "PlayResult", "KorBB", "Balls", "Strikes", "PitchType", "TerminalEvent"] if c in o and c in x and A.clean(o[c]) != A.clean(x[c]))
        notes.append({"Season": int(o["Season"]), "Reason": why, "SavedEvent": A.clean(o.get("TerminalEvent")) or "none", "FieldsChangedSinceSavedRun": changed or "none"})
        detail.append({"PitchUID": o["PitchUID"], "Reason": why, "Changed": changed})
    return facts, pd.DataFrame(notes), pd.DataFrame(detail)


def reason_tables(df, removed):
    order = ["duplicate_copy", "game_unidentified", "season_unresolved", "duplicate_conflict", *PA_REASONS, "location_missing", "location_out_of_range", "pitch_type_unresolved", "eligible"]
    season = df["Season"].astype("Int64").astype(str).replace("<NA>", "unresolved")
    t = pd.crosstab(df["Reason"], season).reset_index().rename(columns={"Reason": "PrimaryReason"})
    t["Pitches"] = t.drop(columns="PrimaryReason").sum(axis=1)
    t = pd.concat([t, pd.DataFrame([{"PrimaryReason": "duplicate_copy", "Pitches": removed}])], ignore_index=True)
    t = t.set_index("PrimaryReason").reindex([x for x in order if x in set(t["PrimaryReason"])]).fillna(0).astype(int).reset_index()
    pa = df[df["last_in_pa"]]["PAReason"].fillna("valid").value_counts().rename_axis("PrimaryReason").reset_index(name="PlateAppearances")
    flags = [c for c in ["GameRecovered", "IdentityConflict", "LabelConflict", "count_repaired", "batter_substitution", "batter_side_changes"] if c in df] + [c for c in df if str(c).startswith("t_")]
    pitch_flags = ["hbp_recorded_as_walk_resolved", "hbp_recorded_as_walk_at_3_balls", "two_strike_foul_strikeout", "walk_without_KorBB", "strikeout_without_KorBB", "strikeout_with_baserunning_or_reach",
                   "fielding_result_on_pitch_not_in_play", "sacrifice_without_hit_type", "sacrifice_tagged_groundball"]
    rows = [{"Flag": c.replace("t_", "PA test: ", 1) if c.startswith("t_") else c, "Pitches": int(df[c].astype(bool).sum()), "PlateAppearances": int(df.loc[df[c].astype(bool), "_PAKey"].nunique()), "InPrimarySample": int((df[c].astype(bool) & df["Reason"].eq("eligible")).sum())} for c in flags + pitch_flags]
    return t, pa, pd.DataFrame(rows)


def environment():
    v = {"Python": platform.python_version(), "Platform": platform.platform()}
    for k in ["numpy", "pandas", "scikit-learn", "scipy", "xgboost", "openpyxl"]:
        try:
            v[k] = A.md.version(k)
        except A.md.PackageNotFoundError:
            v[k] = "not installed"
    return v


# ------------------------------------------------------------------ the run
def run(data, notebook, out, saved=None, draws=2000):
    out = Path(out)
    private = out / "private"
    private.mkdir(parents=True, exist_ok=True)
    r = A.Report()
    ns, digest, _ = A.load_notebook(notebook)
    r.gate("Notebook code is the audited version", True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw, sha = read_workbook(data, private)
        env = environment()
        code = hashlib.sha256(b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()
        full, model = legacy_frame(ns, raw)
        r.gate("Original preparation yields 111,431 pitches in 400 games (audited workbook)", (len(model), model["_Group"].nunique()) == (111431, 400), f"{len(model)} pitches, {model['_Group'].nunique()} games", hard=False)

        # folds are created once and then always read back
        fold_file = private / f"frozen_folds_{sha[:16]}.csv"
        if not fold_file.exists():
            folds = pd.Series(0, index=model["_Group"].astype(str).unique())
            groups = model["_Group"].astype(str)
            for n, (_, te) in enumerate(ns["GroupKFold"](n_splits=5).split(model, groups=model["_Group"]), 1):
                folds[groups.iloc[te].unique()] = n
            folds.rename_axis("GameUID").rename("Fold").to_csv(fold_file)
        folds = pd.read_csv(fold_file, dtype={"GameUID": str}).set_index("GameUID")["Fold"]
        fold_digest = hashlib.sha256(model["_Group"].map(folds).groupby(model["_Group"]).first().rename("Fold").rename_axis("g").to_csv(lineterminator="\n").encode()).hexdigest()[:16]

        r.gate("Fold assignments match the reviewed audit", fold_digest == "3fff677ee5ce9e9a", fold_digest, hard=False)

        r.section("Fingerprints")
        frozen = {"Workbook SHA-256": sha, "Notebook code digest": digest, "Package code SHA-256": code, "Fold map digest": fold_digest, "Baseline row-order digest": hashlib.sha256(model.index.to_numpy().astype("int64").tobytes()).hexdigest()[:16], **env}
        r.facts(frozen)
        (private / "frozen_environment.txt").write_text(json.dumps(frozen, indent=1) + "\n\n" + subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout, encoding="utf-8")

        print("Reconciling data...", flush=True)
        rep = {"facts": {}}
        facts = rep["facts"]
        inner = {}
        df = corrected_frame(raw, inner)
        facts.update(inner.pop("facts"))
        # games missing from the frozen map (possible only after a recovery) join the smallest fold, in name order
        new = sorted(set(df.loc[df["Reason"].eq("eligible"), "_Group"].astype(str)) - set(folds.index))
        for g in new:
            folds[g] = folds.value_counts().idxmin()
        facts["Eligible games not in the frozen fold map"] = len(new)
        eligible, incomplete = df["Reason"].eq("eligible"), df["PAReason"].eq("incomplete") & df["RowReason"].isna() & df["FeatureReason"].isna()

        r.section("Data reconciliation")
        r.facts(facts)
        for title, t in inner.items():
            r.table(title, t)
        reasons, pas, flags = reason_tables(df, facts["Duplicate rows collapsed"])
        r.table("Every workbook row, one primary reason", reasons)
        r.table("Plate appearances, one primary reason", pas)
        r.table("Overlapping flags (not additive)", flags)
        r.table("Pitch label source, eligible pitches", df[eligible].groupby(["Season", "LabelSource"]).size().reset_index(name="Pitches"))
        r.gate("Every workbook row has exactly one primary reason", int(reasons["Pitches"].sum()) == len(raw), f"{int(reasons['Pitches'].sum())} of {len(raw)}")
        kept = float(eligible.sum() / len(model))
        r.gate("Corrected sample keeps at least 90% of the original", kept >= .9, f"{100 * kept:.1f}%", hard=False)
        if kept < .5:
            r.gate("Reconciliation is plausible", False, "more than half the sample was rejected; models were not fitted")
            return close(r, raw, out, caught)

        # target frames
        T0 = targets(full)
        F3, dropped = legacy_with_corrected_events(full)
        T3 = targets(F3)
        T4 = targets(df[(df["PAReason"].isna() | df["PAReason"].eq("incomplete")) & df["RowReason"].isna()])
        L = pd.Series(full.index.isin(model.index), index=full.index)
        gap = float((T0.transform(T0.f, T0.fit(T0.f)) - full["TargetRV"].astype(float)).abs().max())
        r.gate("Original target rebuilt within 1e-9", gap <= A.TOL, f"largest gap {gap:.3g}")
        rows3 = L & ~dropped & np.isfinite(T3.transform(T3.f, T3.fit(T3.f, "common"), "common"))
        E, I = eligible.reindex(T4.f.index), incomplete.reindex(T4.f.index)
        refs = T4.fit(T4.f, "common")
        y = T4.transform(T4.f, refs, "common")
        valid = T4.f["PAReason"].isna()
        start = refs.reindex(pd.MultiIndex.from_arrays([T4.f["Season"], pd.Series("0-0", index=T4.f.index)])).to_numpy(dtype=float)
        resid = y[valid].groupby(T4.f.loc[valid, "_PAKey"]).sum() - (T4.f["_v_common"] - start)[valid].groupby(T4.f.loc[valid, "_PAKey"]).first()
        r.gate("Every valid plate appearance reconciles", float(resid.abs().max()) <= 1e-9, f"largest residual {float(resid.abs().max()):.3g} across {len(resid)} plate appearances")
        r.gate("Every eligible pitch has a finite target", bool(np.isfinite(y[E]).all()), f"{int((~np.isfinite(y[E])).sum())} non-finite of {int(E.sum())}")
        r.table("Count references, all eligible plate appearances, common 2025 weights (descriptive only)", refs.rename("RunValue").reset_index())
        if r.failed():
            return close(r, raw, out, caught)

        # models
        print("Fitting models...", flush=True)
        R = Runner(folds, private, json.dumps([env, digest, code]))
        s0 = R.cross_validate("S0 original", T0, L, leaky=True)
        s1 = R.cross_validate("S1 leak-free references", T0, L)
        s2 = R.cross_validate("S2 common 2025 weights", T0, L, spec="common")
        s3 = R.cross_validate("S3 corrected events", T3, rows3, spec="common")
        s4 = R.cross_validate("S4 reconciled data (primary)", T4, E, I, spec="common")
        s5 = R.cross_validate("S5 primary with season weights", T4, E, I, spec="season")
        f0 = R.forward("F0 original forward", T0, L, frozen=False)
        f4 = R.forward("F4 corrected forward (primary)", T4, E, I)
        games = pd.concat([T4.f["_Group"], full.loc[~full.index.isin(T4.f.index), "_Group"]]).astype(str)
        g = lambda s: games.reindex(s["y"].index)
        g0 = lambda s: full["_Group"].astype(str).reindex(s["y"].index)

        r.section("Baseline reproduction")
        base = score("Original, grouped CV", s0["y"], s0["pred"], g0(s0))
        saved_cv = pd.DataFrame([{"Model": SAVED_NAMES[k], "Saved MAE": v[0], "Saved RMSE": v[1], "Saved R2": v[2]} for k, v in A.SAVED.items()])
        cv = base.merge(saved_cv, on="Model")
        for k in ("MAE", "RMSE", "R2"):
            cv[f"{k} difference"] = cv[k] - cv[f"Saved {k}"]
        r.table("Grouped CV against the saved notebook", cv)
        worst = float(cv[["MAE difference", "RMSE difference", "R2 difference"]].abs().max().max())
        r.gate("Baseline CV matches saved metrics to 0.0005", worst <= 5e-4, f"largest difference {worst:.6f}", hard=False)
        fwd = score("Original, 2025 to 2026", f0["y"], f0["pred"], g0(f0))
        if saved:
            old = pd.read_excel(saved, sheet_name="2025 to 2026 Validation")
            old["Model"] = old["Model"].replace({"Training-mean baseline": MEAN, **{k: v for k, v in SAVED_NAMES.items()}})
            fwd = fwd.merge(old[["Model", "MAE", "RMSE", "R2"]].rename(columns={k: f"Saved {k}" for k in ("MAE", "RMSE", "R2")}), on="Model", how="left")
            worst = float(max((fwd[k] - fwd[f"Saved {k}"]).abs().max() for k in ("MAE", "RMSE", "R2")))
            r.gate("Baseline forward test matches saved metrics to 0.0005", worst <= 5e-4, f"largest difference {worst:.6f}", hard=False)
            f_, notes, detail = explain_missing_pitch(saved, raw, full, model)
            r.facts(f_)
            r.table("Pitches in the saved run but not in this one", notes)
            detail.to_csv(private / "missing_pitches.csv", index=False)
        r.table("Forward test against the saved notebook", fwd)

        r.section("Corrected model")
        r.table("Specifications", pd.DataFrame([
            {"Specification": a, "References": b, "Weights": c, "Events": d, "Sample": e} for a, b, c, d, e in [
                ("S0", "all games (leaky)", "season-specific", "original", "original"), ("S1", "training games", "season-specific", "original", "original"), ("S2", "training games", "2025 for both", "original", "original"),
                ("S3", "training games", "2025 for both", "corrected", "original less excluded events"), ("S4 primary", "training games", "2025 for both", "corrected", "reconciled"), ("S5", "training games", "season-specific", "corrected", "reconciled"),
                ("F0", "all games (leaky)", "season-specific", "original", "original"), ("F4 primary", "2025 only", "2025 for both", "corrected", "reconciled")]]))
        r.table("Information available", pd.DataFrame([
            {"Input": "Season-specific weights", "Status": "External and retrospective; each season's constants include its held-out games"},
            {"Input": "Common 2025 weights, cross-validation", "Status": "Retrospective for 2025 games; available in advance for 2026 if the 2025 constants were final by then"},
            {"Input": "Count references, preprocessing and Location+ scaling", "Status": "Learned from training games only"},
            {"Input": "2026 season", "Status": "Already examined in earlier work; a forward check, not an untouched holdout"}]))
        r.table("Grouped CV, each specification on its own target and sample (not comparable across rows with different targets)",
                pd.concat([score(n, s["y"], s["pred"], (g0 if n < "S4" else g)(s)) for n, s in [("S1", s1), ("S2", s2), ("S3", s3), ("S4 primary", s4), ("S5", s5)]], ignore_index=True))
        r.table("Forward test, corrected (trained on 2025 only)", score("F4 primary", f4["y"], f4["pred"], g(f4)))

        r.section("What each correction changed")
        steps = [("1 reference leakage (S0 to S1)", s0, s1), ("2 common 2025 weights (S1 to S2)", s1, s2), ("3 event mapping (S2 to S3)", s2, s3), ("4 reconciliation and eligibility (S3 to S4)", s3, s4), ("Forward, all corrections (F0 to F4)", f0, f4)]
        tables, moved = zip(*(transition(n, a, b, games) for n, a, b in steps))
        r.facts({"How to read this": "Target effect: same predictions, new target. Prediction effect: refitted models, same target and pitches. Sample effect: pitches gained or lost. Only the prediction effect says anything about accuracy."})
        r.table("Change in the target itself", pd.DataFrame(moved))
        r.table("Decomposition by model", pd.concat(tables, ignore_index=True))

        r.section("Uncertainty")
        r.facts({"Method": f"{draws} paired resamples of whole games; intervals hold the fitted models fixed and do not include refitting variability", "Sign": "Negative RMSE and MAE, and positive R2, favor the first model"})
        r.table("Principal comparisons", pd.concat([bootstrap(n, s["y"], s["pred"], g(s), draws) for n, s in [("S4 primary, grouped CV", s4), ("F4 primary, forward", f4)]], ignore_index=True))

        r.section("Sensitivity")
        rows = []
        manual = T4.f["LabelSource"].eq("MyPitchType")
        for n, s in [("S4 grouped CV", s4), ("F4 forward", f4)]:
            ix, all_ix = s["y"].index, s["y_all"].index
            rows += [score(f"{n}: primary", s["y"], s["pred"].loc[ix], games.reindex(ix)), score(f"{n}: manual labels only", s["y"][manual.reindex(ix)], s["pred"].loc[ix][manual.reindex(ix)], games.reindex(ix)[manual.reindex(ix)]),
                     score(f"{n}: plus incomplete plate appearances", s["y_all"], s["pred"], games.reindex(all_ix))]
        r.facts({"Note": "Same fitted models, scored on different pitches. Incomplete plate appearances were never used for training or references."})
        r.table("Alternative scoring samples", pd.concat(rows, ignore_index=True))

        r.section("Location+ scaling")
        r.facts({"Definition": "100 + 15 x (V - mean of V) / SD of V, where V = context-only expected run value minus expected run value with location",
                 "Meaning of 100": "a pitch whose location helped the pitcher as much as the average training pitch, given type, count, hands, season and park", "Direction": "higher is better for the pitcher; 115 is one training SD above average",
                 "Learned from": "in-sample values of the training pitches only, separately in each fold and in the forward fit"})
        r.table("Scaling by fold (fold 0 = forward)", pd.DataFrame(s4["norm"] + f4["norm"]))

        keep = df.reindex(s4["pred"].index)[["PitchUID", "_Group", "Season", "Reason"]]
        keep.join(s4["pred"]).assign(TargetRV=s4["y_all"]).to_csv(private / "primary_cv_predictions.csv", index=False)
        df.loc[f4["pred"].index, ["PitchUID", "_Group", "Season", "Reason"]].join(f4["pred"]).assign(TargetRV=f4["y_all"]).to_csv(private / "primary_forward_predictions.csv", index=False)
        df.loc[~eligible, ["PitchUID", "_Group", "Reason"]].to_csv(private / "excluded_pitches.csv", index=False)
        r.gate("Workbook unchanged by this run", hashlib.sha256(Path(data).read_bytes()).hexdigest() == sha)
        r.gate("All predictions are finite", all(np.isfinite(s["pred"].to_numpy()).all() for s in (s0, s1, s2, s3, s4, s5, f0, f4)))
    return close(r, raw, out, caught)


def close(r, raw, out, caught):
    dest, rows = A.finish(r, raw, Path(out), caught)
    return A.report_end(r.gates, rows, dest, Path(out) / "private")
