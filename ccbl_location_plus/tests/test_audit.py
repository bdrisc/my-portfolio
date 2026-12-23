"""Tests for the original-notebook audit and the privacy safeguard. Synthetic data only."""
import contextlib, io, json, os, sys, tempfile, types, unittest, warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ccbl_location_plus.tests.support import NOTEBOOK
from ccbl_location_plus import audit as A
from ccbl_location_plus.synthetic import U, simulate





def prepare(ns, raw):
    seen, keep = {}, ns["build_missing_target_audit"]
    ns["build_missing_target_audit"] = lambda x: (seen.__setitem__("full", x.copy()), keep(x))[1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ns["prepare_data"](raw)[0]
    finally:
        ns["build_missing_target_audit"] = keep
    return model, A.Targets(ns, seen["full"])


def audit(raw):
    r, tmp = A.Report(), Path(tempfile.mkdtemp())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = A.audit(NS, raw, r, tmp)
    return a, r, tmp


def gate(r, start):
    return next(g["Result"] for g in r.gates if g["Check"].startswith(start))


def fact(r, section, key):
    return r.js[section][key]


NS, DIGEST, _ = A.load_notebook(NOTEBOOK)
RAW = simulate()
FEATURES = NS["CONTEXT_CATEGORICAL"] + NS["LOCATION_NUMERIC"]


class NotebookDigest(unittest.TestCase):
    def test_changed_code_never_runs_without_override(self):
        with tempfile.TemporaryDirectory() as t:
            flag, nb = Path(t) / "ran.txt", json.loads(NOTEBOOK.read_text(encoding="utf-8"))
            nb["cells"][0]["source"] = [f"open({str(flag)!r}, 'w').close()\n"] + list(nb["cells"][0]["source"])[1:]
            p = Path(t) / "changed.ipynb"
            p.write_text(json.dumps(nb), encoding="utf-8")
            with self.assertRaises(SystemExit):
                A.load_notebook(p)
            self.assertFalse(flag.exists())
            A.load_notebook(p, allow_change=True)
            self.assertTrue(flag.exists())


class TargetChecks(unittest.TestCase):
    def test_rebuilds_notebook_target_and_coverage(self):
        raw = RAW.copy()
        raw.loc[[3, 50], "PitchCall"] = [None, "CatchersInterference"]
        raw["Balls"] = raw["Balls"].astype(float)
        raw.loc[80, "Balls"] = np.nan
        _, T = prepare(NS, raw)
        self.assertGreater(T.f["TargetRV"].isna().sum(), 0)
        gap, pattern = T.self_check()
        self.assertLessEqual(gap, A.TOL)
        self.assertEqual(pattern, 0)

    def test_detects_a_wrong_value_and_a_lost_value(self):
        _, T = prepare(NS, RAW)
        T.f.loc[T.f.index[5], "TargetRV"] += 1e-6
        T.f.loc[T.f.index[9], "TargetRV"] = np.nan
        gap, pattern = T.self_check()
        self.assertGreater(gap, A.TOL)
        self.assertEqual(pattern, 1)

    def test_complete_plate_appearances_reconcile(self):
        _, r, _ = audit(RAW)
        states = {x["State"] for x in r.js["Plate appearances"]["Run-value reconciliation: sum of pitch RV = outcome - V(0-0)"]}
        self.assertEqual(states, {"Reconciles"})


class Counts(unittest.TestCase):
    def test_missing_one_or_both_columns(self):
        for drop in (["Balls"], ["Balls", "Strikes"]):
            _, r, _ = audit(RAW.drop(columns=drop))
            self.assertEqual(fact(r, "Recorded counts", "Counts used by the notebook"), "inferred")
            self.assertIn("not available", fact(r, "Recorded counts", "Recorded-count continuity"))
            self.assertFalse(r.failed())

    def test_blank_is_not_reported_as_broken(self):
        raw = RAW.copy()
        raw["Balls"] = raw["Balls"].astype(float)
        i = raw.index[raw["PitchofPA"].eq(2)][0]
        raw.loc[i, "Balls"] = np.nan
        _, r, _ = audit(raw)
        self.assertEqual(fact(r, "Recorded counts", "...next recorded count is not what the call implies"), 0)
        self.assertGreater(fact(r, "Recorded counts", "...not testable because a count is blank"), 0)

    def test_wrong_recorded_count_found_by_both_views(self):
        raw = RAW.copy()
        i = raw.index[raw["PitchofPA"].eq(2) & raw["Balls"].eq(1)][0]
        raw.loc[i, "Balls"] = 2
        _, r, _ = audit(raw)
        self.assertGreater(fact(r, "Recorded counts", "...next recorded count is not what the call implies"), 0)
        self.assertEqual(fact(r, "Inferred counts", "Pitches where they differ"), 1)


class Events(unittest.TestCase):
    def test_aliases_match_notebook(self):
        raw = RAW.copy()
        for old, new, c in (("Walk", "BB", "KorBB"), ("Strikeout", "K", "KorBB"), ("Error", "Fielders Choice_Out", "PlayResult")):
            i = raw.index[raw[c].eq(old)][:5]
            raw.loc[i, c] = new
        _, T = prepare(NS, raw)
        self.assertEqual(A.alias_mismatches(NS, T.f)[0], 0)
        _, r, _ = audit(raw)
        n = {x["Case"]: x for x in r.js["Event mapping"]["Decision counts by season"]}
        self.assertEqual(n["E5 ball 4 without a recorded walk"]["Modeled"], 0)

    def test_every_batted_result_checked_and_missing_result_not_assumed(self):
        raw = RAW.copy()
        for n, res in enumerate(("Single", "Double", "Triple", "HomeRun")):
            raw.loc[raw.index[raw["PitchCall"].eq("StrikeCalled")][n], "PlayResult"] = res
        e8 = raw.index[raw["PlayResult"].eq("Out")]
        first = [i for i in e8 if raw.loc[i, "PAofInning"] == 1][0]
        later = [i for i in e8 if raw.loc[i, "PAofInning"] > 1][0]
        raw.loc[[first, later], "PlayResult"] = U
        _, r, _ = audit(raw)
        n = {x["Case"]: x for x in r.js["Event mapping"]["Decision counts by season"]}
        self.assertEqual(n["E6 HIT result, not in play"]["2025"], 4)
        self.assertEqual(n["E8 in play, no result, out recorded (notebook: Out)"]["Modeled"], 2)
        proof = {x["Batter out proven"] for x in r.js["Event mapping"]["E8 evidence for in-play pitches with no result but an out recorded"]}
        self.assertEqual(proof, {"yes: bases empty", "not from these fields"})


class DuplicateGames(unittest.TestCase):
    def test_candidates_reported_not_merged(self):
        game = RAW[RAW["GameUID"].eq("game-uid-003")].copy()
        copy = game.assign(GameUID="game-uid-900", PitchUID=game["PitchUID"] + "-x")
        a, r, tmp = audit(pd.concat([RAW, copy], ignore_index=True))
        self.assertEqual(len(a.candidates), 1)
        self.assertGreaterEqual(a.candidates["OverlapPct"].iloc[0], 95)
        self.assertEqual(a.model["_Group"].nunique(), RAW["GameUID"].nunique() + 1)
        self.assertNotIn("game-uid", json.dumps(r.js))
        self.assertIn("game-uid-900", (tmp / "candidate_duplicate_games.csv").read_text())

    def test_clean_games_give_no_candidates(self):
        self.assertEqual(len(audit(RAW)[0].candidates), 0)


class Leakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.held = sorted(RAW["GameUID"].unique())[::4]

    def split(self, raw):
        model, T = prepare(NS, raw)
        m = T.f.loc[model.index]
        te, allte = m["_Group"].isin(self.held), T.f["_Group"].isin(self.held)
        ref = T.fit(T.f[~allte])
        return model, m, te, ref, T.transform(m, ref)

    def test_changed_outcomes_with_evaluation_features_fixed(self):
        raw = RAW.copy()
        change = raw["GameUID"].isin(self.held) & raw["PlayResult"].isin(["Single", "Out"])
        raw.loc[change, "PlayResult"] = "HomeRun"
        m0, f0, te, ref0, y0 = self.split(RAW)
        m1, f1, _, ref1, y1 = self.split(raw)
        pd.testing.assert_frame_equal(m0[FEATURES + ["_Group"]], m1[FEATURES + ["_Group"]])  # features fixed, all rows
        pd.testing.assert_series_equal(ref0, ref1)
        pd.testing.assert_series_equal(y0[~te], y1[~te])
        self.assertGreater((y0[te] - y1[te]).abs().max(), .5)  # evaluation outcomes really changed
        p0, p1 = (A.fit_predict(NS, [], m[~te], y[~te], m[te]) for m, y in ((m0, y0), (m1, y1)))
        pd.testing.assert_frame_equal(p0, p1)
        # control: the notebook's own target fails this test
        self.assertGreater((m0.loc[~te, "TargetRV"] - m1.loc[~te, "TargetRV"]).abs().max(), 1e-4)

    def test_sequential_counts_change_only_later_in_the_same_pa(self):
        base = RAW.drop(columns=["Balls", "Strikes"])
        n = base.groupby(["GameUID", "Inning", "Top/Bottom", "PAofInning"])["PitchNo"].transform("size")
        i = base.index[base["GameUID"].isin(self.held) & base["PitchofPA"].eq(1) & base["PitchCall"].eq("BallCalled") & n.ge(3)][0]
        raw = base.copy()
        raw.loc[i, "PitchCall"] = "StrikeCalled"
        m0, f0, te, ref0, y0 = self.split(base)
        m1, f1, _, ref1, y1 = self.split(raw)
        both = f0.index.intersection(f1.index)
        moved = both[f0.loc[both, "Count"].ne(f1.loc[both, "Count"])]
        self.assertGreater(len(moved), 0)
        self.assertEqual(set(f0.loc[moved, A.KEY]), {f0.loc[i, A.KEY]})
        self.assertTrue((f0.loc[moved, "PitchofPA"].astype(int) > 1).all())
        self.assertEqual(f0.loc[i, "Count"], f1.loc[i, "Count"])
        pd.testing.assert_series_equal(ref0, ref1)
        pd.testing.assert_frame_equal(m0.loc[~te, FEATURES], m1.loc[m1["_Group"].isin(self.held).eq(False), FEATURES])

    def test_2026_never_reaches_frozen_2025(self):
        raw = RAW.copy()
        raw.loc[raw["GameUID"].gt("game-uid-012") & raw["PlayResult"].eq("Out"), "PlayResult"] = "Triple"
        out = []
        for x in (RAW, raw):
            model, T = prepare(NS, x)
            y25 = T.f[T.f["Season"].eq(2025)]
            ref = T.fit(y25, "common")
            out.append((ref, T.transform(y25, ref, "common", 2025)))
        pd.testing.assert_series_equal(out[0][0], out[1][0])
        pd.testing.assert_series_equal(out[0][1], out[1][1])


class ModelComparison(unittest.TestCase):
    def test_refit_loop_equals_notebook_loop(self):
        a, _, _ = audit(RAW)
        with contextlib.redirect_stdout(io.StringIO()):
            scored, perf, shape = NS["fit_oof_models"](a.model.copy())
            mine = A.cross_validate(NS, a, shape)
        for name, c in (("Context only", "OOF_ContextRV"), ("Simple zone/polynomial baseline", "OOF_ZoneBaselineRV"), ("Location XGBoost", "OOF_LocationRV"), ("Location + shape (comparison only)", "OOF_FullRV")):
            np.testing.assert_allclose(mine[name], scored[c], atol=1e-6)

    def test_all_fifteen_metrics_compared(self):
        perf = pd.DataFrame([{"Model": k, "MAE": v[0], "RMSE": v[1], "R2": v[2]} for k, v in A.SAVED.items()])
        t = A.compare_saved(perf)
        self.assertEqual((len(t), bool(t["Match"].all())), (15, True))
        perf.loc[3, "R2"] += 2e-5
        self.assertEqual(int((~A.compare_saved(perf)["Match"]).sum()), 1)


class EndToEnd(unittest.TestCase):
    def run_main(self, raw, *flags):
        t = Path(tempfile.mkdtemp())
        raw.to_excel(t / "d.xlsx", index=False)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            code = A.main(["--data", str(t / "d.xlsx"), "--notebook", str(NOTEBOOK), "--out", str(t / "out"), *flags])
        return code, t / "out", printed.getvalue()

    def test_full_run_with_refits_warnings_and_privacy(self):
        raw = pd.concat([RAW, RAW[RAW["GameUID"].eq("game-uid-002")]], ignore_index=True)  # pasted twice
        lastpa = raw.index[raw["PlayResult"].eq("Out")][:30]
        raw = raw.drop(index=lastpa)  # incomplete plate appearances
        code, out, printed = self.run_main(raw, "--refits")
        self.assertEqual(code, 0, printed)
        js = json.loads((out / "share" / "audit_summary.json").read_text(encoding="utf-8"))
        text = "".join(p.read_text(encoding="utf-8") for p in (out / "share").iterdir())
        for secret in ("game-uid", "pitch-uid", "Pitchman", "Batterson", "-Park"):
            self.assertNotIn(secret, text)
        self.assertTrue(any("duplicate pitch rows" in x["Message"] for x in js["Warnings"]["Warnings raised"]))
        d = js["Diagnostic refits, algorithms and settings unchanged"]
        self.assertEqual(len(d["Isolating reference leakage (mappings and sample unchanged)"]), 20)
        for key in ("Leakage effect", "R6 common frozen 2025 weights, leak-free references", "E10 sensitivity to incomplete plate appearances", "Forward test: original against frozen 2025 definition"):
            self.assertIn(key, d)

    def test_privacy_scan_blocks_names_and_ids(self):
        raw = RAW.assign(PitcherId=1000234567)
        name, uid = raw["Pitcher"].iloc[0], raw["GameUID"].iloc[0]
        flipped = " ".join(reversed(name.split(", ")))
        for leak in (name, name.upper(), flipped, uid, raw["PitchUID"].iloc[7], raw["GameID"].iloc[0], "1000234567"):
            self.assertTrue(A.privacy_violations([f"| x | {leak} |"], raw), leak)
        self.assertFalse(A.privacy_violations(["| ballcalled | 111432 |"], raw))
        self.assertTrue(A.privacy_violations([""], raw, [("t", ["Pitcher", "n"], 3)]))


def shifted(raw):
    """Fielder and suffixed ID columns holding real identifiers plus values displaced from other columns."""
    raw = raw.assign(**{"1B_Name": "Firstman, Joe", "1B_Id": 1000777001, "PitchUID.1": raw["PitchUID"], "PlayID.1": "play-" + raw["PitchNo"].astype(str)}).astype({"1B_Id": object, "GameID": object})
    raw.loc[raw.index[:6], "1B_Name"] = ["StrikeCalled", "InPlay", "Slider", "GameID", "Right", "Single"]
    raw.loc[raw.index[:3], "1B_Id"] = ["BallCalled", "HomeRun", "Pitcher"]
    raw.loc[raw.index[:2], "GameID"] = ["Undefined", "FoulBallNotFieldable"]
    raw.loc[raw.index[40:43], "Stadium"] = ["Firstman, Joe", "game-uid-001", "1000777001"]  # real identifiers displaced into a reported column
    raw.loc[raw.index[50], "KorBB"] = "Firstman, Joe"  # printed by the audit without its space
    return raw


class Privacy(unittest.TestCase):
    SECRETS = ("firstman", "game-uid", "pitch-uid", "1000777001", "pitchman", "batterson")

    @classmethod
    def setUpClass(cls):
        cls.raw = shifted(RAW)
        a, cls.r, _ = audit(cls.raw)
        cls.js = {"Status": cls.r.gates, **cls.r.js}

    def go(self, js, raw=None):
        out = Path(tempfile.mkdtemp())
        (out / "private").mkdir()
        dest, status, rows = A.publish(js, self.raw if raw is None else raw, out)
        text = "".join(p.read_text(encoding="utf-8") for p in dest.iterdir())
        return out, dest, status, rows, text

    def test_identifiers_replaced_coincidences_kept_numbers_kept(self):
        before = json.dumps(self.js, default=str).lower()
        self.assertIn("firstman,joe", before)  # the unsanitized report does leak
        out, dest, status, rows, text = self.go(self.js)
        self.assertEqual(dest.name, "share")
        for s in self.SECRETS:
            self.assertNotIn(s, text.lower())
        new = json.loads((dest / "audit_summary.json").read_text(encoding="utf-8"))
        review = new.pop("Privacy review")
        self.assertGreaterEqual(review["Distinct values replaced"], 3)
        self.assertEqual(sorted(A.numbers(json.loads(json.dumps(self.js, default=str)))), sorted(A.numbers(new)))
        self.assertEqual(set(new), set(self.js))
        calls = {x["PitchCall"] for x in new["Event mapping"]["All result combinations"]}
        self.assertTrue({"strikecalled", "ballcalled", "inplay"} <= calls)
        kinds = set(zip(rows["Field"], rows["Evidence"]))
        self.assertIn(("1B_Name", "is a standard TrackMan category"), kinds)
        self.assertIn(("1B_Name", "is a workbook column heading"), kinds)
        self.assertIn(("1B_Name", "no evidence of coincidence"), kinds)  # one field, both outcomes: no field is exempt
        self.assertIn("Firstman".lower(), (out / "private" / "privacy_matches.csv").read_text(encoding="utf-8-sig"))

    def test_same_number_is_judged_by_type_and_place(self):
        raw = RAW.assign(**{"1B_Id": ["1234567", "0.25", "54321"] + [None] * (len(RAW) - 3)})
        js = {"Status": [], "S": {"rate": .25, "count": 54321, "t": [{"Label": "1234567", "n": 5}, {"Label": "54321", "n": 6}]}}
        _, dest, _, _, _ = self.go(js, raw)
        s = json.loads((dest / "audit_summary.json").read_text(encoding="utf-8"))["S"]
        self.assertEqual((s["rate"], s["count"]), (.25, 54321))
        self.assertTrue(all(x["Label"].startswith("[redacted") for x in s["t"]))
        self.assertEqual([x["n"] for x in s["t"]], [5, 6])

    def test_name_variants_in_free_text(self):
        for v in ("Firstman, Joe", "FIRSTMAN, JOE", "Joe Firstman", "firstman,joe"):
            _, _, _, _, text = self.go({"Status": [], "S": {"note": f"seen with {v} today", "t": [{"x": v, "n": 1}]}})
            self.assertNotIn("firstman", text.lower())
            self.assertIn("seen with", text)

    def test_unlisted_identifiers_caught_by_shape(self):
        bad = ["Nobody, Ann", "O'Neil-Smith, J.P.", "20250614-SomePark-2", "0f8fad5b-d9cb-469f-a165-70867728950e"]
        fine = ["Guv Fuller Field", "Four-Seam", "RelSpeed, SpinRate", "Last PA of half-inning", "E1 reached on error, in play"]
        _, dest, _, _, _ = self.go({"Status": [], "S": {"t": [{"x": v, "n": 1} for v in bad + fine]}})
        got = [r["x"] for r in json.loads((dest / "audit_summary.json").read_text(encoding="utf-8"))["S"]["t"]]
        self.assertTrue(all(x.startswith("[redacted") for x in got[:4]), got)
        self.assertEqual(got[4:], fine)

    def test_safeguard_still_blocks(self):
        # a player-level table is refused even though each name in it was replaced
        _, dest, status, _, _ = self.go({"Status": [], "S": {"t": [{"Pitcher": "Firstman, Joe", "n": 1}]}})
        self.assertEqual((dest.name, status[-1]["Result"]), ("blocked_share", "FAIL"))
        # if replacement ever fails, the strict scan stops the export
        keep = A.Sanitizer.run
        A.Sanitizer.run = lambda self, js: (js, js)
        try:
            out, dest, status, _, _ = self.go(self.js)
        finally:
            A.Sanitizer.run = keep
        self.assertFalse((out / "share").exists())
        self.assertEqual(status[-1]["Result"], "FAIL")

    def test_sanitize_finished_run_locally(self):
        t = Path(tempfile.mkdtemp())
        self.raw.to_excel(t / "d.xlsx", index=False)
        old = t / "run" / "private" / "blocked_share"
        old.mkdir(parents=True)
        js = json.loads(json.dumps(self.js, default=str))
        js["Fingerprints"] = {"Workbook SHA-256": A.hashlib.sha256((t / "d.xlsx").read_bytes()).hexdigest()}
        js["Status"].append({"Check": "Shareable output contains no names or identifiers", "Result": "FAIL", "Detail": "blocked"})
        (old / "audit_summary.json").write_text(json.dumps(js), encoding="utf-8")
        frozen = (old / "audit_summary.json").read_bytes()
        call = lambda data: A.main(["--sanitize", str(t / "run"), "--data", str(data)])
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(call(t / "d.xlsx"), 0)
            self.assertEqual(call(t / "d.xlsx"), 0)  # repeatable; writes share_2
        self.assertTrue((t / "run" / "share_2").exists())
        self.assertNotIn("firstman", printed.getvalue().lower())
        self.assertEqual(frozen, (old / "audit_summary.json").read_bytes())
        RAW.head(50).to_excel(t / "wrong.xlsx", index=False)
        with self.assertRaises(SystemExit):
            call(t / "wrong.xlsx")

