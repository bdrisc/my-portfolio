"""Corrected methodology. Every defect here was seen in the real-data audit; the data is synthetic."""
import contextlib
import io
import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ccbl_location_plus.tests.support import NOTEBOOK
from ccbl_location_plus import audit as A
from ccbl_location_plus import models, pipeline, references
from ccbl_location_plus.evaluate import bootstrap, metrics, transition
from ccbl_location_plus.reconcile import parse_date, pitch_type
from ccbl_location_plus.synthetic import U, simulate

NS, _, _ = A.load_notebook(NOTEBOOK)
RAW = simulate(8).assign(HomeTeam=lambda d: "H" + d["Stadium"], AwayTeam="AWY", Level="Cape Cod Baseball League", League="CCBL").astype({c: object for c in ["Balls", "Strikes", "PitchNo", "PAofInning", "PitchofPA", "Inning", "Date", "PlateLocSide", "PlateLocHeight"]})
PA = ["GameUID", "Inning", "Top/Bottom", "PAofInning"]
SIZE = RAW.groupby(PA)["PitchNo"].transform("size")
LAST = RAW["PitchofPA"].eq(SIZE)


def corrected(raw):
    rep = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pipeline.corrected_frame(raw, rep), rep


def pick(mask, n=0):
    return RAW.index[mask][n]


def edit(**changes):
    """edit(PitchCall={index: value}) returns a changed copy."""
    d = RAW.copy()
    for c, m in changes.items():
        for i, v in m.items():
            d.at[i, c.replace("__", "/")] = v
    return d


class Events(unittest.TestCase):
    def one(self, i, **values):
        d, _ = corrected(edit(**{k: {i: v} for k, v in values.items()}))
        return d.loc[i]

    def test_clean_data_is_untouched(self):
        d, _ = corrected(RAW)
        self.assertTrue(d["Reason"].eq("eligible").all())
        self.assertFalse(d["count_repaired"].any())

    def test_outs_and_exclusions(self):
        i = pick(LAST & RAW["PlayResult"].eq("Out"))
        for result in ("Error", "FieldersChoice", "Sacrifice"):
            self.assertEqual(self.one(i, PlayResult=result, TaggedHitType="FlyBall")["TerminalEvent"], "Out")
        self.assertEqual(self.one(i, PlayResult="Sacrifice", TaggedHitType="Bunt")["Reason"], "sacrifice_bunt")
        self.assertEqual(self.one(i, PlayResult=U, OutsOnPlay=1)["Reason"], "in_play_without_result")  # never assumed out
        self.assertEqual(self.one(i, PitchCall="CatchersInterference", PlayResult=U)["Reason"], "interference")
        self.assertEqual(self.one(i, PitchCall=U, PlayResult=U)["Reason"], "unknown_call")

    def test_intentional_walk(self):
        i = pick(LAST & RAW["KorBB"].eq("Walk"))
        self.assertEqual(self.one(i, PitchCall="BallIntentional")["Reason"], "intentional_walk")
        one_pitch = pick(LAST & SIZE.eq(1))
        self.assertEqual(self.one(one_pitch, PitchCall="BallIntentional", PlayResult=U)["Reason"], "intentional_walk")

    def test_hit_batter_recorded_as_walk(self):
        early = pick(LAST & RAW["PlayResult"].eq("Out") & RAW["Balls"].lt(3))
        x = self.one(early, PitchCall="HitByPitch", KorBB="Walk", PlayResult=U)
        self.assertEqual((x["TerminalEvent"], x["Reason"]), ("HBP", "eligible"))  # a walk was impossible
        full = pick(LAST & RAW["KorBB"].eq("Walk"))
        self.assertEqual(self.one(full, PitchCall="HitByPitch")["Reason"], "event_conflict")  # ball four or hit batter

    def test_strikeouts(self):
        k = pick(LAST & RAW["KorBB"].eq("Strikeout"))
        for result in ("StolenBase", "CaughtStealing", "Error"):
            self.assertEqual(self.one(k, PlayResult=result)["TerminalEvent"], "Out")
        self.assertEqual(self.one(k, PitchCall="FoulBallNotFieldable")["TerminalEvent"], "Out")  # two-strike bunt foul
        self.assertEqual(self.one(k, PlayResult="Single")["Reason"], "event_conflict")

    def test_runner_out_ends_pa_incomplete(self):
        i = pick(LAST & RAW["PlayResult"].eq("Out") & SIZE.ge(2))
        d, _ = corrected(edit(PitchCall={i: "BallCalled"}, PlayResult={i: "CaughtStealing"}))
        self.assertEqual(d.loc[i, "Reason"], "incomplete")
        self.assertTrue(d["TerminalEvent"][d["_PAKey"].eq(d.loc[i, "_PAKey"])].isna().all())


class PlateAppearances(unittest.TestCase):
    def test_one_blank_inning_affects_only_its_own_pa(self):
        i = pick(RAW["PitchofPA"].eq(2) & SIZE.ge(3))
        d, rep = corrected(edit(Inning={i: None}))
        self.assertEqual(d["Reason"].ne("eligible").sum(), 0)  # same PA on both sides, so it is recovered
        self.assertEqual(rep["PA reconstruction by game"]["Method"].tolist(), ["recorded position"])

    def test_missing_pitch_excludes_only_that_pa(self):
        i = pick(RAW["PitchofPA"].eq(2) & SIZE.ge(4))
        d, _ = corrected(RAW.drop(index=i))
        bad = d[d["Reason"].ne("eligible")]
        self.assertEqual(set(bad["Reason"]), {"sequence_gap"})
        self.assertEqual(len(bad), SIZE[i] - 1)

    def test_stuck_count_is_rebuilt_only_when_confirmed(self):
        i = pick(RAW["PitchofPA"].eq(2) & SIZE.ge(4) & RAW["Balls"].eq(1))
        d, _ = corrected(edit(Balls={i: 0}))
        self.assertEqual((d.loc[i, "Balls"], bool(d.loc[i, "count_repaired"]), d.loc[i, "Reason"]), (1, True, "eligible"))
        j = pick(LAST & SIZE.eq(2) & RAW["Balls"].eq(1) & RAW["PitchCall"].eq("InPlay"))
        d, _ = corrected(edit(Balls={j: 0}))
        self.assertEqual(d.loc[j, "Reason"], "count_inconsistent")  # nothing confirms either version

    def test_impossible_count_is_not_clipped(self):
        j = pick(LAST & SIZE.eq(1))
        d, _ = corrected(edit(Balls={j: 4}))
        self.assertEqual(d.loc[j, "Reason"], "count_inconsistent")

    def test_batters(self):
        i = pick(LAST & SIZE.ge(4))
        same = RAW.index[RAW[PA].eq(RAW.loc[i, PA]).all(axis=1)]
        d, _ = corrected(edit(Batter={same[-1]: "Pinch, Hitter"}))
        self.assertTrue(d.loc[same, "Reason"].eq("eligible").all() and d.loc[same, "batter_substitution"].all())
        d, _ = corrected(edit(Batter={same[1]: "Other, Man"}))  # A B A is not a substitution
        self.assertTrue(d.loc[same, "Reason"].eq("batter_inconsistent").all())

    def test_bad_position_column_falls_back_for_that_game_only(self):
        d0 = RAW.copy()
        g = d0["GameUID"].eq("game-uid-002")
        d0.loc[g, "PAofInning"] = 1
        d, rep = corrected(d0)
        self.assertEqual(rep["PA reconstruction by game"].set_index("Method")["Games"].to_dict(), {"recorded position": 15, "PitchofPA resets": 1})
        self.assertGreater(d["Reason"].eq("eligible").mean(), .999)

    def test_targets_are_built_before_location_filtering(self):
        i = pick(RAW["PitchofPA"].eq(2) & SIZE.ge(4))
        d, _ = corrected(edit(PlateLocSide={i: None}))
        self.assertEqual(d["Reason"].value_counts().to_dict().get("location_missing"), 1)
        T0, T1 = references.targets(corrected(RAW)[0]), references.targets(d)
        pd.testing.assert_series_equal(T0.fit(T0.f, "common"), T1.fit(T1.f, "common"))


class Sources(unittest.TestCase):
    def test_displaced_numbers_are_not_dates(self):
        p = parse_date(pd.Series([45823, 17.25, "2025-06-14", None, "1970-01-01", pd.Timestamp("2026-07-01")], dtype=object))
        self.assertEqual(p.dt.strftime("%Y-%m-%d").tolist(), ["2025-06-15", np.nan, "2025-06-14", np.nan, np.nan, "2026-07-01"])

    def test_season(self):
        d, rep = corrected(edit(Date={5: None, 9: pd.Timestamp("2026-06-14")}))
        self.assertEqual(d.loc[5, "Season"], 2025)
        self.assertEqual(d.loc[9, "RowReason"], "season_unresolved")
        self.assertEqual(rep["facts"]["Date year contradicts GameID year"], 1)

    def test_shifted_row_recovered_only_with_evidence(self):
        d0 = RAW.astype({c: object for c in ["Stadium", "Level", "League", "GameID", "GameUID", "PitchUID"]})
        for i, home in ((20, None), (40, "WRONG")):
            real = d0.loc[i].copy()
            d0.loc[i, ["Stadium", "Level", "League", "GameID", "PitchUID", "GameUID"]] = [real["Level"], real["League"], real["GameID"], real["PitchUID"], 88.1, "2025-06-14"]
            if home:
                d0.at[i, "HomeTeam"] = home
        d, _ = corrected(d0)
        for c in ("GameUID", "PitchUID", "Stadium"):
            self.assertEqual(d.loc[20, c], RAW.loc[20, c])
        self.assertEqual((d.loc[20, "Reason"], d.loc[40, "RowReason"]), ("eligible", "game_unidentified"))

    def test_second_copies_fill_blanks_only_when_aligned(self):
        d0 = RAW.assign(**{"PitchUID.1": RAW["PitchUID"].astype(object), "PitchCall.1": RAW["PitchCall"].astype(object)})
        d0["PitchCall"] = d0["PitchCall"].astype(object)
        d0.loc[[3, 4], "PitchCall"] = None
        d0.at[4, "PitchUID.1"] = 12.5
        d0.at[6, "PitchCall.1"] = "nonsense"
        d, rep = corrected(d0)
        self.assertEqual(d.loc[3, "PitchCall"], RAW.loc[3, "PitchCall"])
        self.assertTrue(pd.isna(d.loc[4, "PitchCall"]))
        self.assertEqual(d.loc[6, "PitchCall"], RAW.loc[6, "PitchCall"])
        t = rep["Second-copy columns"].set_index("Column").loc["PitchCall"]
        self.assertEqual((t["BlankFilled"], t["FillRefused"], t["DifferAlignedRows"]), (1, 1, 1))

    def test_duplicates(self):
        g = RAW["GameUID"].eq("game-uid-001")
        copy = RAW[g].copy()
        ix = list(copy.index)
        mid = [i for i in ix if RAW.loc[i, "Inning"] > 5 and RAW.loc[i, "PitchCall"] == "BallCalled" and RAW.loc[i, "KorBB"] == U]
        copy["Tilt"] = "1:15"                                  # metadata
        label = [i for i in ix if RAW.loc[i, "Inning"] == 5][0]
        copy.loc[label, "MyPitchType"] = "Curveball"           # label contradiction
        copy.loc[ix[1], "PlateLocSide"] = 1.234                # location contradiction
        copy.loc[mid[3], "PitchCall"] = "StrikeCalled"         # event contradiction the counts can settle
        copy.loc[ix[2], "Pitcher"] = "Renamed, Al"
        both = pd.concat([RAW, copy], ignore_index=True)
        d, rep = corrected(both)
        at = lambda i: d[d["PitchUID"].eq(RAW.loc[i, "PitchUID"])].iloc[0]
        self.assertEqual(len(d), len(RAW))
        self.assertEqual(at(label)["Reason"], "pitch_type_unresolved")
        self.assertEqual(at(ix[1])["RowReason"], "duplicate_conflict")
        self.assertEqual((at(mid[3])["PitchCall"], at(mid[3])["Reason"]), ("BallCalled", "eligible"))
        self.assertTrue(at(ix[2])["IdentityConflict"])
        kinds = rep["Duplicate pitches"].set_index("Class")["Pitches"]
        self.assertEqual((kinds["label_conflict"], kinds["unresolved_conflict"], kinds["event_conflict"], kinds["metadata_only"]), (1, 1, 1, g.sum() - 4))
        d2, _ = corrected(pd.concat([copy, RAW], ignore_index=True))  # which copy comes last does not matter
        self.assertEqual(d["Reason"].value_counts().to_dict(), d2["Reason"].value_counts().to_dict())

    def test_labels_and_locations(self):
        d, _ = corrected(edit(MyPitchType={0: U, 1: None, 2: "Other", 3: "S", 4: None}, TaggedPitchType={0: "Slider", 1: U, 4: None}, AutoPitchType={1: "Curveball", 4: None},
                              PlateLocHeight={5: -1.5, 6: 9.0, 7: 0}, PlateLocSide={7: 0}))
        self.assertEqual(d.loc[[0, 1], ["PitchType", "LabelSource"]].values.tolist(), [["Slider", "TaggedPitchType"], ["Curveball", "AutoPitchType"]])
        self.assertEqual(set(d.loc[[2, 3, 4], "Reason"]), {"pitch_type_unresolved"})
        self.assertEqual(d.loc[[5, 6, 7], "Reason"].tolist(), ["eligible", "location_out_of_range", "location_out_of_range"])


class SameAsNotebook(unittest.TestCase):
    def test_weights_calls_labels_and_models_are_the_originals(self):
        for y in (2025, 2026):
            self.assertEqual({k: round(v, 12) for k, v in NS["event_run_values_for_season"](y).items()}, {k: round(v, 12) for k, v in references.event_run_values(y).items()})
        self.assertEqual([references.SPEC[k] for k in ("BALL_CALLS", "STRIKE_CALLS", "FOUL_CALLS", "COUNT_EXPECTANCY_PRIOR")], [NS[k] for k in ("BALL_CALLS", "STRIKE_CALLS", "FOUL_CALLS", "COUNT_EXPECTANCY_PRIOR")])
        for alias in NS["PITCH_TYPE_MAP"]:
            if alias != "fourseamfour-seam":
                self.assertEqual(pitch_type(alias), NS["normalize_pitch_type"](alias), alias)
        source = "".join("".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"])
        for k, v in models.XGB.items():
            self.assertRegex(source, rf"{k}\s*=\s*({v!r}|\"{v}\"|{v}0|RANDOM_STATE)")
        self.assertEqual((models.CONTEXT, models.ZONE, models.LOCATION), (NS["CONTEXT_CATEGORICAL"], NS["ZONE_NUMERIC"], NS["LOCATION_NUMERIC"]))

    def test_predictions_equal_the_notebook_loop(self):
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            full, model = pipeline.legacy_frame(NS, RAW)
            scored, _, _ = NS["fit_oof_models"](model.copy())
            folds = pd.Series(0, index=model["_Group"].astype(str).unique())
            for n, (_, te) in enumerate(NS["GroupKFold"](5).split(model, groups=model["_Group"]), 1):
                folds[model["_Group"].astype(str).iloc[te].unique()] = n
            p = Path(tempfile.mkdtemp())
            T = references.targets(full)
            s = pipeline.Runner(folds, p, "t").cross_validate("x", T, pd.Series(full.index.isin(model.index), index=full.index), leaky=True)
        for name, c in pipeline.SAVED_COLUMNS.items():
            np.testing.assert_allclose(s["pred"][name], scored[c], atol=1e-6)


class Leakage(unittest.TestCase):
    """Outcomes change; every feature of every pitch stays the same."""
    @classmethod
    def setUpClass(cls):
        cls.games = sorted(RAW["GameUID"].unique())
        cls.folds = pd.Series([1 + i % 4 for i in range(len(cls.games))], index=cls.games)

    def run_cv(self, raw, forward=False):
        d, _ = corrected(raw)
        T = references.targets(d)
        E = d["Reason"].eq("eligible")
        R = pipeline.Runner(self.folds, Path(tempfile.mkdtemp()), "t")
        with contextlib.redirect_stdout(io.StringIO()):
            return d, R.forward("f", T, E) if forward else R.cross_validate("s", T, E, spec="common")

    def test_held_out_fold(self):
        held = RAW["GameUID"].map(self.folds).eq(1)
        raw = RAW.copy()
        raw.loc[held & raw["PlayResult"].isin(["Single", "Out"]), "PlayResult"] = "HomeRun"
        (d0, a), (d1, b) = self.run_cv(RAW), self.run_cv(raw)
        pd.testing.assert_frame_equal(d0[models.CONTEXT + models.ZONE], d1[models.CONTEXT + models.ZONE])
        ix = RAW.index[held]
        pd.testing.assert_frame_equal(a["pred"].loc[ix], b["pred"].loc[ix])  # includes Location+
        self.assertEqual(a["norm"][0]["TrainSDValue"], b["norm"][0]["TrainSDValue"])
        self.assertGreater((a["y"][ix] - b["y"][ix]).abs().max(), .5)

    def test_2026_cannot_reach_the_forward_model(self):
        raw = RAW.copy()
        raw.loc[raw["GameUID"].gt("game-uid-008") & raw["PlayResult"].isin(["Single", "Out"]), "PlayResult"] = "HomeRun"
        (_, a), (_, b) = self.run_cv(RAW, True), self.run_cv(raw, True)
        pd.testing.assert_frame_equal(a["pred"], b["pred"])
        self.assertEqual(a["norm"], b["norm"])
        same = RAW.loc[a["y"].index, "PlayResult"].eq(raw.loc[a["y"].index, "PlayResult"])
        pd.testing.assert_series_equal(a["y"][same], b["y"][same])

    def test_direction_and_scale(self):
        _, s = self.run_cv(RAW)
        p = s["pred"]
        self.assertGreater((p[models.CTX] - p[models.LOC]).corr(p["Location+"]), 0)


class Evaluation(unittest.TestCase):
    def test_bootstrap_and_transition(self):
        rng = np.random.default_rng(1)
        y = pd.Series(rng.normal(size=4000))
        games = pd.Series(np.repeat(np.arange(40), 100).astype(str))
        pred = pd.DataFrame({m: y * w for m, w in zip(models.NAMES, (0, .1, .2, .5, .5))})
        t = bootstrap("x", y, pred, games, 300).set_index(["Comparison", "Metric"])
        x = t.loc[(f"{models.LOC} minus {models.MEAN}", "RMSE")]
        self.assertTrue(x["Low95"] < x["Difference"] < x["High95"] < 0)
        self.assertEqual(t.loc[(f"{models.FULL} minus {models.LOC}", "RMSE"), "High95"], 0)
        a, b = {"y": y[:3000], "pred": pred}, {"y": y[1000:] + 1, "pred": pred + 1}
        rows, _ = transition("c", a, b, games)
        for k in ("RMSE", "R2"):
            total = rows[[f"{k} before", f"{k} target effect", f"{k} prediction effect", f"{k} sample effect"]].sum(axis=1)
            np.testing.assert_allclose(total, rows[f"{k} after"])
        self.assertEqual(rows["CommonPitches"].iloc[0], 2000)
        self.assertAlmostEqual(metrics([1, 2, 3], [1, 2, 3])["R2"], 1)


class WholeRun(unittest.TestCase):
    def test_run_resume_and_privacy(self):
        t = Path(tempfile.mkdtemp())
        g = RAW["GameUID"].eq("game-uid-003")
        raw = pd.concat([RAW, RAW[g].assign(Tilt="1:00")], ignore_index=True)
        last_out = raw.index[raw["PlayResult"].eq("Out")]
        raw.loc[last_out[:5], ["PitchCall", "PlayResult"]] = ["BallCalled", "CaughtStealing"]
        raw.loc[last_out[10:14], "League"] = raw.loc[last_out[10:14], "GameID"]
        raw.to_excel(t / "d.xlsx", index=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full, model = pipeline.legacy_frame(NS, raw)
        extra = model.iloc[[0]].assign(PitchUID="pitch-uid-gone", TerminalEvent="Out")
        with pd.ExcelWriter(t / "s.xlsx") as w:
            pd.concat([model, extra])[["PitchUID", "Season", "TerminalEvent", "PitchCall"]].to_excel(w, sheet_name="Pitch Level OOF", index=False)
            pd.DataFrame({"Model": [*A.SAVED][1:], "MAE": .1, "RMSE": .2, "R2": 0.}).to_excel(w, sheet_name="2025 to 2026 Validation", index=False)
        texts = []
        for _ in range(2):
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(pipeline.run(t / "d.xlsx", NOTEBOOK, t / "out", t / "s.xlsx", 100), 0, printed.getvalue())
            texts.append(printed.getvalue())
        self.assertNotIn(": fitting", texts[1])
        one, two = ((t / "out" / d / "audit_summary.json").read_text(encoding="utf-8") for d in ("share", "share_2"))
        self.assertEqual(json.loads(one)["Corrected model"], json.loads(two)["Corrected model"])
        for secret in ("game-uid", "pitch-uid", "Pitchman", "Batterson", "-Park"):
            self.assertNotIn(secret, one)
        note = json.loads(one)["Baseline reproduction"]["Pitches in the saved run but not in this one"]
        self.assertEqual([x["Reason"] for x in note], ["row is no longer in the workbook"])


if __name__ == "__main__":
    unittest.main()
