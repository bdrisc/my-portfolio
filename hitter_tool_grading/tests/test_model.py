"""Offline behavior tests; no private input or real MLB results required."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from hitter_tool_grading.model import (Config,FEATURES,prepare,grade_metrics,read_sprint,
    run,context_scores,export)
from hitter_tool_grading.synthetic import make_fixture
from hitter_tool_grading.report import render

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw,cls.sprint=make_fixture(players=8,pitches=120)
        cls.cfg=Config(min_reference_players=3,min_games=3,min_swings=12,
                       min_chase_opportunities=12,min_bip=12,bootstrap_draws=10)
        cls.result=run(cls.raw,cls.sprint,cls.cfg)

    def test_post_outcome_excluded(self):
        self.assertFalse({"batter","launch_speed","launch_speed_angle","bat_speed",
                          "description","estimated_woba_using_speedangle","target","season"}&set(FEATURES))

    def test_foul_tip_and_exclusions(self):
        d=self.raw.iloc[:5].copy()
        d["description"]=["foul_tip","foul","hit_into_play","automatic_ball","foul_bunt"]
        x,a=prepare(d)
        self.assertEqual(len(x),3)
        tip=x.loc[x.description.eq("foul_tip")].iloc[0]
        self.assertTrue(tip.swing);self.assertEqual(tip.contact_outcome,0)
        self.assertEqual(a["excluded_descriptions"]["automatic_ball"],1)

    def test_duplication_policy(self):
        sample=self.raw.iloc[:10]
        x,a=prepare(pd.concat([sample,sample.iloc[:1]]))
        self.assertEqual(a["exact_duplicates_removed"],1)
        conflict=sample.iloc[:1].copy();conflict["release_speed"]=70
        with self.assertRaisesRegex(ValueError,"Conflicting"):
            prepare(pd.concat([sample,conflict]))

    def test_missing_tracking_not_zero(self):
        d=self.raw.iloc[:20].copy();d["bat_speed"]=np.nan;d["launch_speed"]=np.nan
        x,_=prepare(d)
        self.assertEqual(x.valid_ev.sum(),0);self.assertEqual(x.valid_bat_speed.sum(),0)

    def test_invalid_count_only_excludes_affected_row(self):
        d=self.raw.iloc[:10].copy();d["balls"]=d.balls.astype(float);d.loc[d.index[0],"balls"]=1.5
        x,_=prepare(d)
        self.assertEqual(x.valid_context.sum(),9)

    def test_split_and_reference_isolation(self):
        # Change every evaluation outcome without changing predictors or reference data.
        x,_=prepare(self.raw)
        before,_,_=context_scores(x,self.cfg)
        y=x.copy();mask=y.season.eq(2026)
        y.loc[mask,"contact_outcome"]=1-y.loc[mask,"contact_outcome"]
        after,_,_=context_scores(y,self.cfg)
        assert_frame_equal(before["contact"].query("season == 2025"),after["contact"].query("season == 2025"))
        np.testing.assert_allclose(before["contact"].expected,after["contact"].expected)
        result=self.result["grades"]
        # Grading parameters ignore evaluation values (even large changes).
        altered=result.drop(columns=["reference_year","reference_n","reference_mean","reference_sd","reference_valid","grade","grade_low","grade_high","grade_available"])
        altered.loc[altered.season.eq(2026),"skill_value"]=10000
        _,refs=grade_metrics(altered,self.cfg)
        assert_frame_equal(refs,self.result["reference"])

    def test_grades_direction_and_bounds(self):
        g=self.result["grades"].query("grade_available")
        self.assertTrue(g.grade.between(20,80).all())
        for _,part in g.groupby("tool"):
            self.assertTrue(part.sort_values("skill_value").grade.is_monotonic_increasing)

    def test_missing_sprint_not_imputed(self):
        result=run(self.raw,read_sprint(None),self.cfg)
        runs=result["grades"].query("tool == 'run'")
        self.assertTrue(runs.grade.isna().all())
        self.assertTrue(runs.n.eq(0).all())

    def test_bad_sprint_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"sprint.csv";pd.concat([self.sprint,self.sprint.iloc[:1]]).to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError,"Duplicate"):read_sprint(p)

    def test_eligibility_and_missing_reference(self):
        r=run(self.raw,self.sprint,Config(min_reference_players=100,min_games=3,min_swings=12,min_chase_opportunities=12,min_bip=12,bootstrap_draws=0))
        self.assertTrue(r["grades"].grade.isna().all())
        self.assertFalse(r["reference"].reference_valid.any())

    def test_export_and_report_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"output";m=export(self.result,path,[],True)
            self.assertEqual(m["status"],"SYNTHETIC DEMO ONLY")
            self.assertIn("grades.csv",m["outputs"])
            self.assertTrue((path/"gates.csv").exists())
            render(self.result,9000001,2026,path/"report.html",True)
            self.assertIn("SYNTHETIC EXAMPLE — NOT MLB RESULTS",(path/"report.html").read_text())
            with self.assertRaises(FileExistsError):export(self.result,path,[],True)

    def test_nonoverlap_required(self):
        with self.assertRaises(ValueError):Config(train_through=2025,reference_year=2025)
        with self.assertRaisesRegex(ValueError,"Supply separate"):
            run(self.raw.query("game_date < '2026'"),self.sprint,self.cfg)

if __name__=="__main__": unittest.main()
