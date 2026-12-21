import unittest
import numpy as np
import pandas as pd
from hitter_tool_grading.experiment import experiment,PRIMARY,VARIANTS
from hitter_tool_grading.model import Config
from hitter_tool_grading.synthetic import make_fixture

class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw,sprint=make_fixture(players=8,pitches=150)
        for col,val in dict(vx0=7.,vy0=-130.,vz0=-5.,ax=-10.,ay=25.,az=-30.).items():
            raw[col]=val
        cls.raw=raw
        cls.sprint=sprint
        cls.cfg=Config(min_reference_players=3,min_games=3,min_swings=12,min_chase_opportunities=12,min_bip=12,bootstrap_draws=5)
        cls.result=experiment(raw,sprint,cls.cfg)

    def test_primary_and_variants(self):
        self.assertEqual(self.result["config"]["geometry"],PRIMARY)
        self.assertEqual(set(self.result["variant_grades"].geometry),set(VARIANTS))
        self.assertTrue(self.result["reference"].reference_valid.all())
        g=self.result["variant_grades"]
        for tool in ("raw_power","game_power","run"):
            p=g.loc[g.tool.eq(tool)].pivot(index=["season","batter"],columns="geometry",values="grade")
            np.testing.assert_allclose(p.native,p[PRIMARY],equal_nan=True)
        self.assertTrue(g.loc[g.geometry.ne(PRIMARY),"grade_low"].isna().all())

    def test_reference_identical_for_fixed_variants(self):
        g=self.result["variant_reference"]
        a=g[g.geometry.eq("frozen_league")].drop(columns="geometry").reset_index(drop=True)
        b=g[g.geometry.eq(PRIMARY)].drop(columns="geometry").reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b)

    def test_reference_not_changed_by_2026_outcome(self):
        altered=self.raw.copy()
        mask=altered.game_date.str.startswith("2026") & altered.description.eq("foul")
        altered.loc[mask,"description"]="swinging_strike"
        other=experiment(altered,self.sprint,self.cfg)
        pd.testing.assert_frame_equal(other["reference"],self.result["reference"])
