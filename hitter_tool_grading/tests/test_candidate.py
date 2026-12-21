import unittest
import numpy as np
import pandas as pd
from hitter_tool_grading.candidate import run_candidate,compare_previous,probability_gates
from hitter_tool_grading.model import Config,prepare,run_prepared
from hitter_tool_grading.synthetic import make_fixture
from hitter_tool_grading.experiment import fixed_geometry
from hitter_tool_grading.diagnose import frozen_bounds

class CandidateTests(unittest.TestCase):
    def test_candidate_retains_power_and_running(self):
        raw,sprint=make_fixture(players=8,pitches=500)
        x,audit=prepare(raw)
        cfg=Config(min_reference_players=3,min_games=3,min_swings=12,min_chase_opportunities=12,min_bip=12,bootstrap_draws=3)
        _,league=frozen_bounds(x,cfg)
        frame=fixed_geometry(x,league)
        previous=run_prepared(frame,sprint,cfg,audit)
        result=run_candidate(frame,sprint,cfg)
        g=result["grades"]
        mock=g.loc[g.grade_available & g.tool.isin(["contact","discipline"]),["season","batter","tool","n","skill_value"]].rename(columns={"skill_value":"skill"}).assign(model="histogram_full",qualified=True)
        delta=compare_previous(g,previous["grades"],mock)
        self.assertTrue(delta.loc[delta.tool.isin(["raw_power","game_power","run"]),"grade_delta"].dropna().eq(0).all())
        self.assertEqual(len(result["gates"]),4)
        self.assertTrue(g.loc[g.grade_available & g.tool.eq("contact"),"grade_low"].notna().all())
        bad=mock.copy()
        bad.loc[bad.index[0],"skill"]+=.1
        with self.assertRaises(ValueError):
            compare_previous(g,previous["grades"],bad)

if __name__=="__main__":
    unittest.main()
