import unittest
from dataclasses import replace
import numpy as np
import pandas as pd

from hitter_tool_grading.candidate import BASELINE_MODEL, PRIMARY_MODEL
from hitter_tool_grading.diagnose import frozen_bounds
from hitter_tool_grading.experiment import fixed_geometry
from hitter_tool_grading.model import Config, prepare, player_metrics, grade_metrics, eligible
from hitter_tool_grading.prospective import (data_review, evaluate_locked, fixed_grades, protocol,
                                             replay_equal, score)
from hitter_tool_grading.synthetic import make_fixture

class ProspectiveTests(unittest.TestCase):
    def test_frozen_reference_never_moves(self):
        ref=pd.DataFrame(dict(tool=["contact"],reference_year=[2025],reference_n=[100],reference_mean=[0.],reference_sd=[.1],reference_valid=[True]))
        data=pd.DataFrame(dict(tool=["contact","contact"],season=[2027,2027],eligible=[True,False],skill_value=[.1,.4],value_low=[0.,0.],value_high=[.2,.5]))
        out=fixed_grades(data,ref)
        self.assertEqual(out.grade.iloc[0],60)
        self.assertTrue(np.isnan(out.grade.iloc[1]))
        self.assertTrue(out.reference_year.eq(2025).all())

    def test_historical_mismatch(self):
        a=pd.DataFrame(dict(tool=["contact"],n=[100],grade=[60.]))
        replay_equal(a,a.copy(),["tool"],["grade"],["n"],1e-8)
        with self.assertRaises(ValueError):
            replay_equal(a,a.assign(grade=59.),["tool"],["grade"],["n"],1e-8)

    def test_future_data_and_scoring(self):
        raw,sprint=make_fixture(players=8,pitches=600)
        x,_=prepare(raw)
        _,league=frozen_bounds(x,Config())
        refs_frame=fixed_geometry(x.query("season == 2025"),league)
        models={tool:{BASELINE_MODEL:lambda g:np.full(len(g),.5),
                      PRIMARY_MODEL:lambda g:np.full(len(g),.7)} for tool in ("contact","discipline")}
        scores,_,_=score(refs_frame,models,2025)
        cfg=Config(min_reference_players=2,bootstrap_draws=0)
        prior,refs=grade_metrics(player_metrics(refs_frame,scores,sprint,cfg),cfg)
        raw=raw.loc[raw.game_date.str.startswith("2026")].copy()
        raw["game_date"]=raw.game_date.str.replace("2026","2027")
        raw["des"]="ordinary pitch"
        for c,v in dict(vx0=0,vy0=-130,vz0=0,ax=0,ay=20,az=-30).items():
            raw[c]=v
        sp=sprint.query("season == 2026").assign(season=2027)
        games=raw.groupby("game_pk").game_date.first().to_dict()
        design={**protocol()["design"],"min_games":1,"min_sprint_matches":1,"paired_draws":20,"min_subgroup_n":10}
        frame,audit,quality,checks=data_review(raw,sp,games,league,design)
        self.assertTrue(all(checks.values()),quality)
        with self.assertRaises(ValueError):
            data_review(raw.assign(game_date="2026-05-01"),sp,games,league,design)
        with self.assertRaises(ValueError):
            data_review(pd.concat([raw,raw.iloc[:1]]),sp,games,league,design)
        result=evaluate_locked(frame,sp,models,refs,prior.assign(season=2026),design)
        self.assertEqual(len(result["gates"]),2)
        self.assertTrue(result["grades"].season.eq(2027).all())
        self.assertTrue(result["grades"].reference_year.eq(2025).all())
        self.assertEqual(len(result["validation"]),4)

if __name__=="__main__":
    unittest.main()
