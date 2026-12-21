import unittest
import numpy as np
import pandas as pd
from hitter_tool_grading.review import reconcile_players,candidate_grades
from hitter_tool_grading.robustness import batted_ball_audit,denominator_check,strata,subgroup_audit
from hitter_tool_grading.decision import count_values,transition_reward,decision_experiment,utility_model
from hitter_tool_grading.synthetic import make_fixture
from hitter_tool_grading.model import prepare,WHIFF

class NextPhaseTests(unittest.TestCase):
    def test_exact_barrel_count(self):
        b=pd.DataFrame(dict(season=[2025],batter=[1],game_power=[.1],classified_bip=[100],barrels=[10],savant_bbe=[110],
                            official_barrel_rate=[.091],barrel_rate_delta=[.009],hard_hit_rate_delta=[.01],bbe_count_delta=[-10],hard_hit_rate=[.3],tracked_bip=[100],official_hard_hit_rate=[.273]))
        d,s=reconcile_players(b)
        self.assertEqual(d.barrel_count_delta.iloc[0],0)
        self.assertEqual(d.barrel_rate_common_denominator_delta.iloc[0],0)

    def test_batted_ball_denominator(self):
        raw=pd.DataFrame(dict(game_type=["R"]*3,description=["hit_into_play"]*3,game_date=["2025-07-01"]*3,batter=[1]*3,
                              des=["bunts","single","out"],launch_speed=[40,100,np.nan],launch_speed_angle=[1,6,np.nan]))
        d=batted_ball_audit(raw)
        self.assertEqual(d.all_bip.iloc[0],3)
        self.assertEqual(d.nonbunt_measured.iloc[0],1)
        self.assertEqual(d.nonbunt_barrels.iloc[0],1)
        self.assertEqual(d.unmeasured_nonbunt.iloc[0],1)
        _,s=denominator_check(d,pd.DataFrame(dict(season=[2025],batter=[1],savant_bbe=[3])))
        self.assertEqual(s.query("candidate_denominator == 'all_bip'").exact.iloc[0],1)

    def test_terminal_and_transitions(self):
        d=pd.DataFrame(dict(balls=[3,0,0,1],strikes=[0,2,1,2],description=["ball","foul","called_strike","hit_into_play"],
                            valid_xwoba=[False,False,False,True],estimated_woba_using_speedangle=[np.nan]*3+[.8]))
        v=pd.DataFrame([dict(balls=b,strikes=s,mean=.3+.05*b-.05*s) for b in range(4) for s in range(3)])
        np.testing.assert_allclose(transition_reward(d,v),[.25,0,-.05,.55])

    def test_count_state_training_only(self):
        d=pd.DataFrame([dict(season=2024,game_pk=1,at_bat_number=i*12+b*3+s,pitch_number=1,
                             balls=b,strikes=s,description="hit_into_play",bip=True,valid_xwoba=True,
                             estimated_woba_using_speedangle=.4)
                        for i in range(60) for b in range(4) for s in range(3)])
        values,report=count_values(d)
        self.assertEqual(len(values),12)
        self.assertEqual(report["terminal_coverage"],1)
        with self.assertRaises(ValueError):
            count_values(d.assign(season=2025))

    def test_available_utility(self):
        raw,_=make_fixture(players=8,pitches=750)
        m=raw.game_date.str.startswith("2024")
        raw.loc[m & raw.description.eq("foul"),"description"]="swinging_strike"
        raw.loc[m & raw.description.isin(WHIFF|{"called_strike"}),"strikes"]=2
        raw.loc[m & raw.description.isin({"ball","blocked_ball"}),"balls"]=3
        x,_=prepare(raw)
        t,a=decision_experiment(x)
        self.assertEqual(a["utility_status"],"AVAILABLE_EXPERIMENTAL")
        self.assertIn("decision",set(t["decision_players"].tool))
        self.assertEqual(len(t["utility_action_validation"]),8)

    def test_utility_model_and_subgroups(self):
        raw,_=make_fixture(players=6,pitches=500)
        x,_=prepare(raw)
        d=x.loc[x.season.eq(2024)&x.valid_context].assign(reward=lambda x:x.swing.astype(float)*.1)
        predict=utility_model(d)
        self.assertTrue(np.isfinite(predict(d.head(5))).all())
        detail,paired,bins=subgroup_audit(x,min_rows=50)
        self.assertTrue(paired.n_logistic.eq(paired.n_histogram).all())
        self.assertGreater(len(bins),0)
        tables,report=decision_experiment(x)
        self.assertEqual(set(tables["decision_players"].tool),{"attack","chase"})
        self.assertTrue(report["utility_status"].startswith("UNAVAILABLE"))

if __name__=="__main__":
    unittest.main()
