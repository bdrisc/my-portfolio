import unittest
import numpy as np
import pandas as pd
from hitter_tool_grading.refine import paired_gain,run_refinement
from hitter_tool_grading.synthetic import make_fixture
from hitter_tool_grading.model import prepare

class RefineTests(unittest.TestCase):
    def test_paired_loss(self):
        g=pd.DataFrame(dict(game_pk=[1,1,2,2],target=[0,1,0,1]))
        base=np.full(4,.5)
        better=np.array([.1,.9,.1,.9])
        result=paired_gain(g,base,better,30)
        self.assertAlmostEqual(result["brier_gain"],.24)
        self.assertGreater(result["log_loss_low"],0)
        self.assertAlmostEqual(paired_gain(g,base,base,30)["brier_gain"],0)

    def test_fixed_candidates(self):
        raw,_=make_fixture(players=6,pitches=750)
        x,_=prepare(raw)
        result=run_refinement(x,10)
        m=result["refinement_metrics"]
        self.assertEqual(len(m),16)
        self.assertEqual(len(result["paired_game_gains"]),8)
        for (_, _),g in m.groupby(["tool","season"]):
            self.assertEqual(g.n.nunique(),1)
            self.assertGreater(g.loc[g.model.eq("logistic_early_calibrated"),"calibration_rows"].iloc[0],0)
            self.assertEqual(g.loc[g.model.eq("logistic_early"),"fit_rows"].iloc[0],
                             g.loc[g.model.eq("logistic_early_calibrated"),"fit_rows"].iloc[0])

if __name__=="__main__":
    unittest.main()
