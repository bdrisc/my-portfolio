import unittest
import numpy as np
import pandas as pd

from hitter_tool_grading.benchmark import hitting_rows, savant_rows, bat_tracking_rows, matched_correlations, shrinkage

class BenchmarkTests(unittest.TestCase):
    def test_hitting_schema(self):
        stat=dict(plateAppearances=200,atBats=170,hits=50,strikeOuts=40,baseOnBalls=25,
                  intentionalWalks=5,homeRuns=10,totalBases=90,stolenBases=10,caughtStealing=2)
        row=dict(season="2025",player=dict(id=1,fullName="Test Player"),stat=stat)
        payload=dict(stats=[dict(totalSplits=1,splits=[row])])
        d=hitting_rows(payload,2025)
        self.assertAlmostEqual(d.unintentional_bb_rate.iloc[0],.10)
        self.assertAlmostEqual(d.iso.iloc[0],40/170)
        self.assertAlmostEqual(d.k_avoidance.iloc[0],-.2)
        payload["stats"][0]["totalSplits"]=2
        with self.assertRaises(ValueError):
            hitting_rows(payload,2025)

    def test_savant_denominators(self):
        d=pd.DataFrame(dict(player_id=[1],attempts=[100],barrels=[10],brl_percent=[10.],
                            ev95percent=[45.],avg_hit_speed=[90.],max_hit_speed=[110.]))
        self.assertAlmostEqual(savant_rows(d,2025).official_barrel_rate.iloc[0],.1)
        with self.assertRaises(ValueError):
            savant_rows(pd.concat([d,d]),2025)

    def test_bat_speed_qualification(self):
        d=pd.DataFrame(dict(id=[1,2],swings_competitive=[149,150],avg_bat_speed=[71.,73.]))
        out=bat_tracking_rows(d,2025)
        self.assertTrue(np.isnan(out.official_bat_speed.iloc[0]))
        self.assertEqual(out.official_bat_speed.iloc[1],73.)

    def test_common_samples(self):
        d=pd.DataFrame(dict(season=[2025]*4,a=[1,2,3,4],b=[1,3,2,np.nan],target=[1,2,3,4]))
        v=matched_correlations(d,["a","b"],["target"],"synthetic",min_n=3)
        self.assertEqual(v.n.tolist(),[3,3])
        self.assertAlmostEqual(v.spearman.iloc[0],1.)

    def test_shrinkage_pairs(self):
        rows=[]
        for y in (2025,2026):
            for tool in ("contact","discipline"):
                for b in range(1,5):
                    rows.append(dict(season=y,tool=tool,batter=b,n=150+b,raw_value=b/100,
                                     observed=b/10,grade_available=True))
        out=shrinkage(pd.DataFrame(rows))
        self.assertEqual(len(out),20)
        self.assertTrue(out.n.eq(4).all())

if __name__=="__main__":
    unittest.main()
