import unittest
import numpy as np
import pandas as pd
from hitter_tool_grading.player_validation import compare_predictors,distribution

class PlayerValidationTests(unittest.TestCase):
    def fixture(self):
        rows=[]
        for tool in ("contact","discipline"):
            sign=1 if tool=="contact" else -1
            for season in (2025,2026):
                for batter in range(20):
                    rows.append(dict(tool=tool,season=season,batter=batter,grade_available=True,
                        skill_value=batter/20,raw_value=batter/20,
                        observed=sign*batter/20,grade=20+3*batter))
        return pd.DataFrame(rows)

    def test_paired_direction_and_intervals(self):
        d=self.fixture()
        d.loc[(d.season.eq(2026)) & d.batter.eq(0),"grade_available"]=False
        out=compare_predictors(d,draws=50)
        self.assertEqual(len(out),4)
        self.assertTrue(out.n.eq(19).all())
        np.testing.assert_allclose(out.adjusted_spearman,1)
        np.testing.assert_allclose(out.observed_spearman,1)
        np.testing.assert_allclose(out.delta_low,0)
        self.assertEqual(len(distribution(d)),4)

    def test_duplicate_rejected(self):
        d=self.fixture()
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            compare_predictors(pd.concat([d,d]),draws=5)
