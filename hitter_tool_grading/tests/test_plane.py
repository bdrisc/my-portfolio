import unittest
import numpy as np
import pandas as pd
from hitter_tool_grading.plane import FRONT,MIDDLE,displacement,plane_diagnostic
from hitter_tool_grading.synthetic import make_fixture

class PlaneTests(unittest.TestCase):
    def test_constant_velocity(self):
        m=pd.DataFrame(dict(vx0=[10.],vy0=[-100.],vz0=[-20.],ax=[0.],ay=[0.],az=[0.]))
        d=displacement(m)
        self.assertTrue(d.valid.iloc[0])
        self.assertAlmostEqual(d.dx.iloc[0],-10*(FRONT-MIDDLE)/100)
        self.assertAlmostEqual(d.dz.iloc[0],20*(FRONT-MIDDLE)/100)

    def test_inverse_and_invalid(self):
        m=pd.DataFrame(dict(vx0=[10.,10.],vy0=[-130.,130.],vz0=[-5.,-5.],ax=[-10.,0.],ay=[25.,0.],az=[-30.,0.]))
        a=displacement(m)
        b=displacement(m,FRONT,MIDDLE)
        self.assertAlmostEqual(a.dx.iloc[0],-b.dx.iloc[0])
        self.assertAlmostEqual(a.dz.iloc[0],-b.dz.iloc[0])
        self.assertFalse(a.valid.iloc[1])
        self.assertTrue(np.isnan(a.dx.iloc[1]))

    def test_comparison_common_sample(self):
        raw,_=make_fixture(players=8,pitches=150)
        for col,val in dict(vx0=7.,vy0=-130.,vz0=-5.,ax=-10.,ay=25.,az=-30.).items():
            raw[col]=val
        tables,_=plane_diagnostic(raw)
        v=tables["plane_validation"]
        self.assertEqual(len(v),12)
        self.assertTrue(v.groupby(["tool","season"]).n.nunique().eq(1).all())
        self.assertTrue(v.groupby(["tool","season"]).training_rows.nunique().eq(1).all())
        old=v.loc[v.season.eq(2025)].pivot(index="tool",columns="geometry",values="brier")
        np.testing.assert_allclose(old.frozen_league,old.front_frozen_league)
        self.assertGreater(tables["plane_geometry"].loc[tables["plane_geometry"].season.eq(2026),"dz_median"].iloc[0],0)
