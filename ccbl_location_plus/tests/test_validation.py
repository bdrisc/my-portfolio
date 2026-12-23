"""Phase 2 statistics checked against simulations with known answers, plus identity, splits and privacy."""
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
from ccbl_location_plus import pipeline
from ccbl_location_plus.synthetic import simulate
from ccbl_location_plus.validation import run as V
from ccbl_location_plus.validation import stats as S
from ccbl_location_plus.validation.data import FORWARD, add_regions, identify_pitchers, own_midpoint


def pitchers(count=150, tau=3.0, game_sd=2.0, pitch_sd=15.0, seed=1):
    """Known truth: pitcher means spread by tau; games and pitches add noise."""
    rng, rows = np.random.default_rng(seed), []
    skill = rng.normal(100, tau, count)
    for i in range(count):
        for g in range(rng.integers(2, 10)):
            n = rng.integers(15, 60)
            rows.append(pd.DataFrame({"u": f"p{i:03d}", "g": f"g{i}-{g}", "x": skill[i] + rng.normal(0, game_sd) + rng.normal(0, pitch_sd, n)}))
    return pd.concat(rows, ignore_index=True), skill


class Reliability(unittest.TestCase):
    def test_recovers_known_reliability(self):
        d, _ = pitchers()
        f = S.reliability(S.Units(d["u"], d["g"], d[["x"]], 50), 100)["x"]
        self.assertAlmostEqual(np.sqrt(f["tau2"]), 3.0, delta=.6)
        truth = 9 / (9 + (225 + 4 * 37) / 200)  # 200 pitches, about 37 a game
        self.assertAlmostEqual(float(S.curve(f, [200])[0][0]), truth, delta=.07)
        n, lo, hi = S.pitches_needed(f, .7)
        self.assertTrue(lo <= n <= hi)
        self.assertAlmostEqual(float(S.curve(f, [n])[0][0]), .7, places=6)

    def test_no_skill_means_no_reliability(self):
        d, _ = pitchers(tau=0)
        f = S.reliability(S.Units(d["u"], d["g"], d[["x"]], 50), 100)["x"]
        self.assertLess(f["sb_low"], .1)
        self.assertEqual(S.pitches_needed(f, .7)[2], np.inf)

    def test_games_are_never_split_and_filters_hold(self):
        d, _ = pitchers(20)
        u = S.Units(d["u"], d["g"], d[["x"]], 50)
        (na, a), (nb, b) = u.halves(np.random.default_rng(0))
        np.testing.assert_allclose(na + nb, u.total)
        np.testing.assert_allclose((na * np.nan_to_num(a[:, 0]) + nb * np.nan_to_num(b[:, 0])) / u.total, d.groupby("u")["x"].mean()[u.names])
        self.assertTrue((u.games >= 2).all() and (u.total >= 50).all())

    def test_grade_intervals_cover_the_truth(self):
        d, skill = pitchers(200, seed=4)
        u = S.Units(d["u"], d["g"], d[["x"]], 50)
        f = S.reliability(u, 60)["x"]
        g = S.grades(u, "x", f, 100.0, 300).set_index("Unit")
        true = pd.Series({f"p{i:03d}": v for i, v in enumerate(skill)}).reindex(g.index)
        self.assertGreater(((g["Low95"] <= true) & (true <= g["High95"])).mean(), .9)
        self.assertGreater(((g["StabilizedLow95"] <= true) & (true <= g["StabilizedHigh95"])).mean(), .88)
        self.assertLess(((g["Stabilized"] - true) ** 2).mean(), ((g["Mean"] - true) ** 2).mean())


class Incremental(unittest.TestCase):
    def table(self, effect, n=200):
        rng = np.random.default_rng(3)
        zone = rng.normal(size=n)
        loc = .6 * zone + rng.normal(size=n)
        return pd.DataFrame({"zone": zone, "loc": loc, "y": -zone + effect * loc + rng.normal(size=n), "w": rng.integers(50, 300, n)})

    def compare(self, effect):
        m, c = S.nested(self.table(effect), "y", "w", {"Intercept only": [], "a": ["zone"], "b": ["zone", "loc"]}, [("a", "b", "loc")], 500)
        return m, c.iloc[0]

    def test_real_and_absent_effects(self):
        _, c = self.compare(-1.0)
        self.assertTrue(c["High95"] < 0 and c["Gain Low95"] > 0)
        _, c = self.compare(0.0)
        self.assertTrue(c["Low95"] < 0 < c["High95"])

    def test_leave_one_out_shortcut_equals_refitting(self):
        t = self.table(-1, 40)
        X, y, w = S.design(t, ["zone", "loc"]), t["y"].to_numpy(), t["w"].to_numpy(float)
        slow = [X[i] @ S.wls(np.delete(X, i, 0), np.delete(y, i), np.delete(w, i)) for i in range(40)]
        np.testing.assert_allclose(S.leave_one_out(X, y, w), slow)


class Data(unittest.TestCase):
    def test_regions(self):
        d = add_regions(pd.DataFrame({"PlateLocSide": [0, .83, .84, -1.2, 0, 3], "PlateLocHeight": [2.5, 2.5, 2.5, 2.5, 4.4, 2.5]}))
        self.assertEqual(d["Zone%"].tolist(), [100, 100, 0, 0, 0, 0])
        np.testing.assert_allclose(d[["Heart%", "Edge%", "Chase%", "Waste%"]].sum(axis=1), 100)
        self.assertEqual(d[["Heart%", "Edge%", "Chase%", "Waste%"]].idxmax(axis=1).tolist(), ["Heart%", "Edge%", "Edge%", "Chase%", "Chase%", "Waste%"])

    def test_early_games_precede_late_games(self):
        d = pd.DataFrame({"Player": ["a"] * 9 + ["b"] * 4, "_Order": ["1"] * 3 + ["3"] * 3 + ["2"] * 3 + ["1"] * 2 + ["2"] * 2})
        e = own_midpoint(d)
        for _, g in d.assign(e=e).groupby("Player"):
            self.assertLess(g.loc[g["e"], "_Order"].max(), g.loc[~g["e"], "_Order"].min())

    def test_disputed_pitchers(self):
        raw = simulate(2).assign(HomeTeam="H", AwayTeam="A", Level="L", League="CCBL")
        raw["PitcherTeam"] = np.where(raw["Top/Bottom"].eq("Top"), "AAA", "BBB")
        g = raw[raw["GameUID"].eq("game-uid-001")]
        copy = g.copy()
        top = g.index[g["Top/Bottom"].eq("Top")]
        copy.loc[top[10], "Pitcher"] = "Wrong, Name"  # neighbours agree on the real name
        copy.loc[top[0], "Pitcher"] = "Wrong, Name"   # first pitch: nothing before it
        both = pd.concat([raw, copy], ignore_index=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = pipeline.corrected_frame(both, {})
            key, facts = identify_pitchers(both, df)
        at = lambda i: key[df["PitchUID"].eq(raw.loc[i, "PitchUID"])].iloc[0]
        self.assertEqual(at(top[10]), at(top[11]))
        self.assertTrue(pd.isna(at(top[0])))
        self.assertEqual((facts["Eligible pitches flagged for player identity"], facts["Flagged pitches settled by the pitches around them"], facts["Flagged pitches excluded from pitcher results"]), (2, 1, 1))


class WholeRun(unittest.TestCase):
    def test_reuses_saved_results_and_protects_players(self):
        t = Path(tempfile.mkdtemp())
        raw = simulate(24, 5).assign(HomeTeam="H", AwayTeam="A", Level="L", League="CCBL")
        slot = raw["GameUID"].str[-3:].astype(int) % 12
        raw["Pitcher"] = "Hurler, " + raw["Top/Bottom"].str[0] + slot.astype(str) + "x" + (raw["Inning"] // 4).astype(str)
        raw["PitcherTeam"] = raw["Top/Bottom"]
        raw.to_excel(t / "d.xlsx", index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.run(t / "d.xlsx", NOTEBOOK, t / "p1", draws=20)
            before = {p.name: p.stat().st_mtime_ns for p in (t / "p1").rglob("*") if p.is_file()}
            code = V.run(t / "d.xlsx", t / "p1", t / "p2", draws=50, splits=20)
        self.assertEqual(code, 0)
        self.assertEqual(before, {p.name: p.stat().st_mtime_ns for p in (t / "p1").rglob("*") if p.is_file()})  # Phase 1 untouched
        share = t / "p2" / "share"
        text = "".join(p.read_text(encoding="utf-8") for p in share.glob("validation_summary.*"))
        for secret in ("hurler", "game-uid", "pitch-uid", "batterson"):
            self.assertNotIn(secret, text.lower())
        self.assertTrue((share / "location_heatmaps.png").exists() and (share / "reliability_curves.png").exists())
        self.assertIn("Hurler", (t / "p2" / "private" / "pitcher_grades_2026.csv").read_text(encoding="utf-8-sig"))
        self.assertEqual(json.loads((share / "validation_summary.json").read_text(encoding="utf-8"))["Fingerprints"]["Pitch-level models fitted in this run"], 0)
        # results that do not belong to this data are refused
        p = t / "p1" / "private" / "steps" / f"{FORWARD}.pkl"
        old = pd.read_pickle(p)
        old["result"]["y_all"] = old["result"]["y_all"] + .01
        pd.to_pickle(old, p)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(V.run(t / "d.xlsx", t / "p1", t / "p3"), 2)


if __name__ == "__main__":
    unittest.main()
