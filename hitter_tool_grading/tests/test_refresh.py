import tempfile
import unittest
from pathlib import Path

import pandas as pd

from hitter_tool_grading.acquire import acquire_day, normalize_frame
from hitter_tool_grading.refresh import EXTRA, reconciliation
from hitter_tool_grading.synthetic import make_fixture

class RefreshTests(unittest.TestCase):
    def setUp(self):
        raw, _ = make_fixture(players=3, pitches=120)
        self.raw = raw.iloc[:20].copy().assign(game_pk=123, game_date="2024-04-01",
                                              at_bat_number=range(1,21), pitch_number=1)
        for c in EXTRA:
            self.raw[c] = 1.0

    def test_cache_retains_extra_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            a = acquire_day("2024-04-01", {123}, cache, fetch=lambda _:self.raw, delay=0, extra_columns=EXTRA)
            b = acquire_day("2024-04-01", {123}, cache, fetch=lambda _:self.fail("Unexpected fetch"), extra_columns=EXTRA)
            pd.testing.assert_frame_equal(a[EXTRA], b[EXTRA])
        with self.assertRaisesRegex(ValueError, "vx0"):
            normalize_frame(self.raw.drop(columns="vx0"), EXTRA)

    def test_audit_differentiates_fresh_only(self):
        fresh = normalize_frame(self.raw, EXTRA)
        base = fresh.iloc[:-1].copy()
        fresh.loc[fresh.index[-1], "description"] = "automatic_ball"
        fresh.loc[fresh.index[0], "batter"] += 1
        audit = reconciliation(base, fresh)
        self.assertEqual(audit["fresh_only_keys"], 1)
        self.assertEqual(audit["fresh_only_descriptions"], {"automatic_ball":1})
        self.assertEqual(audit["batter_mismatches"], 1)
        self.assertEqual(audit["cached_only_keys"], 0)
        self.assertGreater(audit["physical_rows_with_motion"], 0)

if __name__ == "__main__":
    unittest.main()
