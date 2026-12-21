import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from hitter_tool_grading.acquire import acquire_day, normalize_frame, normalized_sprint, prepare_inputs, scan
from hitter_tool_grading.synthetic import make_fixture

class AcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw, _ = make_fixture(players=3, pitches=120)
        cls.raw = raw.iloc[:60].copy()
        cls.raw["game_pk"] = 123
        cls.raw["game_date"] = "2024-04-01"
        cls.raw["at_bat_number"] = range(1, len(cls.raw)+1)
        cls.raw["pitch_number"] = 1

    def test_scan_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"statcast.csv"
            self.raw.to_csv(path,index=False)
            result = scan([Path(tmp)], inspect=True)
            self.assertEqual(result["candidates"][0]["status"],"schema_candidate")
            self.assertEqual(result["candidates"][0]["seasons"][0]["games"],1)
        self.assertEqual(len(normalize_frame(pd.concat([self.raw,self.raw]))),len(self.raw))
        altered = self.raw.iloc[:1].copy()
        altered["release_speed"] = 44
        with self.assertRaisesRegex(ValueError,"Conflicting"):
            normalize_frame(pd.concat([self.raw, altered]))

    def test_cache_receipt_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache=Path(tmp)
            actual=acquire_day("2024-04-01",{123},cache,fetch=lambda _:self.raw,delay=0)
            self.assertEqual(len(actual),len(self.raw))
            with patch("hitter_tool_grading.acquire.time.sleep"):
                resumed=acquire_day("2024-04-01",{123},cache,fetch=lambda _:self.fail("unexpected fetch"))
            self.assertEqual(len(resumed),len(actual))
            with open(cache/"statcast_2024-04-01.csv.gz","ab") as f:
                f.write(b"corruption")
            with self.assertRaisesRegex(ValueError,"receipt mismatch"):
                acquire_day("2024-04-01",{123},cache,delay=0)

    def test_missing_game_refetches_entire_date(self):
        second=self.raw.assign(game_pk=456)
        complete=normalize_frame(pd.concat([self.raw,second]))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"source.csv"
            self.raw.iloc[:5].to_csv(path,index=False)
            with patch("hitter_tool_grading.acquire.official_games",return_value={123:"2024-04-01",456:"2024-04-01"}):
                with self.assertRaisesRegex(ValueError,"games missing"):
                    prepare_inputs([path],[2024],root/"output",root/"cache")
                with patch("hitter_tool_grading.acquire.acquire_day",return_value=complete) as fetch:
                    manifest=prepare_inputs([path],[2024],root/"output",root/"cache",download_missing=True)
                    fetch.assert_called_once()
            self.assertEqual(manifest["seasons"][0]["rows"],len(complete))
            self.assertEqual(manifest["seasons"][0]["observed_games"],2)
            self.assertIn("PITCH_COMPLETENESS_REVIEW_REQUIRED",manifest["status"])
            self.assertTrue((root/"output"/"acquisition_manifest.json").exists())

    def test_sprint_mapping_and_no_invention(self):
        data=pd.DataFrame({"player_id":[123],"attempts":[15],"sprint_speed":[27.3]})
        self.assertEqual(normalized_sprint(data,2025).iloc[0].competitive_runs,15)
        with self.assertRaisesRegex(ValueError,"Invalid Sprint"):
            normalized_sprint(data.assign(attempts=2),2025)
        with self.assertRaisesRegex(ValueError,"Unrecognized"):
            normalized_sprint(data.drop(columns="attempts"),2025)

    def test_nonphysical_missing_pitch_key(self):
        sample=self.raw.iloc[:2].copy()
        sample["pitch_number"]=sample.pitch_number.astype(float)
        sample.loc[sample.index[0],"pitch_number"]=float("nan")
        sample.loc[sample.index[0],"description"]="automatic_ball"
        self.assertEqual(len(normalize_frame(sample)),2)
        sample.loc[sample.index[0],"description"]="swinging_strike"
        with self.assertRaisesRegex(ValueError,"Invalid physical pitch key"):
            normalize_frame(sample)
