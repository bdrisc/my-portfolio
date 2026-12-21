import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from hitter_tool_grading.diagnose import diagnostic, source_inventory, MOTION
from hitter_tool_grading.repair import repair_frame, compare_keys, run_repair
from hitter_tool_grading.synthetic import make_fixture

class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw,_=make_fixture(players=8,pitches=150)

    def test_repair_preserves_rows_and_valid_class(self):
        b=self.raw.loc[self.raw.description.eq("hit_into_play")].iloc[:5].copy()
        donor=b.copy()
        donor["launch_speed_angle"]=6
        b["launch_speed_angle"]=np.nan
        b.loc[b.index[0],"launch_speed_angle"]=6
        donor.loc[donor.index[1],"launch_speed"]+=.2
        donor.loc[donor.index[2],"batter"]+=1
        fixed,stats=repair_frame(b,donor)
        self.assertEqual(stats["filled"],2)
        self.assertEqual(stats["identity_mismatches"],1)
        self.assertEqual(stats["ev_mismatches"],1)
        self.assertEqual(stats["missing_after"],2)
        pd.testing.assert_frame_equal(fixed.drop(columns="launch_speed_angle"),b.drop(columns="launch_speed_angle"))
        self.assertEqual(compare_keys(b,donor)["fresh_only_keys"],0)

    def test_conflicting_existing_class(self):
        b=self.raw.loc[self.raw.description.eq("hit_into_play")].iloc[:1].copy()
        b["launch_speed_angle"]=1
        donor=b.assign(launch_speed_angle=6)
        with self.assertRaisesRegex(ValueError,"conflict"):
            repair_frame(b,donor)

    def test_diagnostics_same_sample(self):
        raw=self.raw.copy()
        raw.loc[raw.game_date.str.startswith("2026"),"sz_top"]=3.2
        outputs,audit=diagnostic(raw)
        v=outputs["common_sample_validation"]
        self.assertEqual(len(v),12)
        self.assertTrue(v.groupby(["tool","season"]).n.nunique().eq(1).all())
        self.assertTrue(v.groupby(["tool","season"]).training_rows.nunique().eq(1).all())
        self.assertTrue((v.ece_10_bin>=0).all())
        zones=outputs["geometry_by_season"]
        self.assertLess(zones.loc[zones.season.eq(2026),"zone_top_mean"].iloc[0],zones.loc[zones.season.eq(2024),"zone_top_mean"].iloc[0])

    def test_local_recovery_new_files_and_originals_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"input"
            root.mkdir()
            output=Path(tmp)/"repaired"
            donor=self.raw.loc[self.raw.game_date.str.startswith(("2025","2026"))].copy()
            donor_path=Path(tmp)/"donor.csv"
            donor.to_csv(donor_path,index=False)
            original={}
            for year in (2024,2025,2026):
                path=root/f"statcast_{year}.csv.gz"
                self.raw.loc[self.raw.game_date.str.startswith(str(year))].assign(launch_speed_angle=np.nan).to_csv(path,index=False)
                original[path]=path.read_bytes()
            run_repair(root,output,Path(tmp)/"cache",sources=[donor_path])
            for f,contents in original.items():
                self.assertEqual(f.read_bytes(),contents)
            for year in (2025,2026):
                fixed=pd.read_csv(output/f"statcast_{year}.csv.gz")
                self.assertTrue(fixed.loc[fixed.description.eq("hit_into_play"),"launch_speed_angle"].notna().all())
            self.assertTrue((output/"barrel_recovery_manifest.json").exists())

    def test_source_inventory_checks_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=self.raw.loc[self.raw.game_date.str.startswith("2026")].copy()
            for c in MOTION:
                d[c]=1.0
            d.loc[d.index[0],"ax"]=np.nan
            d["launch_angle"]=np.where(d.description.eq("hit_into_play"),20,np.nan)
            d.to_csv(Path(tmp)/"motion.csv",index=False)
            i=source_inventory(Path(tmp)).iloc[0]
            self.assertEqual(i.complete_motion_rows,len(d)-1)
            self.assertEqual(i.launch_angle_rows,i.batted_ball_rows)
