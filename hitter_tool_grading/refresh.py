from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd

from .acquire import acquire_day, atomic_csv, normalize_frame, official_games
from .diagnose import MOTION
from .model import KEY, NORMAL, file_hash, read_table
from .repair import classified, targets

EXTRA = MOTION + ["launch_angle"]

def descriptions(frame):
    return {str(k): int(v) for k, v in frame.description.fillna("<missing>").value_counts().items()}

def reconciliation(base, fresh):
    def keyed(x):
        return x.loc[x[KEY].notna().all(axis=1)].set_index(KEY, verify_integrity=True)
    a, b = keyed(base), keyed(fresh)
    common = a.index.intersection(b.index)
    old_only = a.loc[a.index.difference(b.index)]
    new_only = b.loc[b.index.difference(a.index)]
    x, y = a.loc[common], b.loc[common]
    ev_old = pd.to_numeric(x.launch_speed, errors="coerce")
    ev_new = pd.to_numeric(y.launch_speed, errors="coerce")
    physical = fresh.description.astype("string").str.strip().str.lower().isin(NORMAL)
    motion = fresh[MOTION].apply(pd.to_numeric, errors="coerce")
    valid_motion = np.isfinite(motion).all(axis=1)
    bip = targets(fresh)
    return dict(base_rows=len(base), fresh_rows=len(fresh), common_keys=len(common),
                cached_only_keys=len(old_only), fresh_only_keys=len(new_only),
                cached_only_descriptions=descriptions(old_only), fresh_only_descriptions=descriptions(new_only),
                cached_unkeyed_rows=len(base)-len(a), fresh_unkeyed_rows=len(fresh)-len(b),
                batter_mismatches=int(x.batter.ne(y.batter).fillna(True).sum()),
                description_mismatches=int(x.description.fillna("").ne(y.description.fillna("")).sum()),
                ev_mismatches=int(ev_old.sub(ev_new).abs().gt(.051).sum()),
                physical_rows=int(physical.sum()), physical_rows_with_motion=int((physical & valid_motion).sum()),
                measured_bip=int(bip.sum()), classified_bip=int((bip & classified(fresh)).sum()),
                measured_bip_with_angle=int((bip & pd.to_numeric(fresh.launch_angle, errors="coerce").notna()).sum()))

def run_refresh(root, dest, cache, probe=False):
    if not probe and dest.exists():
        raise FileExistsError(dest)
    originals = {p.name: file_hash(p) for p in root.glob("*.csv*")}
    for name in ("statcast_2024.csv.gz", "statcast_2025.csv.gz", "statcast_2026.csv.gz", "sprint_2025_2026.csv"):
        if name not in originals:
            raise FileNotFoundError(root/name)
    all_audits, seasons, prepared = [], [], {}
    for year in (2025, 2026):
        base = normalize_frame(read_table(root/f"statcast_{year}.csv.gz"))
        schedule = official_games(year)
        if set(base.game_pk) != set(schedule):
            raise ValueError(f"{year}: original game coverage changed")
        by_date = defaultdict(set)
        for game, day in schedule.items():
            by_date[day].add(game)
        dates = sorted(by_date) if not probe else [{2025:"2025-07-02", 2026:"2026-08-29"}[year]]
        chunks = []
        for day in dates:
            fresh = acquire_day(day, by_date[day], cache, extra_columns=EXTRA)
            prior = base.loc[base.game_date.eq(day)]
            audit = dict(season=year, date=day, **reconciliation(prior, fresh),
                         sha256=file_hash(cache/f"statcast_{day}.csv.gz"))
            all_audits.append(audit)
            if audit["physical_rows_with_motion"] == 0 or audit["classified_bip"] == 0:
                raise ValueError(f"{day}: no usable motion or classifications; inspect daily source")
            print(f"{day}: rows={audit['fresh_rows']:,}, fresh-only={audit['fresh_only_keys']:,}, cached-only={audit['cached_only_keys']:,}, class={audit['classified_bip']:,}/{audit['measured_bip']:,}, motion={audit['physical_rows_with_motion']:,}/{audit['physical_rows']:,}", flush=True)
            if not probe:
                chunks.append(fresh)
        if probe:
            continue
        season = normalize_frame(pd.concat(chunks, ignore_index=True), EXTRA)
        if set(season.game_pk) != set(schedule):
            raise ValueError(f"{year}: refreshed game coverage mismatch")
        seasons.append(dict(season=year, games=len(schedule), **reconciliation(base, season)))
        prepared[year] = season
    if probe:
        print(json.dumps(all_audits, indent=2))
        return all_audits
    if any(file_hash(root/name) != sha for name, sha in originals.items()):
        raise ValueError("Original inputs changed during refresh")
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("statcast_2024.csv.gz", "sprint_2025_2026.csv"):
        shutil.copy2(root/name, dest/name)
    for year, season in prepared.items():
        atomic_csv(season, dest/f"statcast_{year}.csv.gz")
    (dest/"refresh_daily_audit.json").write_text(json.dumps(all_audits, indent=2), encoding="utf-8")
    manifest = dict(status="REFRESHED_GAME_ID_COVERAGE_PASS_PITCH_RECONCILIATION_REVIEW_REQUIRED",
                    original_hashes=originals, outputs={p.name:file_hash(p) for p in dest.glob("*")},
                    seasons=seasons, notes=["2024 and sprint inputs copied unchanged.",
                    "2025 and 2026 independently refreshed from Savant; new and missing keys reported, not silently merged.",
                    "Trajectory fields retained for research; no coordinate transformations applied.",
                    "Game ID coverage is not independent certification of pitch completeness."])
    (dest/"refresh_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest

def main():
    p = ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("data/htg_inputs"))
    p.add_argument("--out", type=Path, default=Path("data/htg_inputs_refreshed"))
    p.add_argument("--cache", type=Path, default=Path("data/htg_acquisition_cache/geometry_refresh"))
    p.add_argument("--probe", action="store_true")
    a = p.parse_args()
    run_refresh(a.input, a.out, a.cache, a.probe)

if __name__ == "__main__":
    main()
