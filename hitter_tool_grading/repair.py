from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
import shutil
import pandas as pd
from .acquire import acquire_day, atomic_csv, header, official_games, read_projected
from .model import BIP, KEY, file_hash, read_table

FIELDS=KEY+["game_date","game_type","batter","description","launch_speed","launch_speed_angle"]
CLASSES=[1,2,3,4,5,6]

def batted_mask(frame):
    return frame.description.astype("string").str.strip().str.lower().isin(BIP)

def targets(frame):
    return batted_mask(frame) & pd.to_numeric(frame.launch_speed,errors="coerce").between(0,130)

def classified(frame):
    return pd.to_numeric(frame.launch_speed_angle,errors="coerce").isin(CLASSES)

def key_index(frame):
    return pd.MultiIndex.from_frame(frame[KEY].apply(pd.to_numeric,errors="raise"))

def donor_rows(frame):
    d=frame.loc[frame.game_type.eq("R") & targets(frame) & classified(frame),FIELDS].copy()
    d["game_date"]=pd.to_datetime(d.game_date,errors="raise").dt.strftime("%Y-%m-%d")
    for c in KEY+["batter","launch_speed","launch_speed_angle"]:
        d[c]=pd.to_numeric(d[c],errors="raise")
    if d[KEY+["batter"]].isna().any().any():
        raise ValueError("Missing donor pitch or player identifier")
    d["description"]="hit_into_play"
    d=d.drop_duplicates()
    if d.duplicated(KEY).any():
        raise ValueError("Conflicting donor pitch classifications")
    return d

def repair_frame(base,donor):
    x=base.copy()
    d=donor_rows(donor)
    b=x.loc[targets(x),FIELDS].copy()
    b["base_index"]=b.index
    b["game_date"]=pd.to_datetime(b.game_date,errors="raise").dt.strftime("%Y-%m-%d")
    for c in KEY+["batter","launch_speed","launch_speed_angle"]:
        b[c]=pd.to_numeric(b[c],errors="coerce")
    if b[KEY+["batter"]].isna().any().any() or b.duplicated(KEY).any():
        raise ValueError("Invalid or duplicate target identifiers")
    m=b.merge(d,on=KEY,how="left",suffixes=("_base","_donor"),validate="one_to_one")
    found=m.launch_speed_angle_donor.isin(CLASSES)
    identity=(m.batter_base.eq(m.batter_donor) & m.game_date_base.eq(m.game_date_donor))
    velocity=m.launch_speed_base.sub(m.launch_speed_donor).abs().le(.051)
    match=found & identity & velocity
    already=m.launch_speed_angle_base.isin(CLASSES)
    conflict=match & already & m.launch_speed_angle_base.ne(m.launch_speed_angle_donor)
    if conflict.any():
        raise ValueError(f"{int(conflict.sum())} existing classifications conflict with donor")
    fill=match & ~already
    x.loc[m.loc[fill,"base_index"],"launch_speed_angle"]=m.loc[fill,"launch_speed_angle_donor"].to_numpy()
    return x,dict(targets=len(b),donor_key_matches=int(found.sum()),identity_mismatches=int((found & ~identity).sum()),
                  ev_mismatches=int((found & identity & ~velocity).sum()),filled=int(fill.sum()),
                  missing_after=int((targets(x) & ~classified(x)).sum()))

def compare_keys(base,donor):
    a=key_index(base.loc[base[KEY].notna().all(axis=1)])
    b=key_index(donor.loc[donor[KEY].notna().all(axis=1)])
    return dict(base_pitch_keys=len(a.unique()),fresh_pitch_keys=len(b.unique()),
                cached_only_keys=len(a.difference(b)),fresh_only_keys=len(b.difference(a)))

def local_donor(paths):
    chunks=[]
    for p in paths:
        if not set(FIELDS).issubset(header(p)):
            raise ValueError(f"Missing donor columns in {p}")
        chunks.append(donor_rows(read_projected(p,FIELDS)))
    return pd.concat(chunks,ignore_index=True) if chunks else None

def run_repair(root,dest,cache,sources=(),download=False,probe=False):
    if not probe and dest.exists():
        raise FileExistsError(dest)
    if probe and not download:
        raise ValueError("Probe requires --download")
    local=local_donor(sources)
    audits=[]
    prepared={}
    for year in (2025,2026):
        path=root/f"statcast_{year}.csv.gz"
        base=read_table(path)
        base["game_date"]=pd.to_datetime(base.game_date,errors="raise").dt.strftime("%Y-%m-%d")
        if local is not None:
            base,stats=repair_frame(base,local.loc[local.game_date.str.startswith(str(year))])
            audits.append(dict(season=year,source="local",**stats))
        else:
            base["launch_speed_angle"]=pd.to_numeric(base.launch_speed_angle,errors="coerce")
        missing=base.loc[targets(base)&~classified(base)]
        if download and not missing.empty:
            schedule=official_games(year)
            by_date=defaultdict(set)
            for game,day in schedule.items():
                by_date[day].add(game)
            days=sorted(set(missing.game_date))
            if probe:
                days=[str(missing.groupby("game_date").size().idxmax())]
            for day in days:
                if day not in by_date:
                    raise ValueError(f"Date not in official schedule: {day}")
                fresh=acquire_day(day,by_date[day],cache)
                subset=base.loc[base.game_date.eq(day)].copy()
                fixed,stats=repair_frame(subset,fresh)
                stats.update(compare_keys(subset,fresh))
                stats["donor_sha256"]=file_hash(cache/f"statcast_{day}.csv.gz")
                audits.append(dict(season=year,source="savant",date=day,**stats))
                if not stats["filled"] and (targets(subset)&~classified(subset)).any():
                    raise ValueError(f"{day}: no missing classifications recovered; inspect source")
                base.loc[fixed.index,"launch_speed_angle"]=fixed.launch_speed_angle
                print(f"{day}: filled={stats['filled']:,}, remaining={stats['missing_after']:,}, cached-only={stats['cached_only_keys']:,}, fresh-only={stats['fresh_only_keys']:,}",flush=True)
        if probe:
            continue
        prepared[year]=base
        print(f"{year}: classified {int((targets(base)&classified(base)).sum()):,}/{int(targets(base).sum()):,}",flush=True)
    if probe:
        print(json.dumps(audits,indent=2))
        return
    dest.mkdir(parents=True,exist_ok=False)
    files=[root/"statcast_2024.csv.gz",root/"sprint_2025_2026.csv"]
    for f in files:
        if f.exists():
            shutil.copy2(f,dest/f.name)
    for year,frame in prepared.items():
        atomic_csv(frame,dest/f"statcast_{year}.csv.gz")
    pd.DataFrame(audits).to_csv(dest/"barrel_recovery_audit.csv",index=False)
    manifest=dict(status="REPAIRED_INPUTS_REQUIRE_REVIEW",sources={str(p):file_hash(p) for p in sources},
                  originals={str(p):file_hash(p) for p in root.glob("*.csv*")},outputs={p.name:file_hash(p) for p in dest.glob("*.csv*")},
                  years=[dict(year=y,measured_bip=int(targets(d).sum()),classified_bip=int((targets(d)&classified(d)).sum())) for y,d in prepared.items()],
                  notes=["Existing valid classifications preserved; only fill source-verified key, batter, date and exit-velocity matches.",
                         "Fresh-only or cached-only pitch keys require reconciliation; no pitch rows were inserted or deleted.",
                         "Missing classifications remain missing, not non-barrels."])
    (dest/"barrel_recovery_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest["years"],indent=2))
    print(dest)

def main():
    p=ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("data/htg_inputs"))
    p.add_argument("--out",type=Path,default=Path("data/htg_inputs_repaired"))
    p.add_argument("--cache",type=Path,default=Path("data/htg_acquisition_cache/barrel_recovery"))
    p.add_argument("--source",nargs="+",type=Path,default=[])
    p.add_argument("--download",action="store_true")
    p.add_argument("--probe",action="store_true")
    a=p.parse_args()
    if not a.source and not a.download:
        p.error("Provide donor files or --download")
    run_repair(a.input,a.out,a.cache,a.source,a.download,a.probe)

if __name__=="__main__":
    main()
