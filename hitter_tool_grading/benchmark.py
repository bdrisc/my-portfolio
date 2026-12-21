from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json
from io import BytesIO
import numpy as np
import pandas as pd

from .model import file_hash, unique_integer

YEARS=(2025,2026)
KEYS=["season","batter"]
POWER=["raw_power","game_power"]
STATS=["plateAppearances","atBats","hits","strikeOuts","baseOnBalls","intentionalWalks","homeRuns","totalBases","stolenBases","caughtStealing"]

def checked(frame,keys=KEYS):
    if frame.duplicated(keys).any():
        raise ValueError(f"Duplicate keys: {keys}")
    return frame

def load_run(run):
    m=json.loads((run/"manifest.json").read_text(encoding="utf-8"))
    if m["config"].get("geometry")!="front_frozen_league" or (m["config"]["reference_year"],m["config"]["evaluation_year"])!=YEARS:
        raise ValueError("Expected primary 2025/2026 experiment")
    for name,sha in m["outputs"].items():
        if file_hash(run/name)!=sha:
            raise ValueError(f"Output checksum mismatch: {name}")
    return pd.read_csv(run/"grades.csv"),pd.read_csv(run/"supporting.csv")

def player_table(grades,support):
    checked(grades,KEYS+["tool"])
    checked(support)
    qualified=grades.loc[grades.grade_available]
    wide=qualified.pivot(index=KEYS,columns="tool",values="skill_value").reset_index()
    if not set(POWER+["contact","discipline","run"]).issubset(wide):
        raise ValueError("Missing qualified tool population")
    data=wide.merge(support,on=KEYS,how="left",validate="one_to_one")
    observed=qualified.loc[qualified.tool.isin(["contact","discipline"])].pivot(index=KEYS,columns="tool",values="observed").rename(columns={"contact":"raw_contact_rate","discipline":"raw_chase_avoidance"}).reset_index()
    data=data.merge(observed,on=KEYS,how="left",validate="one_to_one")
    data["raw_chase_avoidance"]=-data.raw_chase_avoidance
    counts=qualified.loc[qualified.tool.eq("game_power"),KEYS+["n"]].rename(columns={"n":"classified_bip"})
    data=data.merge(counts,on=KEYS,how="left",validate="one_to_one")
    data["barrels_per_recognized_swing"]=data.game_power*data.classified_bip/data.recognized_swings.where(data.recognized_swings.gt(0))
    data["measured_bat_speed"]=data.mean_measured_bat_speed.where(data.bat_speed_n.ge(150))
    data["qualified_xwobacon"]=data.xwobacon.where(data.xwobacon_n.ge(100))
    return data

def corr(a,b):
    return a.corr(b,method="spearman") if len(a)>=3 and a.nunique()>1 and b.nunique()>1 else np.nan

def matched_correlations(data,predictors,targets,source,min_n=30):
    rows=[]
    for year,g in data.groupby("season"):
        for target in targets:
            sub=g.dropna(subset=[*predictors,target])
            for pred in predictors:
                rows.append(dict(season=int(year),source=source,predictor=pred,target=target,n=len(sub),
                                 spearman=corr(sub[pred],sub[target]) if len(sub)>=min_n else np.nan))
    return pd.DataFrame(rows)

def internal_tables(data):
    power=matched_correlations(data,POWER,["measured_bat_speed","qualified_xwobacon","hard_hit_rate"],"same_statcast_inputs")
    overlap=matched_correlations(data,["raw_power"],["game_power"],"same_statcast_inputs")
    cols=POWER+["measured_bat_speed","qualified_xwobacon","hard_hit_rate"]
    a=data.loc[data.season.eq(2025)].set_index("batter")[cols]
    b=data.loc[data.season.eq(2026)].set_index("batter")[cols]
    pairs=a.join(b,lsuffix="_25",rsuffix="_26",how="inner")
    rows=[]
    for target in cols:
        ps=[f"{v}_25" for v in cols]
        sub=pairs.dropna(subset=ps+[target+"_26"])
        for pred in cols:
            rows.append(dict(target=target,predictor=pred,n=len(sub),
                             spearman=corr(sub[pred+"_25"],sub[target+"_26"])))
    access=matched_correlations(data,["game_power","barrels_per_recognized_swing"],["qualified_xwobacon","raw_power"],"same_statcast_inputs")
    access_cols=["game_power","barrels_per_recognized_swing"]
    a=data.loc[data.season.eq(2025)].set_index("batter")[access_cols]
    b=data.loc[data.season.eq(2026)].set_index("batter")[access_cols]
    pair=a.join(b,lsuffix="_25",rsuffix="_26",how="inner").dropna()
    future_access=pd.DataFrame([dict(predictor=p,target=t,n=len(pair),spearman=corr(pair[p+"_25"],pair[t+"_26"]))
                                for p in access_cols for t in access_cols])
    return dict(power_construct=pd.concat([power,overlap],ignore_index=True),power_future=pd.DataFrame(rows),
                impact_access=access,impact_access_future=future_access)

def shrinkage(grades):
    rows=[]
    for tool in ("contact","discipline"):
        d=grades.loc[grades.grade_available & grades.tool.eq(tool)]
        a=d.loc[d.season.eq(2025)].set_index("batter")
        b=d.loc[d.season.eq(2026)].set_index("batter")
        p=a[["n","raw_value","observed"]].join(b[["raw_value","observed"]],lsuffix="_25",rsuffix="_26").dropna()
        sign=1 if tool=="contact" else -1
        for name,y in [("later_adjusted_residual",p.raw_value_26),("later_observed_rate",sign*p.observed_26)]:
            for prior in (0,50,100,200,400):
                pred=p.raw_value_25*p.n/(p.n+prior)
                rows.append(dict(tool=tool,target=name,prior=prior,n=len(p),spearman=corr(pred,y)))
    return pd.DataFrame(rows)

def hitting_rows(payload,year):
    blocks=payload["stats"]
    if len(blocks)!=1:
        raise ValueError("Expected one hitting stats block")
    block=blocks[0]
    splits=block["splits"]
    if not splits or len(splits)!=int(block.get("totalSplits",-1)):
        raise ValueError("Incomplete season hitting result")
    rows=[]
    for item in splits:
        if int(item["season"])!=year or item.get("gameType","R")!="R":
            raise ValueError("Unexpected hitting season or game type")
        stat=item["stat"]
        rows.append(dict(season=year,batter=item["player"]["id"],player_name=item["player"]["fullName"],
                         **{k:stat[k] for k in STATS}))
    d=checked(pd.DataFrame(rows))
    d["batter"]=unique_integer(d.batter,"batter")
    for k in STATS:
        d[k]=pd.to_numeric(d[k],errors="raise")
        if not (d[k].ge(0)&d[k].mod(1).eq(0)&np.isfinite(d[k])).all():
            raise ValueError(f"Invalid count {k}")
    if (d.intentionalWalks.gt(d.baseOnBalls)|d.hits.gt(d.atBats)|d.homeRuns.gt(d.hits)|d.atBats.gt(d.plateAppearances)).any():
        raise ValueError("Invalid hitting count relationship")
    pa=d.plateAppearances.where(d.plateAppearances.ge(150))
    ab=d.atBats.where(d.atBats.gt(0)&pa.notna())
    d["k_avoidance"]=-d.strikeOuts/pa
    d["unintentional_bb_rate"]=(d.baseOnBalls-d.intentionalWalks)/pa
    d["avg"]=d.hits/ab
    d["iso"]=(d.totalBases-d.hits)/ab
    d["hr_per_pa"]=d.homeRuns/pa
    d["sb_per_pa"]=d.stolenBases/pa
    return d

def download_hitting(year,dest):
    url="https://statsapi.mlb.com/api/v1/stats?"+urlencode(dict(stats="season",group="hitting",season=year,
        sportIds=1,gameType="R",playerPool="ALL",limit=5000))
    with urlopen(Request(url,headers={"User-Agent":"HTG research"}),timeout=90) as response:
        payload=json.loads(response.read())
    d=hitting_rows(payload,year)
    (dest/f"mlb_hitting_{year}.json").write_text(json.dumps(payload),encoding="utf-8")
    return d

def savant_rows(raw,year):
    cols=["player_id","attempts","barrels","brl_percent","ev95percent","avg_hit_speed","max_hit_speed"]
    d=raw[cols].copy().rename(columns={"player_id":"batter","attempts":"savant_bbe"})
    d["batter"]=unique_integer(d.batter,"batter")
    d["season"]=year
    for c in cols[1:]:
        c="savant_bbe" if c=="attempts" else c
        d[c]=pd.to_numeric(d[c],errors="raise")
    if not d.savant_bbe.ge(100).all() or not d.brl_percent.between(0,100).all() or not d.ev95percent.between(0,100).all():
        raise ValueError("Invalid Savant qualified leaderboard values")
    d["official_barrel_rate"]=d.brl_percent/100
    d["official_hard_hit_rate"]=d.ev95percent/100
    return checked(d)

def download_savant(year,dest):
    from pybaseball import statcast_batter_exitvelo_barrels
    raw=statcast_batter_exitvelo_barrels(year,100)
    d=savant_rows(raw,year)
    raw.to_csv(dest/f"savant_ev_{year}.csv",index=False)
    return d

def bat_tracking_rows(raw,year):
    d=raw[["id","swings_competitive","avg_bat_speed"]].rename(columns={"id":"batter","avg_bat_speed":"official_bat_speed"}).copy()
    d["batter"]=unique_integer(d.batter,"batter")
    d["season"]=year
    for c in ["swings_competitive","official_bat_speed"]:
        d[c]=pd.to_numeric(d[c],errors="raise")
    available=d.official_bat_speed.notna()
    if not d.loc[available,"official_bat_speed"].between(10,100).all():
        raise ValueError("Invalid official bat speed")
    if not (d.swings_competitive.ge(0)&d.swings_competitive.mod(1).eq(0)).all():
        raise ValueError("Invalid competitive swing count")
    d["official_bat_speed"]=d.official_bat_speed.where(d.swings_competitive.ge(150))
    return checked(d)

def download_bat_tracking(year,dest):
    url="https://baseballsavant.mlb.com/leaderboard/bat-tracking?"+urlencode(dict(type="batter",year=year,seasonStart=year,seasonEnd=year,gameType="R",minSwings=150,csv="true"))
    with urlopen(Request(url,headers={"User-Agent":"Mozilla/5.0"}),timeout=90) as response:
        content=response.read()
    (dest/f"savant_bat_tracking_{year}.csv").write_bytes(content)
    return bat_tracking_rows(pd.read_csv(BytesIO(content)),year)

def external_tables(data,hitting,savant,bat_tracking=None):
    joint=data.merge(hitting,on=KEYS,how="left",validate="one_to_one").merge(savant,on=KEYS,how="left",validate="one_to_one")
    if bat_tracking is not None:
        joint=joint.merge(bat_tracking,on=KEYS,how="left",validate="one_to_one")
    else:
        joint["official_bat_speed"]=np.nan
    for col in ["barrels","plateAppearances","savant_bbe","official_barrel_rate","official_hard_hit_rate"]:
        joint[col]=pd.to_numeric(joint[col],errors="raise")
    joint["official_barrels_per_pa"]=joint.barrels/joint.plateAppearances.where(joint.plateAppearances.ge(150))
    comparisons=[]
    for pred,targets in [(["contact","raw_contact_rate"],["k_avoidance","avg"]),(["discipline","raw_chase_avoidance"],["unintentional_bb_rate","k_avoidance"]),
                         (POWER,["iso","hr_per_pa","official_bat_speed","official_barrels_per_pa","avg_hit_speed","max_hit_speed","official_hard_hit_rate","official_barrel_rate"]),
                         (["game_power","barrels_per_recognized_swing"],["hr_per_pa","iso","official_barrels_per_pa"]),
                         (["run"],["sb_per_pa"])]:
        comparisons.append(matched_correlations(joint,pred,targets,"external_aggregate_not_independent_scouting"))
    joint["barrel_rate_delta"]=joint.game_power-joint.official_barrel_rate
    joint["hard_hit_rate_delta"]=joint.hard_hit_rate-joint.official_hard_hit_rate
    joint["bbe_count_delta"]=joint.tracked_bip-joint.savant_bbe
    coverage=[]
    for year,d in joint.groupby("season"):
        for tool in ["contact","discipline",*POWER,"run"]:
            g=d.loc[d[tool].notna()]
            coverage.append(dict(season=int(year),tool=tool,qualified=len(g),mlb_matched=int(g.plateAppearances.notna().sum()),
                                 savant_matched=int(g.savant_bbe.notna().sum()),
                                 bat_speed_matched=int(g.official_bat_speed.notna().sum())))
    return dict(external_correlations=pd.concat(comparisons,ignore_index=True),benchmark_players=joint,
                benchmark_coverage=pd.DataFrame(coverage))

def main():
    p=ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--download",action="store_true")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    g,s=load_run(a.run)
    d=player_table(g,s)
    tables=internal_tables(d)
    tables["shrinkage"]=shrinkage(g)
    dest=a.out or Path("hitter_tool_grading_outputs")/datetime.now(timezone.utc).strftime("benchmark_%Y%m%dT%H%M%S_%fZ")
    dest.mkdir(parents=True,exist_ok=False)
    errors=[]
    if a.download:
        providers=[
            ("MLB hitting",download_hitting,KEYS+["player_name",*STATS,"k_avoidance","unintentional_bb_rate","avg","iso","hr_per_pa","sb_per_pa"]),
            ("Savant exit velocity",download_savant,KEYS+["savant_bbe","barrels","brl_percent","ev95percent","avg_hit_speed","max_hit_speed","official_barrel_rate","official_hard_hit_rate"]),
            ("Savant bat tracking",download_bat_tracking,KEYS+["swings_competitive","official_bat_speed"])]
        acquired=[]
        for label,download,columns in providers:
            frames=[]
            for y in YEARS:
                try:
                    frames.append(download(y,dest))
                except Exception as exc:
                    errors.append(f"{label} {y} unavailable: {exc}")
            acquired.append(pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=columns).astype({"season":"int64","batter":"int64"}))
        tables.update(external_tables(d,*acquired))
    for name,t in tables.items():
        t.to_csv(dest/f"{name}.csv",index=False)
    manifest=dict(status="EXPLORATORY_NOT_INDEPENDENT_HOLDOUT",external_download=a.download,external_errors=errors,
                  experiment_manifest_sha256=file_hash(a.run/"manifest.json"),
                  notes=["Matched qualified cohorts per target. Internal bat speed is mean of measured swings, not official competitive-swing speed.",
                         "MLB traditional hitting outcomes are indirect constructs; Savant leaderboard is same-source reconciliation, not independent scouting.",
                         "All prior grid values are exploratory; do not select a production prior from 2026."],
                  outputs={f.name:file_hash(f) for f in dest.iterdir() if f.is_file()})
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(dest)
    for error in errors:
        print(error)
    for name in ["power_construct","impact_access_future","shrinkage","benchmark_coverage","external_correlations"]:
        if name in tables:
            print(tables[name].to_string(index=False))

if __name__=="__main__":
    main()
