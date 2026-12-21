from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .model import BIP, Config, FEATURES, evaluate_model, fit_classifier, prepare, read_table, file_hash
from .acquire import files_under, header, read_projected

MOTION=["vx0","vy0","vz0","ax","ay","az"]

def frozen_bounds(x, cfg):
    train=x.loc[x.season.le(cfg.train_through) & x.valid_location,["batter","sz_bot","sz_top"]]
    if train.empty:
        raise ValueError("No valid training zones")
    counts=train.groupby("batter").size()
    bounds=train.groupby("batter")[["sz_bot","sz_top"]].median().loc[counts.ge(100)]
    league=train[["sz_bot","sz_top"]].median()
    return bounds, league

def geometry(x, cfg):
    bounds, league=frozen_bounds(x,cfg)
    bot=x.batter.map(bounds.sz_bot).fillna(league.sz_bot)
    top=x.batter.map(bounds.sz_top).fillna(league.sz_top)
    return {"native":(x.sz_bot,x.sz_top),"frozen_batter":(bot,top),
            "frozen_league":(pd.Series(league.sz_bot,index=x.index),pd.Series(league.sz_top,index=x.index))}, x.batter.isin(bounds.index)

def outside(x, bot, top):
    return x.valid_context & (x.plate_x.abs().gt(17/24) | x.plate_z.lt(bot) | x.plate_z.gt(top))

def feature_frame(x, bot, top):
    d=x[["season","game_pk","batter","swing","contact_outcome",*FEATURES]].copy()
    h=(x.plate_z-bot)/(top-bot)
    d["height_norm"]=h
    d["height_sq"]=(h-.5)**2
    d["x_height"]=d.plate_x_signed*h
    return d

def calibration(y, pred):
    bins=np.minimum((pred*10).astype(int),9)
    return sum(np.sum(bins==b)*abs(np.mean(pred[bins==b])-np.mean(y[bins==b])) for b in np.unique(bins))/len(y)

def diagnostic(raw,cfg=Config()):
    x,audit=prepare(raw)
    x=x.loc[x.season.isin([cfg.train_through,cfg.reference_year,cfg.evaluation_year])].copy()
    geos,matched=geometry(x,cfg)
    outs={name:outside(x,*geo) for name,geo in geos.items()}
    zone=[]
    for year,g in x.groupby("season"):
        mask=g.valid_context
        valid=g.loc[mask]
        by=valid.groupby("batter")[["sz_bot","sz_top"]].std()
        zone.append(dict(season=int(year),context_n=len(valid),zone_bottom_mean=valid.sz_bot.mean(),
            zone_top_mean=valid.sz_top.mean(),zone_height_mean=(valid.sz_top-valid.sz_bot).mean(),
            median_within_batter_top_sd=by.sz_top.median(),median_within_batter_bottom_sd=by.sz_bot.median(),
            plate_x_abs_mean=valid.plate_x.abs().mean(),plate_z_mean=valid.plate_z.mean(),
            historical_batter_bounds_fraction=matched.loc[valid.index].mean(),
            **{f"{k}_outside_fraction":v.loc[valid.index].mean() for k,v in outs.items()}))
    membership=[]
    for year,g in x.loc[x.valid_context].groupby("season"):
        a=outs["native"].loc[g.index]
        b=outs["frozen_batter"].loc[g.index]
        for name,mask in [("both_outside",a&b),("native_only",a&~b),("frozen_only",~a&b),("neither",~a&~b)]:
            part=g.loc[mask]
            membership.append(dict(season=int(year),membership=name,n=len(part),swing_rate=part.swing.mean(),
                                   contact_rate=part.loc[part.swing,"contact_outcome"].mean()))
    metrics=[]; strata=[]
    for tool in ("contact","discipline"):
        shared=x.valid_context & (x.swing if tool=="contact" else (outs["native"] & outs["frozen_batter"] & outs["frozen_league"]))
        common=x.loc[shared]
        for name,(bot,top) in geos.items():
            d=feature_frame(common,bot.loc[common.index],top.loc[common.index])
            d["target"]=d.contact_outcome if tool=="contact" else d.swing.astype(int)
            train=d.loc[d.season.eq(cfg.train_through)]
            fitted=fit_classifier(train, True)
            for year,g in d.loc[d.season.isin([cfg.reference_year,cfg.evaluation_year])].groupby("season"):
                y=g.target.to_numpy()
                pred=fitted.predict_proba(g[FEATURES])[:,1]
                base=dict(tool=tool,geometry=name,season=int(year),training_rows=len(train),**evaluate_model(y,pred))
                base.update(signed_bias=float((pred-y).mean()),ece_10_bin=calibration(y,pred))
                metrics.append(base)
                result=g[["pitch_type","stand","p_throws","count"]].copy()
                result["observed"]=y
                result["predicted"]=pred
                result["residual"]=pred-y
                for field in result.columns[:4]:
                    for value,sub in result.groupby(field):
                        if len(sub)>=200:
                            strata.append(dict(tool=tool,geometry=name,season=int(year),field=field,value=str(value),
                                              n=len(sub),observed=sub.observed.mean(),predicted=sub.predicted.mean(),signed_bias=sub.residual.mean()))
    return {"geometry_by_season":pd.DataFrame(zone),"zone_membership":pd.DataFrame(membership),
            "common_sample_validation":pd.DataFrame(metrics),"calibration_strata":pd.DataFrame(strata)},audit

def source_inventory(root):
    rows=[]
    for path in files_under([root]):
        cols=set(header(path))
        required={"game_date","game_type","description"}
        if not required.issubset(cols):
            continue
        extras=[c for c in [*MOTION,"launch_angle","launch_speed_angle"] if c in cols]
        d=read_projected(path,sorted(required)+extras)
        d=d.loc[d.game_type.eq("R")].copy()
        d["season"]=pd.to_datetime(d.game_date,errors="raise").dt.year
        d=d.loc[d.season.isin([2024,2025,2026])]
        for year,g in d.groupby("season"):
            bip=g.description.astype("string").str.strip().str.lower().isin(BIP)
            nums=g[extras].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
            rows.append(dict(path=str(path.resolve()),season=int(year),rows=len(g),
                motion_columns_present=all(c in cols for c in MOTION),
                complete_motion_rows=int(nums[MOTION].notna().all(axis=1).sum()) if all(c in cols for c in MOTION) else 0,
                batted_ball_rows=int(bip.sum()),launch_angle_rows=int((bip & nums.launch_angle.notna()).sum()) if "launch_angle" in cols else 0,
                valid_official_classes=int((bip & nums.launch_speed_angle.isin([1,2,3,4,5,6])).sum()) if "launch_speed_angle" in cols else 0))
    return pd.DataFrame(rows,columns=["path","season","rows","motion_columns_present","complete_motion_rows","batted_ball_rows","launch_angle_rows","valid_official_classes"])

def main():
    p=ArgumentParser()
    p.add_argument("--statcast",type=Path,nargs="+",default=[Path(f"data/htg_inputs/statcast_{y}.csv.gz") for y in (2024,2025,2026)])
    p.add_argument("--out",type=Path,default=None)
    p.add_argument("--source-root",type=Path,default=None)
    a=p.parse_args()
    dest=a.out or Path("hitter_tool_grading_outputs")/datetime.now(timezone.utc).strftime("diagnostic_%Y%m%dT%H%M%S_%fZ")
    if dest.exists():
        raise FileExistsError(dest)
    raw=pd.concat([read_table(path) for path in a.statcast],ignore_index=True)
    tables,audit=diagnostic(raw)
    if a.source_root is not None:
        if not a.source_root.exists():
            raise FileNotFoundError(a.source_root)
        tables["source_inventory"]=source_inventory(a.source_root)
    dest.mkdir(parents=True,exist_ok=False)
    for name,df in tables.items():
        df.to_csv(dest/(name+".csv"),index=False)
    (dest/"manifest.json").write_text(json.dumps(dict(status="DIAGNOSTIC_ONLY_NOT_A_NEW_HOLDOUT",input_hashes={str(f):file_hash(f) for f in a.statcast},
        audit=audit,notes=["All alternatives fit only 2024; common sample per tool across variants. Chase uses the intersection of three out-of-zone definitions.",
        "Frozen historical batter zone bounds use 2024 median with at least 100 observed valid pitches; league training medians for unseen/low-sample batters.",
        "Plate coordinate plane is NOT harmonized; these alternatives diagnose vertical normalization and eligibility, not causal effects or final corrections.",
        "2026 already examined, so future confirmation requires new independent validation."],
        outputs={f.name:file_hash(f) for f in dest.glob("*.csv")}),indent=2),encoding="utf-8")
    print(dest)
    print(tables["geometry_by_season"].to_string(index=False))
    print(tables["common_sample_validation"][["tool","geometry","season","n","brier","auc","signed_bias","ece_10_bin"]].to_string(index=False))
    print(tables["zone_membership"].to_string(index=False))
    if "source_inventory" in tables and not tables["source_inventory"].empty:
        print(tables["source_inventory"].groupby("season")[["rows","complete_motion_rows","batted_ball_rows","launch_angle_rows","valid_official_classes"]].sum().to_string())

if __name__=="__main__":
    main()
