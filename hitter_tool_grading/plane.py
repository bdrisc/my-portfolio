from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .diagnose import MOTION, calibration, feature_frame, frozen_bounds, outside
from .model import Config, FEATURES, KEY, evaluate_model, file_hash, fit_classifier, prepare, read_table

FRONT = 17/12
MIDDLE = 8.5/12

def travel_time(vy, ay, plane):
    distance = plane - 50
    discriminant = vy**2 + 2*ay*distance
    with np.errstate(invalid="ignore", divide="ignore"):
        t = 2*distance/(vy-np.sqrt(discriminant))
    return t.where(vy.lt(0) & discriminant.gt(0) & t.between(.2,1.5))

def displacement(motion, source=MIDDLE, destination=FRONT):
    m = motion[MOTION].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf],np.nan)
    a = travel_time(m.vy0,m.ay,source)
    b = travel_time(m.vy0,m.ay,destination)
    dt = b-a
    dt2 = (b+a)*dt
    dx = m.vx0*dt+.5*m.ax*dt2
    dz = m.vz0*dt+.5*m.az*dt2
    valid = m.notna().all(axis=1) & a.notna() & b.notna() & dx.abs().le(.5) & dz.abs().le(.5)
    return pd.DataFrame(dict(dx=dx.where(valid),dz=dz.where(valid),dt=dt.where(valid),valid=valid))

def aligned_coordinates(raw, x, cfg):
    recent = raw.loc[pd.to_datetime(raw.game_date).dt.year.eq(cfg.evaluation_year) & raw.game_type.eq("R"),KEY+MOTION].copy()
    recent = recent.dropna(subset=KEY).drop_duplicates()
    if recent.duplicated(KEY).any():
        raise ValueError("Conflicting trajectory keys")
    recent = recent.set_index(KEY)
    recent = recent.reindex(pd.MultiIndex.from_frame(x[KEY]))
    recent.index=x.index
    d=displacement(recent)
    changed=x.season.eq(cfg.evaluation_year)
    out=x.copy()
    out.loc[changed,"plate_x"]=x.plate_x+d.dx
    out.loc[changed,"plate_z"]=x.plate_z+d.dz
    out["plate_x_signed"]=out.plate_x*np.where(out.stand.eq("L"),-1,1)
    out["abs_x"]=out.plate_x_signed.abs()
    out["x_sq"]=out.plate_x_signed**2
    valid=(~changed | d.valid) & out.plate_x.abs().le(3) & out.plate_z.between(-1,7)
    out["valid_context"]=x.valid_context & valid
    return out,d

def plane_diagnostic(raw,cfg=Config()):
    if (cfg.train_through,cfg.reference_year,cfg.evaluation_year)!=(2024,2025,2026):
        raise ValueError("This diagnostic assumes the documented 2026 measurement-plane change")
    x,audit=prepare(raw)
    x=x.loc[x.season.isin([2024,2025,2026])].copy()
    aligned,delta=aligned_coordinates(raw,x,cfg)
    _,league=frozen_bounds(x,cfg)
    bot=pd.Series(league.sz_bot,index=x.index)
    top=pd.Series(league.sz_top,index=x.index)
    variants={"native":(x,x.sz_bot,x.sz_top),"frozen_league":(x,bot,top),
              "front_frozen_league":(aligned,bot,top)}
    outs={k:outside(frame,b,t) for k,(frame,b,t) in variants.items()}
    common=x.valid_context & aligned.valid_context
    geom=[]
    for year,g in x.groupby("season"):
        mask=common.loc[g.index]
        d=delta.loc[g.index]
        corrected=d.loc[mask & d.valid]
        entry=dict(season=int(year),native_context=int(g.valid_context.sum()),common_context=int(mask.sum()),
                   excluded_by_alignment=int(g.valid_context.sum()-mask.sum()),
                   motion_valid_context=int((g.valid_context & d.valid).sum()) if year==2026 else None,
                   **{f"{k}_outside_fraction":v.loc[g.index][mask].mean() for k,v in outs.items()})
        for field in ("dx","dz","dt"):
            for label,q in (("p01",.01),("median",.5),("p99",.99)):
                entry[f"{field}_{label}"]=corrected[field].quantile(q) if year==2026 else None
        entry["frozen_membership_changes"]=int((mask & (outs["frozen_league"].loc[g.index]!=outs["front_frozen_league"].loc[g.index])).sum())
        geom.append(entry)
    metrics=[]; strata=[]
    for tool in ("contact","discipline"):
        shared=common & (x.swing if tool=="contact" else (outs["native"] & outs["frozen_league"] & outs["front_frozen_league"]))
        for name,(frame,b,t) in variants.items():
            p=frame.loc[shared]
            d=feature_frame(p,b.loc[p.index],t.loc[p.index])
            d["target"]=d.contact_outcome if tool=="contact" else d.swing.astype(int)
            fitted=fit_classifier(d.loc[d.season.eq(2024)],True)
            for year,g in d.loc[d.season.isin([2025,2026])].groupby("season"):
                y=g.target.to_numpy()
                pred=fitted.predict_proba(g[FEATURES])[:,1]
                metrics.append(dict(tool=tool,geometry=name,season=int(year),training_rows=int(d.season.eq(2024).sum()),
                    **evaluate_model(y,pred),signed_bias=float((pred-y).mean()),ece_10_bin=calibration(y,pred)))
                result=g[["pitch_type","stand","p_throws","count"]].copy()
                result["observed"]=y
                result["predicted"]=pred
                for field in ("pitch_type","stand","p_throws","count"):
                    for value,sub in result.groupby(field):
                        if len(sub)>=200:
                            strata.append(dict(tool=tool,geometry=name,season=int(year),field=field,value=str(value),n=len(sub),
                                observed=sub.observed.mean(),predicted=sub.predicted.mean(),signed_bias=(sub.predicted-sub.observed).mean()))
    return {"plane_geometry":pd.DataFrame(geom),"plane_validation":pd.DataFrame(metrics),
            "plane_strata":pd.DataFrame(strata)},audit

def changed_records(old,fresh):
    cols=KEY+["game_date","batter","description","launch_speed"]
    merged=old[cols].merge(fresh[cols],on=KEY,suffixes=("_old","_fresh"),validate="one_to_one")
    changed=(merged.batter_old.ne(merged.batter_fresh) |
             merged.description_old.fillna("").ne(merged.description_fresh.fillna("")) |
             pd.to_numeric(merged.launch_speed_old,errors="coerce").sub(pd.to_numeric(merged.launch_speed_fresh,errors="coerce")).abs().gt(.051))
    return merged.loc[changed]

def main():
    p=ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("data/htg_inputs_refreshed"))
    p.add_argument("--original",type=Path,default=Path("data/htg_inputs"))
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    dest=a.out or Path("hitter_tool_grading_outputs")/datetime.now(timezone.utc).strftime("plane_%Y%m%dT%H%M%S_%fZ")
    if dest.exists():
        raise FileExistsError(dest)
    manifest=json.loads((a.input/"refresh_manifest.json").read_text(encoding="utf-8"))
    for folder,hashes in ((a.input,manifest["outputs"]),(a.original,manifest["original_hashes"])):
        for name,sha in hashes.items():
            if file_hash(folder/name)!=sha:
                raise ValueError(f"Input checksum mismatch: {folder/name}")
    frames=[]; changes=[]
    for year in (2024,2025,2026):
        name=f"statcast_{year}.csv.gz"
        fresh=read_table(a.input/name)
        frames.append(fresh)
        if year!=2024:
            changes.append(changed_records(read_table(a.original/name),fresh))
    raw=pd.concat(frames,ignore_index=True)
    del frames
    tables,audit=plane_diagnostic(raw)
    tables["changed_records"]=pd.concat(changes,ignore_index=True)
    dest.mkdir(parents=True,exist_ok=False)
    for name,table in tables.items():
        table.to_csv(dest/f"{name}.csv",index=False)
    (dest/"manifest.json").write_text(json.dumps(dict(status="EXPLORATORY_PLANE_DIAGNOSTIC_NOT_VALIDATED_CORRECTION",
        input_hashes=manifest["outputs"],original_hashes=manifest["original_hashes"],audit=audit,
        front_plane_ft=FRONT,mid_plane_ft=MIDDLE,reference_y_ft=50,
        notes=["2026 only: constant-acceleration displacement from middle to front; not an independently verified location.",
               "2024 and 2025 coordinates unchanged. All variants use identical eligible rows per tool and the same 2024 training population.",
               "Frozen geometry uses 2024 league medians. No production inputs or model grades changed.",
               "Chase comparison uses intersection of all outside definitions; changed eligibility also reported.",
               "No independent untouched 2026 holdout remains."],
        outputs={f.name:file_hash(f) for f in dest.glob("*.csv")}),indent=2),encoding="utf-8")
    print(dest)
    print(tables["plane_geometry"].to_string(index=False))
    print(tables["plane_validation"].to_string(index=False))
    print(tables["changed_records"].to_string(index=False))

if __name__=="__main__":
    main()
