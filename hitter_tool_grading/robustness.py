from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .model import Config, BIP, eligible, evaluate_model, file_hash, prepare, read_table
from .diagnose import frozen_bounds, calibration
from .experiment import fixed_geometry
from .plane import aligned_coordinates
from .refine import histogram, logistic

def load_inputs(root):
    m=json.loads((root/"refresh_manifest.json").read_text(encoding="utf-8"))
    for name,sha in m["outputs"].items():
        if file_hash(root/name)!=sha:
            raise ValueError(f"Input checksum mismatch: {name}")
    return pd.concat([read_table(root/f"statcast_{y}.csv.gz") for y in (2024,2025,2026)],ignore_index=True)

def harmonize(raw):
    x,_=prepare(raw)
    _,league=frozen_bounds(x,Config())
    aligned,_=aligned_coordinates(raw,x,Config())
    return fixed_geometry(aligned,league)

def batted_ball_audit(raw):
    x=raw.loc[raw.game_type.eq("R") & raw.description.isin(BIP)].copy()
    x["season"]=pd.to_datetime(x.game_date).dt.year
    x["text_available"]=x.des.notna() if "des" in x else False
    x["text_bunt"]=x.des.astype("string").str.contains(r"\bbunts?\b|\bbunting\b",case=False,regex=True,na=False) if "des" in x else False
    ev=pd.to_numeric(x.launch_speed,errors="coerce")
    cls=pd.to_numeric(x.launch_speed_angle,errors="coerce")
    x["measured"]=ev.between(0,130)
    x["classified"]=x.measured & cls.isin([1,2,3,4,5,6])
    x["barrel"]=x.classified & cls.eq(6)
    x["hard_hit_all"]=x.measured & ev.ge(95)
    x["nonbunt_hard_hit"]=~x.text_bunt & x.hard_hit_all
    x["nonbunt_measured"]=~x.text_bunt & x.measured
    x["nonbunt_classified"]=~x.text_bunt & x.classified
    x["nonbunt_barrels"]=~x.text_bunt & x.barrel
    x["unmeasured_nonbunt"]=~x.text_bunt & ~x.measured
    return x.groupby(["season","batter"],as_index=False).agg(
        all_bip=("description","size"),text_available=("text_available","sum"),text_bunts=("text_bunt","sum"),
        measured_all=("measured","sum"),classified_all=("classified","sum"),barrels_all=("barrel","sum"),
        nonbunt_measured=("nonbunt_measured","sum"),nonbunt_classified=("nonbunt_classified","sum"),
        nonbunt_barrels=("nonbunt_barrels","sum"),hard_hit_all=("hard_hit_all","sum"),nonbunt_hard_hit=("nonbunt_hard_hit","sum"),unmeasured_nonbunt=("unmeasured_nonbunt","sum"))

def denominator_check(raw_audit,benchmark):
    x=benchmark.merge(raw_audit,on=["season","batter"],how="left",validate="one_to_one")
    x=x.loc[x.savant_bbe.notna()].copy()
    rows=[]
    for y,g in x.groupby("season"):
        for field in ["all_bip","measured_all","classified_all","nonbunt_measured","nonbunt_classified"]:
            delta=g[field]-g.savant_bbe
            rows.append(dict(season=int(y),candidate_denominator=field,n=int(delta.notna().sum()),exact=int(delta.eq(0).sum()),
                             bias=delta.mean(),mae=delta.abs().mean(),max_abs=delta.abs().max()))
    return x,pd.DataFrame(rows)

def strata(group):
    h=group.height_norm
    margin=np.maximum(group.plate_x.abs()-17/24,np.maximum(-h,h-1)*(group.sz_top-group.sz_bot))
    return pd.DataFrame(dict(pitch_type=group.pitch_type, count=group["count"],
        matchup=group.stand.astype(str)+"/"+group.p_throws.astype(str),
        month=group.date.dt.month.astype(str),
        location=pd.cut(margin,[-np.inf,-.15,0,.15,.5,np.inf],labels=["inside_core","inside_edge","outside_edge","outside_near","outside_far"]),
        velocity=pd.cut(group.release_speed,[-np.inf,85,90,95,100,np.inf],labels=["under85","85-90","90-95","95-100","100plus"])),index=group.index)

def subgroup_audit(frame,min_rows=200):
    rows=[]; bins=[]
    for tool in ("contact","discipline"):
        d=eligible(frame,tool)
        train=d.loc[d.season.eq(2024)]
        models={"logistic":logistic(train),"histogram":histogram(train)}
        for y,g in d.loc[d.season.isin([2025,2026])].groupby("season"):
            fields=strata(g)
            y_true=g.target.to_numpy()
            for model,predict in models.items():
                p=predict(g)
                groups=fields.assign(target=y_true,pred=p)
                for field in fields:
                    for label,z in groups.groupby(field,observed=True):
                        if len(z)<min_rows:
                            continue
                        outcome=z.target.to_numpy(); pred=z.pred.to_numpy()
                        rows.append(dict(tool=tool,season=int(y),model=model,field=field,level=str(label),
                            **evaluate_model(outcome,pred),bias=(pred-outcome).mean(),ece=calibration(outcome,pred)))
                for label,z in groups.assign(bin=np.minimum((p*10).astype(int),9)).groupby("bin"):
                    bins.append(dict(tool=tool,season=int(y),model=model,bin=int(label),n=len(z),observed=z.target.mean(),predicted=z.pred.mean()))
    detail=pd.DataFrame(rows)
    keys=["tool","season","field","level"]
    a=detail.loc[detail.model.eq("logistic")].set_index(keys)
    b=detail.loc[detail.model.eq("histogram")].set_index(keys)
    paired=a[["n","brier","log_loss","bias","ece"]].join(b[["n","brier","log_loss","bias","ece"]],lsuffix="_logistic",rsuffix="_histogram")
    if not paired.n_logistic.eq(paired.n_histogram).all():
        raise ValueError("Mismatched subgroup sample")
    for c in ["brier","log_loss","ece"]:
        paired[c+"_gain"]=paired[c+"_logistic"]-paired[c+"_histogram"]
    paired["abs_bias_change"]=paired.bias_histogram.abs()-paired.bias_logistic.abs()
    return detail,paired.reset_index(),pd.DataFrame(bins)

def main():
    p=ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("data/htg_inputs_refreshed"))
    p.add_argument("--benchmark",type=Path,required=True)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    from .review import verified_table
    b=verified_table(a.benchmark,"benchmark_players.csv")
    raw=load_inputs(a.input)
    audit=batted_ball_audit(raw)
    detail,summary=denominator_check(audit,b)
    frame=harmonize(raw)
    del raw
    sub,paired,bins=subgroup_audit(frame)
    dest=a.out or Path("hitter_tool_grading_outputs")/datetime.now(timezone.utc).strftime("robustness_%Y%m%dT%H%M%S_%fZ")
    dest.mkdir(parents=True,exist_ok=False)
    for name,t in dict(denominator_players=detail,denominator_summary=summary,subgroup_metrics=sub,
                       subgroup_comparison=paired,probability_bins=bins).items():
        t.to_csv(dest/f"{name}.csv",index=False)
    (dest/"manifest.json").write_text(json.dumps(dict(status="EXPLORATORY_NOT_INDEPENDENT_HOLDOUT",
        refresh_manifest_sha256=file_hash(a.input/"refresh_manifest.json"),
        benchmark_manifest_sha256=file_hash(a.benchmark/"manifest.json"),
        notes=["Fixed 2024 models and common eligible pitches. Subgroups overlap; descriptive only, no multiplicity-adjusted inference.",
               "Denominator candidates are diagnostic, not automatic changes to grade definitions."],
        outputs={f.name:file_hash(f) for f in dest.glob("*.csv")}),indent=2),encoding="utf-8")
    print(dest)
    print(summary.to_string(index=False))
    print(paired.groupby(["tool","season","field"]).agg(groups=("level","size"),negative_brier_groups=("brier_gain",lambda x:int(x.lt(0).sum())),max_bias_increase=("abs_bias_change","max")).to_string())

if __name__=="__main__":
    main()
