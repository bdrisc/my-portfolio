from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .model import file_hash

def verified_table(folder,name):
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    path=folder/name
    if file_hash(path)!=manifest["outputs"][name]:
        raise ValueError(f"Checksum mismatch: {path}")
    return pd.read_csv(path)

def reconcile_players(b):
    if b.duplicated(["season","batter"]).any():
        raise ValueError("Duplicate benchmark player keys")
    d=b.copy()
    count=d.game_power*d.classified_bip
    if not np.allclose(count.dropna(),count.dropna().round(),atol=1e-6,rtol=0):
        raise ValueError("Noninteger reconstructed barrel count")
    d["internal_barrels"]=count.round()
    d["barrel_count_delta"]=d.internal_barrels-d.barrels
    d["barrel_rate_common_denominator_delta"]=d.internal_barrels/d.savant_bbe-d.barrels/d.savant_bbe
    d["official_rounding_delta"]=d.barrels/d.savant_bbe-d.official_barrel_rate
    d["internal_hard_hits"]=(d.hard_hit_rate*d.tracked_bip).round()
    lower=np.ceil((d.official_hard_hit_rate-.0005)*d.savant_bbe-1e-9)
    upper=np.floor((d.official_hard_hit_rate+.0005)*d.savant_bbe+1e-9)
    d["inferred_official_hard_hits"]=lower.where(lower.eq(upper))
    d["inferred_hard_hit_count_delta"]=d.internal_hard_hits-d.inferred_official_hard_hits
    rows=[]
    for year,g in d.groupby("season"):
        for metric in ("barrel_count_delta","barrel_rate_delta","hard_hit_rate_delta","bbe_count_delta",
                       "barrel_rate_common_denominator_delta","official_rounding_delta","inferred_hard_hit_count_delta"):
            v=g[metric].dropna()
            rows.append(dict(season=int(year),metric=metric,n=len(v),exact=int(v.abs().lt(1e-9).sum()),
                             bias=v.mean(),mae=v.abs().mean(),p95_abs=v.abs().quantile(.95),max_abs=v.abs().max()))
    return d,pd.DataFrame(rows)

def candidate_grades(r,b):
    keys=["season","batter","tool","model"]
    if r.duplicated(keys).any():
        raise ValueError("Duplicate refinement keys")
    rows=[]
    for tool in ["contact","discipline"]:
        actual=r.loc[r.qualified & r.tool.eq(tool)&r.model.eq("logistic_full"),["season","batter","skill"]]
        expected=b.loc[b[tool].notna(),["season","batter",tool]]
        check=expected.merge(actual,on=["season","batter"],how="outer",indicator=True,validate="one_to_one")
        if not check._merge.eq("both").all() or not np.allclose(check[tool],check.skill,atol=1e-9,rtol=0):
            raise ValueError(f"Baseline does not match benchmark: {tool}")
    for tool,g in r.loc[r.qualified & r.model.isin(["logistic_full","histogram_full"])].groupby("tool"):
        ref=g.loc[g.season.eq(2025)].groupby("model").skill.agg(["mean",lambda x:x.std(ddof=0)])
        ref.columns=["mean","sd"]
        if not ref.sd.gt(0).all():
            raise ValueError("Degenerate reference")
        x=g.merge(ref,left_on="model",right_index=True,validate="many_to_one")
        x["grade"]=(50+10*(x.skill-x["mean"])/x.sd).clip(20,80)
        p=x.pivot(index=["season","batter"],columns="model",values="grade").reset_index()
        p["grade_delta"]=p.histogram_full-p.logistic_full
        rows.append(p.assign(tool=tool))
    d=pd.concat(rows,ignore_index=True).merge(b[["season","batter","player_name"]],on=["season","batter"],how="left",validate="many_to_one")
    d["abs_delta"]=d.grade_delta.abs()
    return d

def candidate_profiles(grades,benchmark):
    d=benchmark[["season","batter","player_name","raw_power","game_power","run"]].copy()
    for tool in ["raw_power","game_power","run"]:
        ref=d.loc[d.season.eq(2025),tool].dropna()
        d[tool]=(50+10*(d[tool]-ref.mean())/ref.std(ddof=0)).clip(20,80)
    wide=grades.pivot(index=["season","batter"],columns="tool",values="histogram_full").reset_index()
    return d.merge(wide,on=["season","batter"],how="left",validate="one_to_one").assign(status="EXPERIMENTAL_CANDIDATE_NOT_SCOUTING_GRADES")

def compare_external(r,b):
    cols={"contact":["k_avoidance","avg"],"discipline":["unintentional_bb_rate","k_avoidance"]}
    rows=[]
    for tool,targets in cols.items():
        d=r.loc[r.qualified & r.tool.eq(tool) & r.model.isin(["logistic_full","histogram_full"])]
        p=d.pivot(index=["season","batter"],columns="model",values="skill").reset_index()
        x=p.merge(b,on=["season","batter"],validate="one_to_one")
        for y,g in x.groupby("season"):
            for target in targets:
                z=g.dropna(subset=["logistic_full","histogram_full",target])
                rows.append(dict(tool=tool,season=int(y),target=target,n=len(z),
                    logistic=z.logistic_full.corr(z[target],method="spearman"),
                    histogram=z.histogram_full.corr(z[target],method="spearman")))
    return pd.DataFrame(rows)

def main():
    p=ArgumentParser()
    p.add_argument("--benchmark",type=Path,required=True)
    p.add_argument("--refinement",type=Path,required=True)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    b=verified_table(a.benchmark,"benchmark_players.csv")
    r=verified_table(a.refinement,"refinement_players.csv")
    d,summary=reconcile_players(b)
    grades=candidate_grades(r,b)
    ext=compare_external(r,b)
    dest=a.out or Path("hitter_tool_grading_outputs")/datetime.now(timezone.utc).strftime("review_%Y%m%dT%H%M%S_%fZ")
    dest.mkdir(parents=True,exist_ok=False)
    tables=dict(reconciliation_players=d,reconciliation_summary=summary,candidate_grades=grades,candidate_external=ext,candidate_profiles=candidate_profiles(grades,b))
    for name,table in tables.items():
        table.to_csv(dest/f"{name}.csv",index=False)
    (dest/"manifest.json").write_text(json.dumps(dict(status="EXPLORATORY_NOT_INDEPENDENT_HOLDOUT",
        benchmark_manifest_sha256=file_hash(a.benchmark/"manifest.json"),refinement_manifest_sha256=file_hash(a.refinement/"manifest.json"),
        outputs={f.name:file_hash(f) for f in dest.glob("*.csv")}),indent=2),encoding="utf-8")
    print(dest)
    print(summary.to_string(index=False))
    print(ext.to_string(index=False))
    print(grades.loc[grades.season.eq(2026)].sort_values("abs_delta",ascending=False).groupby("tool").head(5).to_string(index=False))

if __name__=="__main__":
    main()
