from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .model import file_hash

def rank_corr(x):
    ranks=rankdata(x,axis=0)
    if np.any(np.std(ranks,axis=0)==0):
        return np.nan,np.nan
    r=np.corrcoef(ranks,rowvar=False)
    return float(r[0,2]),float(r[1,2])

def compare_predictors(grades,draws=3000,seed=652):
    if draws<1:
        raise ValueError("Positive bootstrap draw count required")
    keys=["season","batter","tool"]
    if grades.duplicated(keys).any():
        raise ValueError("Duplicate player-season-tool keys")
    rows=[]
    for tool in ("contact","discipline"):
        g=grades.loc[grades.tool.eq(tool)&grades.grade_available]
        a=g.loc[g.season.eq(2025)].set_index("batter")
        b=g.loc[g.season.eq(2026)].set_index("batter")
        x=a[["skill_value","observed"]].join(b[["raw_value","observed"]],lsuffix="_25",rsuffix="_26",how="inner").dropna()
        sign=1 if tool=="contact" else -1
        for target,y in [("later_adjusted_residual",x.raw_value),("later_observed_rate",sign*x.observed_26)]:
            values=np.column_stack([x.skill_value,sign*x.observed_25,y])
            if len(values)<3:
                raise ValueError(f"Insufficient paired players for {tool}")
            adjusted,observed=rank_corr(values)
            rng=np.random.default_rng(seed)
            diffs=[]
            for _ in range(draws):
                p,q=rank_corr(values[rng.integers(0,len(values),len(values))])
                if np.isfinite(p-q):
                    diffs.append(p-q)
            lo,hi=np.quantile(diffs,[.025,.975]) if diffs else (np.nan,np.nan)
            rows.append(dict(tool=tool,target=target,n=len(values),adjusted_spearman=adjusted,
                observed_spearman=observed,difference=adjusted-observed,delta_low=lo,delta_high=hi,
                valid_bootstrap_draws=len(diffs),bootstrap_draws=draws))
    return pd.DataFrame(rows)

def distribution(grades):
    rows=[]
    for (season,tool),g in grades.groupby(["season","tool"]):
        valid=g.loc[g.grade_available]
        rows.append(dict(season=int(season),tool=tool,players=len(g),qualified=len(valid),
            mean_grade=valid.grade.mean(),sd_grade=valid.grade.std(ddof=0),
            at_floor=int(valid.grade.eq(20).sum()),at_ceiling=int(valid.grade.eq(80).sum())))
    return pd.DataFrame(rows)

def main():
    p=ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--draws",type=int,default=3000)
    a=p.parse_args()
    dest=a.out or Path("hitter_tool_grading_outputs")/datetime.now(timezone.utc).strftime("player_validation_%Y%m%dT%H%M%S_%fZ")
    if dest.exists():
        raise FileExistsError(dest)
    manifest=json.loads((a.run/"manifest.json").read_text(encoding="utf-8"))
    for name,expected in manifest["outputs"].items():
        if file_hash(a.run/name)!=expected:
            raise ValueError(f"Output checksum mismatch: {name}")
    if manifest["config"]["geometry"]!="front_frozen_league" or (manifest["config"]["reference_year"],manifest["config"]["evaluation_year"])!=(2025,2026):
        raise ValueError("Expected the primary 2025/2026 grading experiment")
    grades=pd.read_csv(a.run/"grades.csv")
    tables=dict(paired_predictors=compare_predictors(grades,a.draws),grade_distribution=distribution(grades))
    dest.mkdir(parents=True,exist_ok=False)
    for name,table in tables.items():
        table.to_csv(dest/f"{name}.csv",index=False)
    (dest/"manifest.json").write_text(json.dumps(dict(status="EXPLORATORY_PLAYER_LEVEL_COMPARISON",
        experiment_manifest_sha256=file_hash(a.run/"manifest.json"),draws=a.draws,seed=652,
        notes=["Common qualified 2025 and 2026 hitter pairs per tool; later raw observed rates and later adjusted residuals are separate targets.",
               "Resampling players conditions on the existing fitted models, samples, qualification, and reference; not a full model uncertainty interval.",
               "2026 already examined; observed differences do not establish prospective validity."],
        outputs={f.name:file_hash(f) for f in dest.glob("*.csv")}),indent=2),encoding="utf-8")
    print(dest)
    print(tables["paired_predictors"].to_string(index=False))
    print(tables["grade_distribution"].to_string(index=False))

if __name__=="__main__":
    main()
