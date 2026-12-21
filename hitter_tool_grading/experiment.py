from argparse import ArgumentParser
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .diagnose import frozen_bounds
from .model import Config, export, file_hash, prepare, read_sprint, read_table, run_prepared
from .plane import aligned_coordinates
from .report import render

PRIMARY="front_frozen_league"
VARIANTS=("native","frozen_league",PRIMARY)

def fixed_geometry(frame,league):
    x=frame.copy()
    x["sz_bot"]=float(league.sz_bot)
    x["sz_top"]=float(league.sz_top)
    x["valid_location"]=x.valid_location & x.plate_x.abs().le(3) & x.plate_z.between(-1,7)
    x["valid_context"]=x.valid_context & x.valid_location
    x["outside"]=x.valid_location & (x.plate_x.abs().gt(17/24) | x.plate_z.lt(x.sz_bot) | x.plate_z.gt(x.sz_top))
    x["height_norm"]=(x.plate_z-x.sz_bot)/(x.sz_top-x.sz_bot)
    x["height_sq"]=(x.height_norm-.5)**2
    x["x_height"]=x.plate_x_signed*x.height_norm
    return x

def sensitivity(grades):
    keys=["season","batter","tool"]
    wide=grades.pivot(index=keys,columns="geometry",values="grade").reset_index()
    for v in VARIANTS[:-1]:
        wide[f"delta_vs_{v}"]=wide[PRIMARY]-wide[v]
    rows=[]
    for (season,tool),g in wide.groupby(["season","tool"]):
        for v in VARIANTS[:-1]:
            pair=g[[v,PRIMARY]].dropna()
            diff=pair[PRIMARY]-pair[v]
            rows.append(dict(season=int(season),tool=tool,comparison=v,paired=len(pair),
                primary_only=int((g[PRIMARY].notna() & g[v].isna()).sum()),
                alternative_only=int((g[PRIMARY].isna() & g[v].notna()).sum()),
                mean_grade_shift=diff.mean(),mean_abs_shift=diff.abs().mean(),
                p90_abs_shift=diff.abs().quantile(.9),shift_ge_10=int(diff.abs().ge(10).sum()),
                rank_correlation=pair[v].corr(pair[PRIMARY],method="spearman") if len(pair)>=3 and pair[v].nunique()>1 and pair[PRIMARY].nunique()>1 else np.nan))
    return wide,pd.DataFrame(rows)

def common_future_stability(grades):
    g=grades.loc[grades.tool.isin(["contact","discipline"]) & grades.grade_available]
    reference=g[g.season.eq(2025)].pivot(index=["batter","tool"],columns="geometry",values="skill_value").reindex(columns=VARIANTS)
    later=g[g.season.eq(2026) & g.geometry.eq(PRIMARY)].set_index(["batter","tool"])[["raw_value","observed"]]
    pair=reference.join(later,how="inner").dropna(subset=[*VARIANTS,"raw_value","observed"]).reset_index()
    rows=[]
    for tool,d in pair.groupby("tool"):
        for variant in VARIANTS:
            for target in ("raw_value","observed"):
                y=d[target]*(-1 if target=="observed" and tool=="discipline" else 1)
                rows.append(dict(tool=tool,geometry=variant,target=f"2026 primary {target}",n=len(d),
                    spearman=d[variant].corr(y,method="spearman") if len(d)>=3 and d[variant].nunique()>1 and y.nunique()>1 else np.nan))
    return pd.DataFrame(rows)

def experiment(raw,sprint,cfg=Config()):
    if (cfg.train_through,cfg.reference_year,cfg.evaluation_year)!=(2024,2025,2026):
        raise ValueError("The harmonization experiment requires the 2024/2025/2026 split")
    x,audit=prepare(raw)
    x["x_height"]=x.plate_x_signed*x.height_norm
    _,league=frozen_bounds(x,cfg)
    primary=None
    results=[]
    validations=[]
    refs=[]
    stability=[]
    for variant in VARIANTS:
        if variant=="native":
            frame=x
        elif variant=="frozen_league":
            frame=fixed_geometry(x,league)
        else:
            aligned,delta=aligned_coordinates(raw,x,cfg)
            frame=fixed_geometry(aligned,league)
            del aligned,delta
        run_cfg=cfg if variant==PRIMARY else replace(cfg,bootstrap_draws=0)
        result=run_prepared(frame,sprint,run_cfg,audit.copy())
        del frame
        result["config"]["geometry"]=variant
        result["grades"].loc[result["grades"].grade_available & result["grades"].publication_status.str.startswith("EXPERIMENTAL"),"publication_status"]="EXPERIMENTAL — 2026 already inspected; independent validation required"
        results.append(result["grades"].assign(geometry=variant))
        validations.append(result["validation"].assign(geometry=variant))
        refs.append(result["reference"].assign(geometry=variant))
        stability.append(result["stability"].assign(geometry=variant))
        if variant==PRIMARY:
            primary=result
    combined=pd.concat(results,ignore_index=True)
    wide,summary=sensitivity(combined)
    primary.update(variant_grades=combined,variant_validation=pd.concat(validations,ignore_index=True),
                   variant_reference=pd.concat(refs,ignore_index=True),variant_stability=pd.concat(stability,ignore_index=True),
                   grade_sensitivity=wide,sensitivity_summary=summary,common_future_stability=common_future_stability(combined))
    primary["audit"].update(frozen_league_bottom=float(league.sz_bot),frozen_league_top=float(league.sz_top))
    primary["config"].update(research_status="EXPLORATORY_NOT_INDEPENDENT_HOLDOUT",
        comparison_note="Native, fixed zone and front fixed zone use their own eligible populations; use plane diagnostic for common-pitch probability comparisons.",
        primary_selection="Physical convention consistency, not minimum 2026 loss; no 2026 recalibration.",
        bootstrap_note="Only primary method has game-bootstrap intervals.")
    return primary

def main():
    p=ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("data/htg_inputs_refreshed"))
    p.add_argument("--out",type=Path)
    p.add_argument("--batter",type=int,default=592450)
    p.add_argument("--player-name",default=None)
    p.add_argument("--bootstrap-draws",type=int,default=200)
    a=p.parse_args()
    dest=a.out or Path("hitter_tool_grading_outputs")/datetime.now(timezone.utc).strftime("experiment_%Y%m%dT%H%M%S_%fZ")
    if dest.exists():
        raise FileExistsError(dest)
    manifest=json.loads((a.input/"refresh_manifest.json").read_text(encoding="utf-8"))
    for name,sha in manifest["outputs"].items():
        if file_hash(a.input/name)!=sha:
            raise ValueError(f"Input checksum mismatch: {name}")
    paths=[a.input/f"statcast_{y}.csv.gz" for y in (2024,2025,2026)]
    sprint=a.input/"sprint_2025_2026.csv"
    raw=pd.concat([read_table(f) for f in paths],ignore_index=True)
    result=experiment(raw,read_sprint(sprint),Config(bootstrap_draws=a.bootstrap_draws))
    if not result["grades"].query("season == 2026").batter.eq(a.batter).any():
        raise ValueError("Requested batter not available")
    export(result,dest,[*paths,sprint,a.input/"refresh_manifest.json"])
    render(result,a.batter,2026,dest/"player_report.html",player_name=a.player_name)
    print(dest)
    print(result["reference"].to_string(index=False))
    print(result["gates"].to_string(index=False))
    print(result["sensitivity_summary"].to_string(index=False))
    print(result["grades"].query("season == 2026 and batter == @a.batter")[["tool","n","grade","grade_low","grade_high","publication_status"]].to_string(index=False))

if __name__=="__main__":
    main()
