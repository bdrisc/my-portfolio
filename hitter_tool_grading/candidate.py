from argparse import ArgumentParser
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .model import (Config,eligible,evaluate_model,player_metrics,grade_metrics,supporting,stability,
                    coverage_table,read_sprint,file_hash,export)
from .refine import logistic,histogram
from .robustness import load_inputs,harmonize
from .review import verified_table
from .diagnose import calibration
from .report import render

PRIMARY_MODEL="histogram context + location"
BASELINE_MODEL="logistic context + location"

def candidate_scoring(frame,cfg):
    scores={}; metrics=[]; bins=[]
    for tool in ("contact","discipline"):
        d=eligible(frame,tool)
        train=d.loc[d.season.eq(cfg.train_through)]
        part=d.loc[d.season.isin([cfg.reference_year,cfg.evaluation_year])].copy()
        predictors={BASELINE_MODEL:logistic(train),PRIMARY_MODEL:histogram(train)}
        for model,fn in predictors.items():
            if model==PRIMARY_MODEL:
                part["expected"]=fn(part)
                part["value"]=(part.target-part.expected)*(1 if tool=="contact" else -1)
                scores[tool]=part
            for year,g in part.groupby("season"):
                p=g.expected.to_numpy() if model==PRIMARY_MODEL else fn(g)
                y=g.target.to_numpy()
                metrics.append(dict(tool=tool,season=int(year),model=model,**evaluate_model(y,p),
                                    signed_bias=float((p-y).mean()),ece=calibration(y,p)))
                group=pd.DataFrame(dict(bin=np.minimum((p*10).astype(int),9),predicted=p,observed=y))
                group=group.groupby("bin").agg(n=("observed","size"),predicted=("predicted","mean"),observed=("observed","mean")).reset_index()
                bins.append(group.assign(tool=tool,season=int(year),model=model))
    return scores,pd.DataFrame(metrics),pd.concat(bins,ignore_index=True)

def probability_gates(validation):
    rows=[]
    for (tool,year),g in validation.groupby(["tool","season"]):
        t=g.set_index("model")
        a,b=t.loc[BASELINE_MODEL],t.loc[PRIMARY_MODEL]
        if a.n!=b.n:
            raise ValueError("Candidate and baseline samples differ")
        brier=a.brier-b.brier
        ll=a.log_loss-b.log_loss
        rows.append(dict(tool=tool,season=int(year),brier_gain=brier,log_loss_gain=ll,
                         ece_change=b.ece-a.ece,passed=bool(brier>0 and ll>0)))
    return pd.DataFrame(rows)

def compare_previous(grades,previous,refinement):
    keys=["season","batter","tool"]
    for d in (grades,previous):
        if d.duplicated(keys).any():
            raise ValueError("Duplicate grade keys")
    a=grades[keys+["grade","n","grade_available","skill_value"]]
    b=previous[keys+["grade","n","grade_available","skill_value"]]
    d=a.merge(b,on=keys,how="outer",suffixes=("_candidate","_previous"),indicator=True,validate="one_to_one")
    if not d._merge.eq("both").all() or not d.n_candidate.eq(d.n_previous).all() or not d.grade_available_candidate.eq(d.grade_available_previous).all():
        raise ValueError("Candidate changed opportunity counts or qualification")
    unchanged=d.tool.isin(["raw_power","game_power","run"])
    for c in ["grade","skill_value"]:
        if not np.allclose(d.loc[unchanged,c+"_candidate"],d.loc[unchanged,c+"_previous"],equal_nan=True,atol=1e-9,rtol=0):
            raise ValueError(f"Unchanged tool changed {c}")
    r=refinement.loc[refinement.model.eq("histogram_full") & refinement.qualified,keys+["skill","n"]]
    x=d.loc[~unchanged & d.grade_available_candidate,keys+["skill_value_candidate","n_candidate"]]
    match=x.merge(r,on=keys,how="outer",indicator=True,validate="one_to_one")
    if not match._merge.eq("both").all() or not match.n_candidate.eq(match.n).all() or not np.allclose(match.skill_value_candidate,match.skill,atol=1e-9,rtol=0):
        raise ValueError("Candidate does not reproduce previous refinement")
    d["grade_delta"]=d.grade_candidate-d.grade_previous
    return d.drop(columns="_merge")

def run_candidate(frame,sprint,cfg=Config()):
    if (cfg.train_through,cfg.reference_year,cfg.evaluation_year)!=(2024,2025,2026):
        raise ValueError("Fixed research split required")
    scores,validation,bins=candidate_scoring(frame,cfg)
    grades,refs=grade_metrics(player_metrics(frame,scores,sprint,cfg),cfg)
    gates=probability_gates(validation)
    grades["publication_status"]="EXPERIMENTAL CANDIDATE — independent validation required"
    for tool in ("contact","discipline"):
        if not gates.loc[gates.tool.eq(tool),"passed"].all():
            grades.loc[grades.tool.eq(tool),"publication_status"]="DIAGNOSTIC ONLY — baseline gate failed"
    grades.loc[~grades.grade_available,"publication_status"]="UNAVAILABLE"
    return dict(grades=grades,reference=refs,validation=validation,calibration=bins,gates=gates,
                supporting=supporting(frame,cfg),stability=stability(grades,cfg),
                coverage=coverage_table(frame),audit=dict(retained_rows=len(frame)),
                config=dict(**asdict(cfg),geometry="front_frozen_league",architecture=PRIMARY_MODEL,
                            research_status="EXPLORATORY_NOT_INDEPENDENT_HOLDOUT",
                            power_denominator="eligible nonbunt measured contact; barrel requires official class",
                            decision_policy="attack and modeled decision utility supporting only; no overall grade"))

def validate_lineage(path,refresh):
    manifest=json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("refresh_manifest_sha256")!=file_hash(refresh):
        raise ValueError(f"Refresh provenance mismatch: {path}")

def main():
    p=ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("data/htg_inputs_refreshed"))
    p.add_argument("--experiment",type=Path,required=True)
    p.add_argument("--refinement",type=Path,required=True)
    p.add_argument("--robustness",type=Path,required=True)
    p.add_argument("--decision",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--batter",type=int,default=592450)
    p.add_argument("--player-name",default=None)
    p.add_argument("--bootstrap-draws",type=int,default=200)
    a=p.parse_args()
    refresh=a.input/"refresh_manifest.json"
    for path in [a.refinement,a.robustness,a.decision]:
        validate_lineage(path,refresh)
    prior=json.loads((a.experiment/"manifest.json").read_text(encoding="utf-8"))
    prior_hashes={x["name"]:x["sha256"] for x in prior["input_hashes"]}
    if prior_hashes.get("refresh_manifest.json")!=file_hash(refresh) or prior["config"].get("geometry")!="front_frozen_league":
        raise ValueError("Primary experiment provenance mismatch")
    old=verified_table(a.experiment,"grades.csv")
    r=verified_table(a.refinement,"refinement_players.csv")
    subgroup=verified_table(a.robustness,"subgroup_comparison.csv")
    denominator=verified_table(a.robustness,"denominator_summary.csv")
    decision=verified_table(a.decision,"decision_players.csv")
    raw=load_inputs(a.input)
    frame=harmonize(raw)
    del raw
    sprint=a.input/"sprint_2025_2026.csv"
    result=run_candidate(frame,read_sprint(sprint),Config(bootstrap_draws=a.bootstrap_draws))
    result["grade_comparison"]=compare_previous(result["grades"],old,r)
    result["subgroup_review"]=subgroup
    result["denominator_review"]=denominator
    result["decision_support"]=decision
    result["config"]["source_run_hashes"]={k:file_hash(v/"manifest.json") for k,v in
        [("experiment",a.experiment),("refinement",a.refinement),("robustness",a.robustness),("decision",a.decision)]}
    dest=a.out or Path("hitter_tool_grading_outputs")/datetime.now(timezone.utc).strftime("candidate_%Y%m%dT%H%M%S_%fZ")
    if not result["grades"].query("season == 2026").batter.eq(a.batter).any():
        raise ValueError("Requested batter not available")
    export(result,dest,[refresh,sprint,*[a.input/f"statcast_{y}.csv.gz" for y in (2024,2025,2026)]])
    render(result,a.batter,2026,dest/"player_report.html",player_name=a.player_name or ("Aaron Judge" if a.batter==592450 else None))
    manifest_path=dest/"manifest.json"
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"]["player_report.html"]=file_hash(dest/"player_report.html")
    manifest_path.write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
    print(dest)
    print(result["reference"].to_string(index=False))
    print(result["gates"].to_string(index=False))
    print(subgroup.loc[subgroup.brier_gain.lt(0),["tool","season","field","level","n_logistic","brier_gain","abs_bias_change"]].to_string(index=False))
    print(result["grades"].query("season == 2026 and batter == @a.batter")[["tool","grade","grade_low","grade_high","n"]].to_string(index=False))
    print(decision.query("season == 2026 and batter == @a.batter")[["tool","n","raw","grade"]].to_string(index=False))

if __name__=="__main__":
    main()
