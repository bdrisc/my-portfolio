from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
import sklearn

from .acquire import acquire_day, atomic_csv, normalized_sprint, official_games
from .candidate import BASELINE_MODEL, PRIMARY_MODEL
from .diagnose import MOTION, calibration, frozen_bounds
from .experiment import fixed_geometry
from .model import (BIP, KEY, NORMAL, Config, coverage_table, eligible, evaluate_model,
                    file_hash, grade_metrics, player_metrics, prepare, read_sprint, read_table,
                    stability, supporting)
from .plane import aligned_coordinates
from .refine import histogram, logistic, paired_gain
from .robustness import strata
from .refresh import EXTRA

HERE = Path(__file__).parent
PROTOCOL = HERE / "prospective_protocol.json"
CODE_FILES = ("prospective.py", "model.py", "candidate.py", "diagnose.py", "experiment.py",
              "plane.py", "refine.py", "robustness.py", "acquire.py", "refresh.py", "repair.py")
YEAR = 2027

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def code_hashes():
    return {name:sha256((HERE/name).read_text(encoding="utf-8").encode()).hexdigest() for name in CODE_FILES}

def runtime():
    return dict(python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__, sklearn=sklearn.__version__)

def environment():
    return {**runtime(), **{name:version(name) for name in ("scipy","joblib","threadpoolctl")}}

def protocol():
    return read_json(PROTOCOL)

def verified_inputs(root, candidate, spec):
    m=spec["candidate_manifest"]
    if file_hash(candidate/"manifest.json") != spec["candidate_manifest_sha256"]:
        raise ValueError("Not the original consolidated candidate manifest")
    for row in m["input_hashes"]:
        if file_hash(root/row["name"]) != row["sha256"]:
            raise ValueError(f"Historical input changed: {row['name']}")
    for name,digest in m["outputs"].items():
        if file_hash(candidate/name) != digest:
            raise ValueError(f"Candidate output changed: {name}")
    if runtime() != {k:m[k] for k in runtime()}:
        raise ValueError(f"Historical runtime mismatch: {runtime()}; use the original environment")

def replay_equal(actual, expected, keys, numeric, exact, atol):
    a=actual.set_index(keys).sort_index()
    b=expected.set_index(keys).sort_index()
    if not a.index.is_unique or not b.index.is_unique or not a.index.equals(b.index):
        raise ValueError("Historical replay keys differ")
    for c in exact:
        if not a[c].equals(b[c]) and not a[c].eq(b[c]).all():
            raise ValueError(f"Historical replay differs: {c}")
    for c in numeric:
        if not np.allclose(a[c],b[c],atol=atol,rtol=0,equal_nan=True):
            raise ValueError(f"Historical replay differs: {c}")

def score(frame, models, season):
    scores={}; prediction={}; rows=[]
    for tool, pair in models.items():
        g=eligible(frame,tool)
        if g.empty or not g.season.eq(season).all():
            raise ValueError(f"No valid single-season sample for {tool}")
        preds={name:fn(g) for name,fn in pair.items()}
        for name,p in preds.items():
            y=g.target.to_numpy()
            rows.append(dict(tool=tool,season=season,model=name,**evaluate_model(y,p),
                             signed_bias=float((p-y).mean()),ece=float(calibration(y,p))))
        g["expected"]=preds[PRIMARY_MODEL]
        g["value"]=(g.target-g.expected)*(1 if tool=="contact" else -1)
        scores[tool]=g
        prediction[tool]=(g,preds)
    return scores,prediction,pd.DataFrame(rows)

def historical_replay(root,candidate,spec):
    verified_inputs(root,candidate,spec)
    cfg=Config(bootstrap_draws=0)
    a,_=prepare(read_table(root/"statcast_2024.csv.gz"))
    if not a.season.eq(2024).all():
        raise ValueError("Training data contain non-2024 rows")
    _,league=frozen_bounds(a,cfg)
    train=fixed_geometry(a,league)
    models={}
    for tool in ("contact","discipline"):
        d=eligible(train,tool)
        models[tool]={BASELINE_MODEL:logistic(d),PRIMARY_MODEL:histogram(d)}
    del a,train
    ref,_=prepare(read_table(root/"statcast_2025.csv.gz"))
    ref=fixed_geometry(ref,league)
    scores,_,validation=score(ref,models,2025)
    sprint=read_sprint(root/"sprint_2025_2026.csv")
    grades,refs=grade_metrics(player_metrics(ref,scores,sprint,cfg),cfg)
    tol=spec["design"]["replay_atol"]
    old=pd.read_csv(candidate/"grades.csv").query("season == 2025")
    replay_equal(grades,old,["season","batter","tool"],["raw_value","skill_value","grade","observed","expected"],["n","grade_available"],tol)
    replay_equal(refs,pd.read_csv(candidate/"reference.csv"),["tool"],["reference_mean","reference_sd"],["reference_year","reference_n","reference_valid"],tol)
    replay_equal(validation,pd.read_csv(candidate/"validation.csv").query("season == 2025"),["tool","season","model"],
                 ["observed","predicted","brier","log_loss","auc","signed_bias","ece"],["n"],tol)
    return league,models

def seal(root,candidate,dest):
    spec=protocol()
    if datetime.now(timezone.utc) >= datetime(2027,3,1,tzinfo=timezone.utc):
        raise ValueError("Preseason seal deadline passed; do not label a new seal prospective")
    if dest.exists():
        raise FileExistsError(dest)
    league,_=historical_replay(root,candidate,spec)
    dest.mkdir(parents=True,exist_ok=False)
    receipt=dict(status="LOCKED_HISTORICAL_REPLAY_PASS_2027_UNSEEN",protocol_sha256=file_hash(PROTOCOL),
                 candidate_manifest_sha256=spec["candidate_manifest_sha256"],runtime=environment(),
                 code_hashes=code_hashes(),league={k:float(v) for k,v in league.items()},
                 sealed_utc=datetime.now(timezone.utc).isoformat())
    write_json(dest/"lock.json",receipt)
    print(json.dumps(receipt,indent=2))
    return receipt

def check_seal(lock,spec):
    receipt=read_json(lock/"lock.json")
    expected=dict(status="LOCKED_HISTORICAL_REPLAY_PASS_2027_UNSEEN",protocol_sha256=file_hash(PROTOCOL),
                  candidate_manifest_sha256=spec["candidate_manifest_sha256"],runtime=environment(),code_hashes=code_hashes())
    for key,value in expected.items():
        if receipt.get(key)!=value:
            raise ValueError(f"Frozen lock mismatch: {key}")
    if datetime.fromisoformat(receipt["sealed_utc"]) >= datetime(2027,3,1,tzinfo=timezone.utc):
        raise ValueError("Lock was not sealed before the preseason deadline")
    return receipt

def acquisition(dest,cache):
    if dest.exists():
        raise FileExistsError(dest)
    games=official_games(YEAR)
    if len(games)<protocol()["design"]["min_games"]:
        raise ValueError("Full-season schedule unavailable")
    by_date=defaultdict(set)
    for game,day in games.items():
        by_date[day].add(game)
    chunks=[]
    for day,expected in sorted(by_date.items()):
        chunks.append(acquire_day(day,expected,cache,extra_columns=EXTRA))
        print(day,len(chunks[-1]),flush=True)
    frame=pd.concat(chunks,ignore_index=True)
    if set(frame.game_pk)!=set(games):
        raise ValueError("Game coverage mismatch")
    from pybaseball import statcast_sprint_speed
    sprint=normalized_sprint(statcast_sprint_speed(YEAR,min_opp=10),YEAR)
    dest.mkdir(parents=True,exist_ok=False)
    atomic_csv(frame,dest/"statcast_2027.csv.gz")
    atomic_csv(sprint,dest/"sprint_2027.csv")
    atomic_csv(frame.assign(physical=frame.description.isin(NORMAL)).groupby(["game_date","game_pk"],as_index=False).agg(rows=("game_pk","size"),physical_rows=("physical","sum")),dest/"game_counts.csv")
    write_json(dest/"acquisition_manifest.json",dict(status="GAME_ID_COVERAGE_PASS_PITCH_REVIEW_REQUIRED",
        official_game_dates=games,outputs={p.name:file_hash(p) for p in dest.glob("*.csv*")},rows=len(frame)))

def data_review(raw,sprint,games,league,design):
    if not raw.game_type.eq("R").all() or not pd.to_datetime(raw.game_date).dt.year.eq(YEAR).all():
        raise ValueError("Future data must contain only 2027 regular-season rows")
    if not sprint.season.eq(YEAR).all() or sprint.empty:
        raise ValueError("Sprint data must contain only 2027 rows")
    keys=raw.loc[raw[KEY].notna().all(axis=1),KEY]
    if keys.duplicated().any():
        raise ValueError("Duplicate future pitch keys")
    expected={int(k):v for k,v in games.items()}
    actual=raw.game_pk.map(expected)
    if set(raw.game_pk)!=set(expected) or not pd.to_datetime(raw.game_date).dt.strftime("%Y-%m-%d").eq(actual).all():
        raise ValueError("Future game/date coverage mismatch")
    x,audit=prepare(raw)
    aligned,delta=aligned_coordinates(raw,x,replace(Config(),evaluation_year=YEAR))
    frame=fixed_geometry(aligned,league)
    def fraction(num,den):
        return float(num/den) if den else 0.0
    motion=raw[MOTION].apply(pd.to_numeric,errors="coerce")
    normal=raw.description.isin(NORMAL)
    matched=int(sprint.batter.isin(frame.batter).sum())
    quality=dict(games=len(expected),context_fraction=fraction(frame.valid_context.sum(),len(frame)),
                 motion_fraction=fraction((normal & np.isfinite(motion).all(axis=1)).sum(),normal.sum()),
                 classification_fraction=fraction(frame.valid_barrel.sum(),frame.valid_ev.sum()),
                 ev_fraction=fraction(frame.valid_ev.sum(),frame.bip.sum()),
                 bunt_text_fraction=fraction(raw.loc[normal,"des"].notna().sum(),normal.sum()) if "des" in raw else 0.0,
                 sprint_matches=matched,
                 alignment_excluded=int((x.valid_context & ~aligned.valid_context).sum()))
    checks={k:quality[k]>=design["min_"+k] for k in ("games","context_fraction","motion_fraction","classification_fraction","ev_fraction","bunt_text_fraction","sprint_matches")}
    return frame,audit,quality,checks

def fixed_grades(metrics,refs):
    out=metrics.merge(refs,on="tool",validate="many_to_one")
    valid=out.eligible & out.reference_valid
    for col,dest in (("skill_value","grade"),("value_low","grade_low"),("value_high","grade_high")):
        out[dest]=(50+10*(out[col]-out.reference_mean)/out.reference_sd).clip(20,80).where(valid)
    out["grade_available"]=valid
    return out

def evaluate_locked(frame,sprint,models,refs,prior,design):
    cfg=replace(Config(),evaluation_year=YEAR)
    scores,prediction,validation=score(frame,models,YEAR)
    gains=[]; sub=[]; bins=[]
    for tool,(g,preds) in prediction.items():
        a,b=preds[BASELINE_MODEL],preds[PRIMARY_MODEL]
        v=validation.query("tool == @tool and model == @PRIMARY_MODEL").iloc[0]
        gain=paired_gain(g,a,b,draws=design["paired_draws"],seed=cfg.seed)
        gain.update(tool=tool,season=YEAR,calibration_pass=bool(v.ece<=design["max_ece"] and abs(v.signed_bias)<=design["max_abs_bias"]))
        gain["passed"]=bool(gain["brier_low"]>0 and gain["log_loss_low"]>0 and gain["calibration_pass"])
        gains.append(gain)
        fields=strata(g).assign(target=g.target.to_numpy(),base=a,candidate=b)
        for field in ("pitch_type","count","matchup","month","location","velocity"):
            for level,z in fields.groupby(field,observed=True):
                if len(z)<design["min_subgroup_n"]:
                    continue
                y=z.target.to_numpy(); p=z.base.to_numpy(); q=z.candidate.to_numpy()
                bg=float(np.mean((p-y)**2-(q-y)**2))
                bias=float(abs(np.mean(q-y))-abs(np.mean(p-y)))
                sub.append(dict(tool=tool,field=field,level=str(level),n=len(z),brier_gain=bg,
                                abs_bias_change=bias,flag=bool(bg<0 or bias>design["subgroup_bias_increase_flag"])))
        for name,p in preds.items():
            t=pd.DataFrame(dict(bin=np.minimum((p*10).astype(int),9),predicted=p,observed=g.target.to_numpy()))
            bins.append(t.groupby("bin").agg(n=("observed","size"),predicted=("predicted","mean"),observed=("observed","mean")).reset_index().assign(tool=tool,model=name))
    grades=fixed_grades(player_metrics(frame,scores,sprint,cfg),refs)
    persistence=stability(pd.concat([prior.loc[prior.season.eq(2026)],grades],ignore_index=True),replace(cfg,reference_year=2026))
    persistence["minimum_pairs_met"]=persistence.n.ge(design["min_persistence_pairs"])
    distribution=grades.loc[grades.grade_available].groupby("tool").grade.agg(n="size",mean="mean",sd="std",clipped_low=lambda s:s.eq(20).sum(),clipped_high=lambda s:s.eq(80).sum()).reset_index()
    return dict(validation=validation,gates=pd.DataFrame(gains),subgroups=pd.DataFrame(sub),calibration=pd.concat(bins,ignore_index=True),
                grades=grades,persistence=persistence,distribution=distribution,coverage=coverage_table(frame),supporting=supporting(frame,cfg))

def evaluate(root,candidate,lock,future,dest,geometry_evidence):
    spec=protocol()
    receipt=check_seal(lock,spec)
    if not geometry_evidence.is_file() or not geometry_evidence.read_text(encoding="utf-8").strip():
        raise ValueError("Provide documented 2027 mid-plate convention and source review")
    if dest.exists():
        raise FileExistsError(dest)
    league,models=historical_replay(root,candidate,spec)
    if receipt["league"]!={k:float(v) for k,v in league.items()}:
        raise ValueError("Frozen zone changed")
    manifest=read_json(future/"acquisition_manifest.json")
    for name in ("statcast_2027.csv.gz","sprint_2027.csv","game_counts.csv"):
        if manifest["outputs"][name]!=file_hash(future/name):
            raise ValueError(f"Future source changed: {name}")
    games=official_games(YEAR)
    if {str(k):v for k,v in games.items()}!=manifest["official_game_dates"]:
        raise ValueError("Official schedule changed since acquisition")
    raw=read_table(future/"statcast_2027.csv.gz")
    sprint=read_sprint(future/"sprint_2027.csv")
    frame,audit,quality,checks=data_review(raw,sprint,games,league,spec["design"])
    del raw
    dest.mkdir(parents=True,exist_ok=False)
    status="DATA_QUALITY_REVIEW_REQUIRED"
    if all(checks.values()):
        tables=evaluate_locked(frame,sprint,models,pd.read_csv(candidate/"reference.csv"),pd.read_csv(candidate/"grades.csv"),spec["design"])
        status="PROSPECTIVE_PROBABILITY_GATES_PASS" if tables["gates"].passed.all() else "PROSPECTIVE_PROBABILITY_GATES_FAIL"
        grades=tables["grades"]
        grades["publication_status"]="PROSPECTIVE RESEARCH — not scouting grades"
        for tool in tables["gates"].loc[~tables["gates"].passed,"tool"]:
            grades.loc[grades.tool.eq(tool),"publication_status"]="DIAGNOSTIC ONLY — prospective probability gate failed"
        grades.loc[~grades.grade_available,"publication_status"]="UNAVAILABLE"
        for name,t in tables.items():
            t.to_csv(dest/f"{name}.csv",index=False)
        print(tables["gates"].to_string(index=False))
    frame.groupby(["game_date","game_pk"],as_index=False).agg(retained_rows=("game_pk","size"),context_rows=("valid_context","sum"),measured_bip=("valid_ev","sum"),classified_bip=("valid_barrel","sum")).to_csv(dest/"game_quality.csv",index=False)
    write_json(dest/"manifest.json",dict(status=status,protocol_sha256=file_hash(PROTOCOL),lock_sha256=file_hash(lock/"lock.json"),
        historical_run=spec["candidate_run"],future_manifest_sha256=file_hash(future/"acquisition_manifest.json"),
        geometry_evidence_sha256=file_hash(geometry_evidence),geometry_evidence=geometry_evidence.read_text(encoding="utf-8"),
        quality=quality,checks=checks,audit=audit,outputs={p.name:file_hash(p) for p in dest.glob("*.csv")}))
    print(status,dest)

def main():
    p=ArgumentParser()
    p.add_argument("action",choices=["seal","acquire","evaluate"])
    p.add_argument("--input",type=Path,default=Path("data/htg_inputs_refreshed"))
    p.add_argument("--candidate",type=Path,default=Path("hitter_tool_grading_outputs")/protocol()["candidate_run"])
    p.add_argument("--lock",type=Path,default=Path("data/htg_2027_lock"))
    p.add_argument("--future",type=Path,default=Path("data/htg_2027_inputs"))
    p.add_argument("--cache",type=Path,default=Path("data/htg_acquisition_cache/prospective_2027"))
    p.add_argument("--geometry-evidence",type=Path)
    p.add_argument("--out",type=Path,default=Path("hitter_tool_grading_outputs/prospective_2027_primary"))
    a=p.parse_args()
    if a.action=="seal":
        seal(a.input,a.candidate,a.lock)
    elif a.action=="acquire":
        check_seal(a.lock,protocol())
        acquisition(a.future,a.cache)
    else:
        if a.geometry_evidence is None:
            p.error("--geometry-evidence is required after confirming the 2027 location convention")
        evaluate(a.input,a.candidate,a.lock,a.future,a.out,a.geometry_evidence)

if __name__=="__main__":
    main()
