from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from scipy.special import logit

from .diagnose import frozen_bounds
from .experiment import fixed_geometry
from .model import Config, CATEGORICAL, FEATURES, eligible, evaluate_model, file_hash, fit_classifier, prepare, read_table
from .plane import aligned_coordinates

def histogram(train):
    enc=OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1,max_categories=64)
    enc.fit(train[CATEGORICAL])
    numeric=[c for c in FEATURES if c not in CATEGORICAL]
    def transform(d):
        return np.column_stack([enc.transform(d[CATEGORICAL]),d[numeric].to_numpy(dtype=float)])
    model=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,min_samples_leaf=100,
        learning_rate=.08,l2_regularization=2,categorical_features=list(range(len(CATEGORICAL))),
        early_stopping=False,random_state=817)
    model.fit(transform(train),train.target)
    return lambda d:model.predict_proba(transform(d))[:,1]

def logistic(train):
    model=fit_classifier(train,True)
    return lambda d:model.predict_proba(d[FEATURES])[:,1]

def calibrated(predict,cal):
    def logits(d):
        return logit(np.clip(predict(d),1e-6,1-1e-6)).reshape(-1,1)
    cal_model=LogisticRegression(max_iter=1000)
    cal_model.fit(logits(cal),cal.target)
    return lambda d:cal_model.predict_proba(logits(d))[:,1]

def loss_arrays(y,p):
    p=np.clip(p,1e-8,1-1e-8)
    return (y-p)**2,-(y*np.log(p)+(1-y)*np.log1p(-p))

def paired_gain(group,base,candidate,draws=1000,seed=817):
    y=group.target.to_numpy()
    b=loss_arrays(y,base)
    a=loss_arrays(y,candidate)
    by=pd.DataFrame(dict(game=group.game_pk.to_numpy(),brier=b[0]-a[0],log_loss=b[1]-a[1],n=1)).groupby("game").sum()
    values=by[["brier","log_loss"]].to_numpy()
    n=by.n.to_numpy()
    rng=np.random.default_rng(seed)
    samples=[]
    for _ in range(draws):
        idx=rng.integers(0,len(n),len(n))
        samples.append(values[idx].sum(axis=0)/n[idx].sum())
    point=values.sum(axis=0)/n.sum()
    ci=np.quantile(samples,[.025,.975],axis=0)
    return dict(games=len(n),brier_gain=point[0],brier_low=ci[0,0],brier_high=ci[1,0],
                log_loss_gain=point[1],log_loss_low=ci[0,1],log_loss_high=ci[1,1])

def run_refinement(x,draws=1000):
    metrics=[]; gains=[]; players=[]
    for tool in ("contact","discipline"):
        d=eligible(x,tool)
        train=d.loc[d.season.eq(2024)]
        early=train.loc[train.date.lt(pd.Timestamp("2024-08-01"))]
        late=train.loc[train.date.ge(pd.Timestamp("2024-08-01"))]
        log=logistic(train)
        early_log=logistic(early)
        models={"logistic_full":log,"histogram_full":histogram(train),
                "logistic_early":early_log,"logistic_early_calibrated":calibrated(early_log,late)}
        for year,group in d.loc[d.season.isin([2025,2026])].groupby("season"):
            preds={name:predict(group) for name,predict in models.items()}
            for name,p in preds.items():
                result=evaluate_model(group.target,p)
                bins=np.minimum((p*10).astype(int),9)
                errors=pd.DataFrame(dict(bin=bins,error=p-group.target.to_numpy())).groupby("bin").error.agg(["size","mean"])
                metrics.append(dict(tool=tool,season=int(year),model=name,fit_rows=len(train) if name.endswith("full") else len(early),
                                    calibration_rows=len(late) if name.endswith("calibrated") else 0,
                                    **result,signed_bias=float(np.mean(p-group.target)),
                                    ece=float((errors["size"]*errors["mean"].abs()).sum()/len(p))))
                residual=(group.target.to_numpy()-p)*(1 if tool=="contact" else -1)
                tab=pd.DataFrame(dict(batter=group.batter.to_numpy(),game_pk=group.game_pk.to_numpy(),residual=residual))
                summary=tab.groupby("batter").agg(n=("residual","size"),games=("game_pk","nunique"),raw=("residual","mean")).reset_index()
                summary["skill"]=summary.raw*summary.n/(summary.n+100)
                summary["qualified"]=summary.n.ge(150)&summary.games.ge(20)
                players.append(summary.assign(tool=tool,season=int(year),model=name))
            for base,cand in [("logistic_full","histogram_full"),("logistic_early","logistic_early_calibrated")]:
                gains.append(dict(tool=tool,season=int(year),base=base,candidate=cand,
                                  **paired_gain(group,preds[base],preds[cand],draws)))
    player_frame=pd.concat(players,ignore_index=True)
    rows=[]; shifts=[]
    for tool,g in player_frame.loc[player_frame.qualified].groupby("tool"):
        a=g.loc[g.season.eq(2025)].pivot(index="batter",columns="model",values="skill")
        b=g.loc[g.season.eq(2026)].pivot(index="batter",columns="model",values="raw")
        both=a.join(b,lsuffix="_25",rsuffix="_26").dropna()
        ref_mean=a.mean()
        ref_sd=a.std(ddof=0)
        eval_skill=g.loc[g.season.eq(2026)].pivot(index="batter",columns="model",values="skill")
        for model in a.columns:
            if ref_sd[model]>0 and ref_sd["logistic_full"]>0:
                candidate=(50+10*(eval_skill[model]-ref_mean[model])/ref_sd[model]).clip(20,80)
                baseline=(50+10*(eval_skill["logistic_full"]-ref_mean["logistic_full"])/ref_sd["logistic_full"]).clip(20,80)
                delta=(candidate-baseline).dropna()
                shifts.append(dict(tool=tool,model=model,n=len(delta),mean_shift=delta.mean(),
                                   mean_abs_shift=delta.abs().mean(),p90_abs_shift=delta.abs().quantile(.9),
                                   shift_ge_10=int(delta.abs().ge(10).sum())))
            rows.append(dict(tool=tool,model=model,n=len(both),
                             spearman_vs_later_fixed_logistic=both[model+"_25"].corr(both["logistic_full_26"],method="spearman"),
                             spearman_vs_own_later_residual=both[model+"_25"].corr(both[model+"_26"],method="spearman")))
    return dict(refinement_metrics=pd.DataFrame(metrics),paired_game_gains=pd.DataFrame(gains),
                refinement_players=player_frame,refinement_persistence=pd.DataFrame(rows),grade_shifts=pd.DataFrame(shifts))

def main():
    p=ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("data/htg_inputs_refreshed"))
    p.add_argument("--out",type=Path)
    p.add_argument("--draws",type=int,default=1000)
    a=p.parse_args()
    if a.draws<1:
        raise ValueError("Positive draws required")
    manifest=json.loads((a.input/"refresh_manifest.json").read_text(encoding="utf-8"))
    for name,sha in manifest["outputs"].items():
        if file_hash(a.input/name)!=sha:
            raise ValueError(f"Input checksum mismatch: {name}")
    raw=pd.concat([read_table(a.input/f"statcast_{y}.csv.gz") for y in (2024,2025,2026)],ignore_index=True)
    x,_=prepare(raw)
    _,league=frozen_bounds(x,Config())
    aligned,_=aligned_coordinates(raw,x,Config())
    del raw,x
    frame=fixed_geometry(aligned,league)
    del aligned
    tables=run_refinement(frame,a.draws)
    dest=a.out or Path("hitter_tool_grading_outputs")/datetime.now(timezone.utc).strftime("refinement_%Y%m%dT%H%M%S_%fZ")
    dest.mkdir(parents=True,exist_ok=False)
    for name,t in tables.items():
        t.to_csv(dest/f"{name}.csv",index=False)
    (dest/"manifest.json").write_text(json.dumps(dict(status="EXPLORATORY_NOT_INDEPENDENT_HOLDOUT",
        refresh_manifest_sha256=file_hash(a.input/"refresh_manifest.json"),draws=a.draws,
        notes=["Fixed candidates, no tuning on 2025 or 2026. All full models train on 2024; early calibration comparison uses identical early training and late 2024 calibration.",
            "Matched pitch comparisons, game bootstrap conditional on fitted models; later fixed logistic residual is not independent ground truth.",
            "No production promotion or 2026 recalibration."],
        outputs={f.name:file_hash(f) for f in dest.glob("*.csv")}),indent=2),encoding="utf-8")
    print(dest)
    for name in ["refinement_metrics","paired_game_gains","refinement_persistence","grade_shifts"]:
        print(tables[name].to_string(index=False))

if __name__=="__main__":
    main()
