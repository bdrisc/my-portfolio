from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder

from .model import CATEGORICAL, FEATURES, WHIFF, file_hash, evaluate_model
from .refine import histogram
from .robustness import load_inputs,harmonize
from .review import verified_table

WALK_PROXY=.70
PA_KEYS=["game_pk","at_bat_number"]

def terminal_proxy(d):
    ball=d.description.isin(["ball","blocked_ball"])
    strike=d.description.isin(WHIFF|{"called_strike"})
    result=pd.Series(np.nan,index=d.index,dtype=float)
    result.loc[ball & d.balls.eq(3)]=WALK_PROXY
    result.loc[strike & d.strikes.eq(2)]=0.
    result.loc[d.valid_xwoba]=d.loc[d.valid_xwoba,"estimated_woba_using_speedangle"]
    return result

def count_values(train):
    if not train.season.eq(2024).all():
        raise ValueError("Count utility must be fit on 2024 only")
    d=train.sort_values(["game_pk","at_bat_number","pitch_number"])
    last=d.groupby(PA_KEYS,sort=False).tail(1).copy()
    last["terminal_proxy"]=terminal_proxy(last)
    observed=last.loc[last.terminal_proxy.notna(),PA_KEYS+["terminal_proxy"]]
    coverage=len(observed)/len(last)
    report=dict(recognized_plate_appearances=len(last),known_terminal=len(observed),terminal_coverage=coverage,
                batted_ball_terminal=int(last.bip.sum()),known_batted_ball_terminal=int(last.valid_xwoba.sum()))
    if coverage<.85 or report["known_batted_ball_terminal"]<.85*report["batted_ball_terminal"]:
        return None,report
    states=d.loc[d.balls.isin([0,1,2,3]) & d.strikes.isin([0,1,2]),PA_KEYS+["balls","strikes"]].drop_duplicates()
    states=states.merge(observed,on=PA_KEYS,validate="many_to_one")
    values=states.groupby(["balls","strikes"]).terminal_proxy.agg(["size","mean"]).reset_index()
    if len(values)!=12 or values["size"].min()<50:
        return None,report
    return values,report

def transition_reward(d,values):
    lookup=values.set_index(["balls","strikes"])["mean"]
    def get(b,s):
        return pd.Series(lookup.reindex(pd.MultiIndex.from_arrays([b,s])).to_numpy(),index=d.index)
    base=get(d.balls,d.strikes)
    after=terminal_proxy(d)
    ball=d.description.isin(["ball","blocked_ball"]) & d.balls.lt(3)
    strike=d.description.isin(WHIFF|{"called_strike","foul"}) & d.strikes.lt(2)
    foul=d.description.eq("foul") & d.strikes.eq(2)
    after.loc[ball]=get(d.balls+1,d.strikes).loc[ball]
    after.loc[strike]=get(d.balls,d.strikes+1).loc[strike]
    after.loc[foul]=base.loc[foul]
    return after-base

def utility_model(train):
    enc=OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1,max_categories=64)
    enc.fit(train[CATEGORICAL])
    numeric=[c for c in FEATURES if c not in CATEGORICAL]
    def transform(d):
        return np.column_stack([enc.transform(d[CATEGORICAL]),d[numeric].to_numpy(dtype=float)])
    model=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,min_samples_leaf=100,learning_rate=.08,
        l2_regularization=2,categorical_features=list(range(len(CATEGORICAL))),early_stopping=False,random_state=817)
    model.fit(transform(train),train.reward)
    return lambda d:model.predict(transform(d))

def summarize(frame,tool,column,mask):
    g=frame.loc[mask].groupby(["season","batter"]).agg(n=(column,"size"),games=("game_pk","nunique"),raw=(column,"mean")).reset_index()
    g["skill"]=g.raw*g.n/(g.n+100)
    g["qualified"]=g.n.ge(150)&g.games.ge(20)
    g["tool"]=tool
    return g

def decision_experiment(frame):
    train=frame.loc[frame.season.eq(2024)]
    context=train.loc[train.valid_context].assign(target=lambda d:d.swing.astype(int))
    predict=histogram(context)
    future=frame.loc[frame.valid_context & frame.season.isin([2025,2026])].copy()
    future["swing_probability"]=predict(future)
    future["swing_residual"]=future.swing.astype(int)-future.swing_probability
    future["avoidance"]=-future.swing_residual
    results=[summarize(future,"attack","swing_residual",~future.outside),
             summarize(future,"chase","avoidance",future.outside)]
    values,report=count_values(train)
    utility_rows=[]; validation=[]; action_validation=[]
    for y,g in future.groupby("season"):
        for name,p in [("training_mean",np.full(len(g),context.target.mean())),("histogram",g.swing_probability.to_numpy())]:
            validation.append(dict(season=int(y),model=name,**evaluate_model(g.swing.astype(int),p)))
    if values is not None:
        context=context.assign(reward=transition_reward(context,values)).dropna(subset=["reward"])
        report["utility_training_rows"]=len(context)
        for action in [False,True]:
            if context.swing.eq(action).sum()<100:
                raise ValueError("Insufficient action utility sample")
        swing_model=utility_model(context.loc[context.swing])
        take_model=utility_model(context.loc[~context.swing])
        swing_reward=swing_model(future)
        take_reward=take_model(future)
        advantage=swing_reward-take_reward
        future["reward_prediction"]=np.where(future.swing,swing_reward,take_reward)
        baseline=context.groupby(["balls","strikes","swing"]).reward.mean()
        future["reward_baseline"]=baseline.reindex(pd.MultiIndex.from_frame(future[["balls","strikes","swing"]])).to_numpy()
        future["decision_value"]=future.swing_residual*advantage
        future["advantage"]=advantage
        future["choice_regret"]=np.where(future.swing,np.maximum(-advantage,0),np.maximum(advantage,0))
        results.append(summarize(future,"decision","decision_value",pd.Series(True,index=future.index)))
        for y,g in future.groupby("season"):
            actual=transition_reward(g,values)
            for action,z in g.assign(actual_reward=actual).dropna(subset=["actual_reward","reward_baseline"]).groupby("swing"):
                for name,column in [("count_action_mean","reward_baseline"),("histogram","reward_prediction")]:
                    e=z[column]-z.actual_reward
                    action_validation.append(dict(season=int(y),swing=bool(action),model=name,n=len(z),
                        mae=e.abs().mean(),rmse=np.sqrt((e**2).mean()),bias=e.mean()))
            for label,z in g.assign(actual_reward=actual).groupby("outside"):
                utility_rows.append(dict(season=int(y),outside=bool(label),n=len(z),mean_advantage=z.advantage.mean(),
                    positive_swing_advantage=z.advantage.gt(0).mean(),mean_choice_regret=z.choice_regret.mean(),
                    mean_adjusted_decision=z.decision_value.mean(),observed_reward_coverage=z.actual_reward.notna().mean()))
    report["utility_status"]="AVAILABLE_EXPERIMENTAL" if values is not None else "UNAVAILABLE_INSUFFICIENT_TERMINAL_PROXY_COVERAGE"
    players=pd.concat(results,ignore_index=True)
    refs=players.loc[players.qualified & players.season.eq(2025)].groupby("tool").skill.agg(["size","mean",lambda x:x.std(ddof=0)]).reset_index()
    refs.columns=["tool","reference_n","reference_mean","reference_sd"]
    players=players.merge(refs,on="tool",how="left",validate="many_to_one")
    valid=players.qualified & players.reference_n.ge(30)&players.reference_sd.gt(0)
    players["grade"]=(50+10*(players.skill-players.reference_mean)/players.reference_sd).clip(20,80).where(valid)
    rows=[]
    for t,g in players.loc[valid].groupby("tool"):
        a=g.loc[g.season.eq(2025)].set_index("batter")
        b=g.loc[g.season.eq(2026)].set_index("batter")
        joined=a[["skill"]].join(b[["raw"]],how="inner")
        rows.append(dict(tool=t,n=len(joined),spearman=joined.skill.corr(joined.raw,method="spearman")))
    return dict(decision_players=players,decision_reference=refs,decision_persistence=pd.DataFrame(rows),
                decision_utility=pd.DataFrame(utility_rows),swing_model_validation=pd.DataFrame(validation),utility_action_validation=pd.DataFrame(action_validation),count_values=values if values is not None else pd.DataFrame()),report

def benchmark_decisions(players,benchmark):
    wide=players.loc[players.grade.notna()].pivot(index=["season","batter"],columns="tool",values="skill").reset_index()
    targets=["unintentional_bb_rate","k_avoidance","avg","iso"]
    b=benchmark[["season","batter","discipline"]+targets].rename(columns={"discipline":"original_chase"})
    d=wide.merge(b,on=["season","batter"],validate="one_to_one")
    preds=["original_chase"]+[v for v in ["chase","attack","decision"] if v in d]
    rows=[]
    for year,g in d.groupby("season"):
        for target in targets:
            z=g.dropna(subset=preds+[target])
            for pred in preds:
                rows.append(dict(season=int(year),predictor=pred,target=target,n=len(z),
                                 spearman=z[pred].corr(z[target],method="spearman") if len(z)>=30 else np.nan))
    return pd.DataFrame(rows)

def main():
    p=ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("data/htg_inputs_refreshed"))
    p.add_argument("--benchmark",type=Path,required=True)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    b=verified_table(a.benchmark,"benchmark_players.csv")
    raw=load_inputs(a.input)
    frame=harmonize(raw)
    del raw
    tables,report=decision_experiment(frame)
    tables["decision_benchmarks"]=benchmark_decisions(tables["decision_players"],b)
    dest=a.out or Path("hitter_tool_grading_outputs")/datetime.now(timezone.utc).strftime("decision_%Y%m%dT%H%M%S_%fZ")
    dest.mkdir(parents=True,exist_ok=False)
    for name,t in tables.items():
        t.to_csv(dest/f"{name}.csv",index=False)
    (dest/"manifest.json").write_text(json.dumps(dict(status="EXPLORATORY_NOT_INDEPENDENT_HOLDOUT",utility_audit=report,
        benchmark_manifest_sha256=file_hash(a.benchmark/"manifest.json"),refresh_manifest_sha256=file_hash(a.input/"refresh_manifest.json"),
        notes=["Attack is residual in-zone swing propensity, not necessarily good decision-making. Chase is residual outside-zone avoidance from the shared propensity model.",
               "Decision is observed-action minus population propensity times estimated swing-minus-take utility; observational contrast, not causal or official run value.",
               "Terminal proxy uses tracked xwOBA on contact, fixed 0.70 ordinary walk, zero strikeout. Inferred terminals, missing outcomes, bunt and dropped-third-strike limitations apply.",
               "All models and count state values fit on 2024. No use of evaluation outcomes in predicted utility or propensity; no production grade changes."],
        outputs={f.name:file_hash(f) for f in dest.glob("*.csv")}),indent=2),encoding="utf-8")
    print(dest)
    print(json.dumps(report,indent=2))
    for n in ["decision_reference","decision_persistence","decision_benchmarks","decision_utility","utility_action_validation","swing_model_validation"]:
        print(tables[n].to_string(index=False))

if __name__=="__main__":
    main()
