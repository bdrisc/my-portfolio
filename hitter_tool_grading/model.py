"""Fixed-reference hitter skill profiles; no post-outcome predictors or invented measurements."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

VERSION = "HTG-v2.0-experimental"
# Deliberate project convention: foul tips are whiffs; bunts and pitchouts excluded.
CONTACT = {"foul", "hit_into_play", "hit_into_play_no_out", "hit_into_play_score"}
WHIFF = {"swinging_strike", "swinging_strike_blocked", "foul_tip"}
TAKE = {"ball", "blocked_ball", "called_strike"}
NORMAL = CONTACT | WHIFF | TAKE
BIP = {"hit_into_play", "hit_into_play_no_out", "hit_into_play_score"}
KEY = ["game_pk", "at_bat_number", "pitch_number"]
REQUIRED = KEY + ["game_date", "game_type", "batter", "description", "pitch_type",
                  "stand", "p_throws", "balls", "strikes", "plate_x", "plate_z",
                  "sz_top", "sz_bot", "release_speed", "launch_speed", "launch_speed_angle"]
OPTIONAL = ["bat_speed", "estimated_woba_using_speedangle", "des"]
CATEGORICAL = ["pitch_type", "stand", "p_throws", "count"]
BASE_NUMERIC = ["release_speed"]
LOCATION_NUMERIC = ["plate_x_signed", "height_norm", "abs_x", "height_sq", "x_sq", "x_height"]
FEATURES = CATEGORICAL + BASE_NUMERIC + LOCATION_NUMERIC
TOOLS = {
    "contact": "Hit / contact skill proxy",
    "discipline": "Discipline / chase avoidance",
    "raw_power": "Raw impact proxy (EV90)",
    "game_power": "Game impact proxy (Barrel%)",
    "run": "Running speed (Sprint Speed)",
}

@dataclass(frozen=True)
class Config:
    train_through: int = 2024
    reference_year: int = 2025
    evaluation_year: int = 2026
    min_reference_players: int = 30
    min_games: int = 20
    min_swings: int = 150
    min_chase_opportunities: int = 150
    min_bip: int = 100
    min_sprint_runs: int = 10
    residual_prior: float = 100.0
    bootstrap_draws: int = 200
    seed: int = 817

    def __post_init__(self):
        if not self.train_through < self.reference_year < self.evaluation_year:
            raise ValueError("Require training < reference < evaluation season.")
        if min(self.min_reference_players, self.min_games, self.min_swings,
               self.min_chase_opportunities, self.min_bip, self.min_sprint_runs) < 1:
            raise ValueError("Minimum sample sizes must be positive.")
        if self.min_reference_players < 2 or self.residual_prior < 0 or self.bootstrap_draws < 0:
            raise ValueError("Invalid reference, prior, or bootstrap settings.")

def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p, low_memory=False)

def unique_integer(series: pd.Series, label: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any() or (numeric <= 0).any() or (numeric % 1 != 0).any():
        raise ValueError(f"Invalid positive integer identifier: {label}")
    return numeric.astype("int64")

def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing = sorted(set(REQUIRED) - set(raw.columns))
    if missing:
        raise ValueError(f"Required Statcast columns missing: {missing}")
    original_rows = len(raw)
    x = raw.loc[raw.game_type.eq("R"), REQUIRED + [c for c in OPTIONAL if c in raw]].copy()
    for c in OPTIONAL:
        if c not in x:
            x[c] = np.nan
    x["description"] = x.description.astype("string").str.strip().str.lower()
    excluded_descriptions = x.loc[~x.description.isin(NORMAL), "description"].fillna("<missing>").value_counts().to_dict()
    x = x.loc[x.description.isin(NORMAL)].copy()
    bunt = x.des.astype("string").str.contains(r"\bbunts?\b|\bbunting\b", case=False, regex=True, na=False)
    bunt_count = int(bunt.sum())
    x = x.loc[~bunt].copy()
    for c in KEY + ["batter"]:
        x[c] = unique_integer(x[c], c)
    before = len(x)
    x = x.drop_duplicates()
    if x.duplicated(KEY).any():
        raise ValueError("Conflicting duplicate pitch keys; reconcile sources before scoring.")
    duplicates = before - len(x)
    x["date"] = pd.to_datetime(x.game_date, errors="coerce")
    if x.date.isna().any():
        raise ValueError("Invalid game dates in eligible rows.")
    x["season"] = x.date.dt.year.astype(int)
    if x.groupby("game_pk").season.nunique().gt(1).any():
        raise ValueError("Game identifier belongs to multiple seasons.")
    for c in ["balls", "strikes", "plate_x", "plate_z", "sz_top", "sz_bot",
              "release_speed", "launch_speed", "launch_speed_angle", "bat_speed",
              "estimated_woba_using_speedangle"]:
        x[c] = pd.to_numeric(x[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    x["swing"] = x.description.isin(CONTACT | WHIFF)
    x["contact_outcome"] = x.description.isin(CONTACT).astype(int)
    x["bip"] = x.description.isin(BIP)
    # Geometric CENTER of ball, not Savant Zone%; 2026 ABS boundaries differ.
    valid_location = (x.plate_x.abs().le(3) & x.plate_z.between(-1, 7)
                      & x.sz_top.between(2, 5) & x.sz_bot.between(.5, 3)
                      & (x.sz_top - x.sz_bot).between(.5, 3))
    x["valid_location"] = valid_location
    x["outside"] = valid_location & ((x.plate_x.abs() > 17/24) |
                                      (x.plate_z < x.sz_bot) | (x.plate_z > x.sz_top))
    x["plate_x_signed"] = x.plate_x * np.where(x.stand.eq("L"), -1, 1)
    x["height_norm"] = (x.plate_z - x.sz_bot) / (x.sz_top - x.sz_bot)
    x["abs_x"] = x.plate_x_signed.abs()
    x["height_sq"] = (x.height_norm - .5)**2
    x["x_sq"] = x.plate_x_signed**2
    x["x_height"] = x.plate_x_signed * (x.height_norm - .5)
    balls = x.balls.where(x.balls.isin([0,1,2,3])).astype("Int64")
    strikes = x.strikes.where(x.strikes.isin([0,1,2])).astype("Int64")
    x["count"] = balls.astype("string") + "-" + strikes.astype("string")
    x["valid_context"] = (valid_location & x.balls.isin([0,1,2,3]) & x.strikes.isin([0,1,2])
                          & x.stand.isin(["L", "R"]) & x.p_throws.isin(["L", "R"])
                          & x.pitch_type.notna() & x.pitch_type.astype(str).str.strip().ne("")
                          & x.release_speed.between(40, 110))
    x["valid_context"] = x.valid_context.fillna(False)
    x["valid_ev"] = x.bip & x.launch_speed.between(0, 130)
    x["valid_barrel"] = x.valid_ev & x.launch_speed_angle.isin([1,2,3,4,5,6])
    x["barrel"] = x.launch_speed_angle.eq(6).astype(int)
    x["valid_bat_speed"] = x.swing & x.bat_speed.between(10, 100)
    x["valid_xwoba"] = x.bip & x.estimated_woba_using_speedangle.between(0, 3)
    x = x.sort_values(KEY).reset_index(drop=True)
    audit = dict(raw_rows=original_rows, regular_rows=int(raw.game_type.eq("R").sum()),
                 excluded_descriptions={str(k): int(v) for k,v in excluded_descriptions.items()},
                 excluded_text_bunts=bunt_count, exact_duplicates_removed=int(duplicates),
                 retained_rows=len(x), location_available=int(valid_location.sum()),
                 context_available=int(x.valid_context.sum()),
                 measured_ev_rows=int(x.valid_ev.sum()), classified_barrel_rows=int(x.valid_barrel.sum()),
                 bat_tracking_available=int(x.valid_bat_speed.sum()), text_bunt_field_available="des" in raw)
    return x, audit

def coverage_table(x: pd.DataFrame) -> pd.DataFrame:
    return (x.assign(month=x.date.dt.strftime("%Y-%m"))
            .groupby(["season", "month"], as_index=False)
            .agg(rows=("game_pk","size"), games=("game_pk","nunique"),
                 batters=("batter","nunique"), first_date=("date","min"), last_date=("date","max"),
                 context_rows=("valid_context","sum"), tracked_ev=("valid_ev","sum"),
                 barrel_rows=("valid_barrel","sum"), tracked_swing_speed=("valid_bat_speed","sum")))

def eligible(x: pd.DataFrame, tool: str) -> pd.DataFrame:
    if tool == "contact":
        return x.loc[x.valid_context & x.swing].assign(target=lambda d: d.contact_outcome)
    if tool == "discipline":
        return x.loc[x.valid_context & x.outside].assign(target=lambda d: d.swing.astype(int))
    raise ValueError(tool)

def fit_classifier(d: pd.DataFrame, use_location: bool) -> Pipeline:
    numeric = BASE_NUMERIC + (LOCATION_NUMERIC if use_location else [])
    transform = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    pipe = Pipeline([("features",transform), ("model",LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs"))])
    if len(d) < 10 or d.target.nunique() != 2:
        raise ValueError("Training sample needs both outcomes and at least 10 rows.")
    pipe.fit(d[CATEGORICAL + numeric], d.target)
    return pipe

def evaluate_model(y, pred) -> dict:
    return dict(n=len(y), observed=float(np.mean(y)), predicted=float(np.mean(pred)),
                brier=float(brier_score_loss(y,pred)), log_loss=float(log_loss(y,pred,labels=[0,1])),
                auc=float(roc_auc_score(y,pred)) if len(np.unique(y)) == 2 else np.nan)

def context_scores(x: pd.DataFrame, cfg: Config):
    """Fit only on seasons <= cutoff; reference and evaluation never influence fit."""
    metric_rows, calibration_rows, results = [], [], {}
    for tool in ["contact", "discipline"]:
        d = eligible(x, tool)
        train = d.loc[d.season.le(cfg.train_through)]
        baseline = float(train.target.mean())
        context = fit_classifier(train, False)
        full = fit_classifier(train, True)
        part = d.loc[d.season.isin([cfg.reference_year, cfg.evaluation_year])].copy()
        if not {cfg.reference_year,cfg.evaluation_year}.issubset(part.season.unique()):
            raise ValueError(f"No eligible {tool} observations in one or both scoring seasons.")
        part["expected"] = full.predict_proba(part[FEATURES])[:,1]
        part["value"] = part.target - part.expected if tool == "contact" else part.expected - part.target
        for season, group in part.groupby("season"):
            y = group.target.to_numpy()
            for name, p in [("training mean",np.full(len(group),baseline)),
                            ("pitch context",context.predict_proba(group[CATEGORICAL+BASE_NUMERIC])[:,1]),
                            ("context + location",group.expected.to_numpy())]:
                metric_rows.append(dict(tool=tool,season=int(season),model=name,**evaluate_model(y,p)))
                bins = np.minimum((p*10).astype(int),9)
                for b in sorted(set(bins)):
                    mask = bins == b
                    calibration_rows.append(dict(tool=tool,season=int(season),model=name,bin=int(b),
                                                 n=int(mask.sum()),predicted=float(p[mask].mean()),
                                                 observed=float(y[mask].mean())))
        results[tool] = part
    return results, pd.DataFrame(metric_rows), pd.DataFrame(calibration_rows)

def read_sprint(path: str | Path | None) -> pd.DataFrame:
    cols = ["season","batter","sprint_speed","competitive_runs"]
    if path is None:
        return pd.DataFrame(columns=cols)
    d = read_table(path)
    if missing := sorted(set(cols) - set(d)):
        raise ValueError(f"Sprint input missing {missing}; normalize the official leaderboard first.")
    d = d[cols].copy()
    for c in ["season","batter"]:
        d[c] = unique_integer(d[c], c)
    if d.duplicated(["season","batter"]).any():
        raise ValueError("Duplicate Sprint Speed player-seasons.")
    for c in ["sprint_speed","competitive_runs"]:
        d[c] = pd.to_numeric(d[c],errors="coerce")
    if not d.sprint_speed.between(10, 40).all() or not (
        d.competitive_runs.ge(0) & d.competitive_runs.mod(1).eq(0) & np.isfinite(d.competitive_runs)).all():
        raise ValueError("Invalid measured sprint speed or competitive-run count.")
    return d

def summarize(tool: str, group: pd.DataFrame, cfg: Config) -> dict:
    n, games = len(group), group.game_pk.nunique()
    obs = exp = np.nan
    if tool in ("contact","discipline"):
        obs, exp = float(group.target.mean()), float(group.expected.mean())
        raw = float(group.value.mean())
        value = raw * n / (n + cfg.residual_prior)
        minimum = cfg.min_swings if tool == "contact" else cfg.min_chase_opportunities
    elif tool == "raw_power":
        raw = value = float(group.value.quantile(.9))
        minimum = cfg.min_bip
    else:
        raw = value = float(group.value.mean())
        minimum = cfg.min_bip
    qualified = n >= minimum and games >= cfg.min_games
    low = high = np.nan
    if qualified and cfg.bootstrap_draws > 0 and games >= 2:
        # Resample complete games, not individual pitches. Intervals condition on
        # the fitted model, frozen reference, and original shrinkage weight.
        rng = np.random.default_rng(cfg.seed + int(group.batter.iloc[0]) + int(group.season.iloc[0]))
        samples = [g.value.to_numpy() for _,g in group.groupby("game_pk",sort=True)]
        counts = np.array([len(v) for v in samples])
        sums = np.array([v.sum() for v in samples])
        inds = rng.integers(0,len(samples),size=(cfg.bootstrap_draws,len(samples)))
        if tool == "raw_power":
            draws = np.array([np.quantile(np.concatenate([samples[i] for i in idx]),.9) for idx in inds])
        else:
            draws = sums[inds].sum(axis=1)/counts[inds].sum(axis=1)
            if tool in ("contact","discipline"):
                draws *= n / (n + cfg.residual_prior)
        low, high = np.quantile(draws, [.025,.975])
    return dict(n=int(n),games=int(games),raw_value=raw,skill_value=value,observed=obs,expected=exp,
                eligible=bool(qualified),value_low=low,value_high=high,
                eligible_reason="eligible" if qualified else "insufficient opportunities or games")

def player_metrics(x: pd.DataFrame, scores: dict, sprint: pd.DataFrame, cfg: Config):
    p = x.loc[x.season.isin([cfg.reference_year,cfg.evaluation_year])]
    metrics = {**scores, "raw_power":p.loc[p.valid_ev].assign(value=lambda d:d.launch_speed),
               "game_power":p.loc[p.valid_barrel].assign(value=lambda d:d.barrel)}
    rows=[]
    for tool, frame in metrics.items():
        for (year,batter),group in frame.groupby(["season","batter"],sort=True):
            rows.append(dict(season=int(year),batter=int(batter),tool=tool,**summarize(tool,group,cfg)))
    for r in sprint.loc[sprint.season.isin([cfg.reference_year,cfg.evaluation_year])].itertuples(index=False):
        qualified = r.competitive_runs >= cfg.min_sprint_runs
        rows.append(dict(season=int(r.season),batter=int(r.batter),tool="run",n=int(r.competitive_runs),
                         games=np.nan,raw_value=r.sprint_speed,skill_value=r.sprint_speed,
                         observed=np.nan,expected=np.nan,eligible=bool(qualified),
                         value_low=np.nan,value_high=np.nan,
                         eligible_reason="eligible" if qualified else "insufficient competitive runs"))
    # Explicit missing rows for the same population; no imputation of grades.
    universe = p[["season","batter"]].drop_duplicates()
    existing = pd.DataFrame(rows)
    scaffold = universe.merge(pd.DataFrame({"tool":list(TOOLS)}),how="cross")
    result = scaffold.merge(existing,how="left",on=["season","batter","tool"],validate="one_to_one")
    result["eligible"] = result.eligible.eq(True)
    result["n"] = result.n.fillna(0).astype(int)
    result["eligible_reason"] = result.eligible_reason.fillna("no eligible measurement")
    return result

def grade_metrics(metrics: pd.DataFrame, cfg: Config):
    reference = metrics.loc[metrics.season.eq(cfg.reference_year) & metrics.eligible]
    refs=[]
    for tool in TOOLS:
        sample=reference.loc[reference.tool.eq(tool),"skill_value"].dropna()
        mean,sd=float(sample.mean()),float(sample.std(ddof=0))
        valid = len(sample)>=cfg.min_reference_players and np.isfinite(sd) and sd>1e-12
        refs.append(dict(tool=tool,reference_year=cfg.reference_year,reference_n=len(sample),
                         reference_mean=mean,reference_sd=sd,reference_valid=bool(valid)))
    refs=pd.DataFrame(refs)
    out=metrics.merge(refs,on="tool",validate="many_to_one")
    valid=out.eligible & out.reference_valid
    for col,dest in [("skill_value","grade"),("value_low","grade_low"),("value_high","grade_high")]:
        out[dest]=np.nan
        out.loc[valid,dest]=(50+10*(out.loc[valid,col]-out.loc[valid,"reference_mean"])/out.loc[valid,"reference_sd"]).clip(20,80)
    out.loc[out.eligible & ~out.reference_valid,"eligible_reason"]="insufficient or degenerate reference population"
    out["grade_available"]=valid
    return out, refs

def supporting(x: pd.DataFrame, cfg: Config):
    rows=[]
    for (season,batter),g in x.loc[x.season.isin([cfg.reference_year,cfg.evaluation_year])].groupby(["season","batter"]):
        swing=g.loc[g.swing]; out=g.loc[g.outside]; ev=g.loc[g.valid_ev]; bat=g.loc[g.valid_bat_speed]; w=g.loc[g.valid_xwoba]
        rows.append(dict(season=season,batter=batter,pitches=len(g),games=g.game_pk.nunique(),
                         recognized_swings=len(swing),contact_rate=swing.contact_outcome.mean(),
                         located_outside_pitches=len(out),chase_rate=out.swing.mean(),
                         context_eligible_swings=int((g.swing & g.valid_context).sum()),
                         context_eligible_outside=int((g.outside & g.valid_context).sum()),
                         tracked_bip=len(ev),hard_hit_rate=ev.launch_speed.ge(95).mean(),
                         bat_speed_n=len(bat),mean_measured_bat_speed=bat.bat_speed.mean(),
                         xwobacon_n=len(w),xwobacon=w.estimated_woba_using_speedangle.mean()))
    return pd.DataFrame(rows)

def stability(grades: pd.DataFrame,cfg: Config):
    rows=[]
    for tool,g in grades.loc[grades.grade_available].groupby("tool"):
        a=g[g.season.eq(cfg.reference_year)].set_index("batter")
        b=g[g.season.eq(cfg.evaluation_year)].set_index("batter")
        pair=a[["raw_value","skill_value"]].join(b[["raw_value","skill_value"]],how="inner",lsuffix="_ref",rsuffix="_eval")
        if len(pair)==0: continue
        # All comparisons target the SAME later-season raw measurement.
        # For adjusted rates, also compare the unadjusted observed rates vs later observed.
        target=pair.raw_value_eval
        for name,col in [("unshrunk metric","raw_value_ref"),("scoring metric","skill_value_ref")]:
            rows.append(dict(tool=tool,n=len(pair),predictor=name,target="later unshrunk metric",
                             rank_correlation=pair[col].corr(target,method="spearman") if len(pair)>=3 else np.nan))
        if tool in ("contact","discipline"):
            observed=a.observed.reindex(pair.index) * (1 if tool=="contact" else -1)
            for name, vector in [("unadjusted observed rate (or reversed chase)",observed),
                                 ("adjusted scoring metric",pair.skill_value_ref)]:
                rows.append(dict(tool=tool,n=len(pair),predictor=name,target="later unshrunk metric",
                                 rank_correlation=vector.corr(target,method="spearman") if len(pair)>=3 else np.nan))
    return pd.DataFrame(rows,columns=["tool","n","predictor","target","rank_correlation"])

def model_gates(validation: pd.DataFrame, cfg: Config):
    rows=[]
    for tool in ("contact","discipline"):
        for year in (cfg.reference_year,cfg.evaluation_year):
            v=validation.query("tool == @tool and season == @year").set_index("model")
            full=v.loc["context + location"]
            simple=v.loc[["training mean","pitch context"]]
            gain_brier=float(simple.brier.min()-full.brier)
            gain_ll=float(simple.log_loss.min()-full.log_loss)
            rows.append(dict(tool=tool,season=year,brier_gain_vs_best_simple=gain_brier,
                             log_loss_gain_vs_best_simple=gain_ll,
                             passed=bool(gain_brier>0 and gain_ll>0),
                             rule="both gains must be positive; point estimates only"))
    return pd.DataFrame(rows)

def run(raw: pd.DataFrame, sprint: pd.DataFrame, cfg: Config=Config()):
    x,audit=prepare(raw)
    if not {cfg.reference_year,cfg.evaluation_year}.issubset(x.season.unique()) or not x.season.le(cfg.train_through).any():
        raise ValueError("Supply separate earlier training, reference, and evaluation seasons.")
    x=x.loc[x.season.le(cfg.train_through) | x.season.isin([cfg.reference_year,cfg.evaluation_year])].copy()
    scores,validation,calibration=context_scores(x,cfg)
    metrics=player_metrics(x,scores,sprint,cfg)
    grades,refs=grade_metrics(metrics,cfg)
    gates=model_gates(validation,cfg)
    grades["publication_status"]="EXPERIMENTAL — coverage review required"
    for tool in ("contact","discipline"):
        if not gates.query("tool == @tool").passed.all():
            grades.loc[grades.tool.eq(tool),"publication_status"]="DIAGNOSTIC ONLY — probability baseline gate failed"
    grades.loc[~grades.grade_available,"publication_status"]="UNAVAILABLE"
    return dict(grades=grades,reference=refs,validation=validation,calibration=calibration,gates=gates,
                coverage=coverage_table(x),
                coverage_games=x.groupby(["season","game_pk"],as_index=False).agg(rows=("game_pk","size"),
                    first_date=("date","min"),last_date=("date","max"),context_rows=("valid_context","sum"),
                    tracked_ev=("valid_ev","sum")),supporting=supporting(x,cfg),stability=stability(grades,cfg),
                audit=audit,config=asdict(cfg))

def file_hash(path: str | Path):
    h=sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def export(result: dict, dest: Path, source_paths: list, synthetic: bool=False):
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=False)
    for key,value in result.items():
        if isinstance(value,pd.DataFrame): value.to_csv(dest/f"{key}.csv",index=False)
    manifest=dict(version=VERSION,status="SYNTHETIC DEMO ONLY" if synthetic else "EXPERIMENTAL — source completeness and validation require review",
                  python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,sklearn=sklearn.__version__,
                  config=result["config"],audit=result["audit"],
                  input_hashes=[dict(name=Path(p).name,sha256=file_hash(p)) for p in source_paths],
                  outputs={p.name:file_hash(p) for p in sorted(dest.glob("*.csv"))})
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
    return manifest
