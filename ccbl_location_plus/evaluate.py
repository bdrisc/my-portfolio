"""Metrics, controlled comparisons and game-level paired bootstrap."""
import numpy as np
import pandas as pd

from .models import CTX, FULL, LOC, MEAN, NAMES, RIDGE

PAIRS = [(LOC, MEAN), (LOC, CTX), (LOC, RIDGE), (FULL, LOC)]


def metrics(y, p):
    e = np.asarray(y, float) - np.asarray(p, float)
    y = np.asarray(y, float)
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())), "R2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum())}


def score(label, y, pred, games):
    pred, games = pred.loc[y.index], games.loc[y.index]
    return pd.DataFrame([{"Specification": label, "Model": m, **metrics(y, pred[m]), "Pitches": len(y), "Games": int(games.nunique())} for m in NAMES])


def bootstrap(label, y, pred, games, draws=2000, seed=42):
    """Resample whole games, keeping both models' errors on the same pitches together. Models are not refitted."""
    pred, games = pred.loc[y.index], games.loc[y.index]
    g = pd.factorize(games)[0]
    n = g.max() + 1
    total = lambda v: np.bincount(g, weights=np.asarray(v, float), minlength=n)
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    count, sy, syy = w @ total(np.ones(len(y))), w @ total(y), w @ total(np.asarray(y, float) ** 2)
    sst = syy - sy ** 2 / count
    sums = {m: (w @ total((y - pred[m]) ** 2), w @ total((y - pred[m]).abs())) for m in NAMES}
    rows = []
    for a, b in PAIRS:
        pa, pb = metrics(y, pred[a]), metrics(y, pred[b])
        d = {"RMSE": np.sqrt(sums[a][0] / count) - np.sqrt(sums[b][0] / count), "MAE": (sums[a][1] - sums[b][1]) / count, "R2": (sums[b][0] - sums[a][0]) / sst}
        for k, v in d.items():
            lo, hi = np.percentile(v, [2.5, 97.5])
            rows.append({"Specification": label, "Comparison": f"{a} minus {b}", "Metric": k, "Difference": pa[k] - pb[k], "Low95": float(lo), "High95": float(hi)})
    return pd.DataFrame(rows)


def transition(label, a, b, games):
    """One change at a time, on pitches both specifications can score. Reuses fitted predictions."""
    ix = a["y"].index.intersection(b["y"].index)
    ya, yb = a["y"][ix], b["y"][ix]
    rows = []
    for m in NAMES:
        old, defn, new = metrics(ya, a["pred"].loc[ix, m]), metrics(yb, a["pred"].loc[ix, m]), metrics(yb, b["pred"].loc[ix, m])
        own = metrics(b["y"], b["pred"].loc[b["y"].index, m])
        rows.append({"Change": label, "Model": m, "CommonPitches": len(ix), "OnlyBefore": len(a["y"]) - len(ix), "OnlyAfter": len(b["y"]) - len(ix), "RMSE before": old["RMSE"], "RMSE target effect": defn["RMSE"] - old["RMSE"],
                     "RMSE prediction effect": new["RMSE"] - defn["RMSE"], "RMSE sample effect": own["RMSE"] - new["RMSE"], "RMSE after": own["RMSE"],
                     "R2 before": old["R2"], "R2 target effect": defn["R2"] - old["R2"], "R2 prediction effect": new["R2"] - defn["R2"], "R2 sample effect": own["R2"] - new["R2"], "R2 after": own["R2"]})
    d = yb - ya
    target = {"Change": label, "CommonPitches": len(ix), "MeanAbsTargetChange": float(d.abs().mean()), "MaxAbsTargetChange": float(d.abs().max()), "TargetsChangedOver0.05": int(d.abs().gt(.05).sum()), "TargetCorrelation": float(ya.corr(yb))}
    return pd.DataFrame(rows), target
