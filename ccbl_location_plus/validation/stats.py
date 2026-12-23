"""Game-level resampling, reliability and small interpretable regressions."""
import numpy as np
import pandas as pd

MIN_PITCHES, MIN_GAMES, MIN_PITCHERS = 1000, 30, 5


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else np.nan


def subgroup(y, model, context, games, draws=1000, seed=42):
    """Location model against context-only, on the same pitches, resampling whole games."""
    g = pd.factorize(games)[0]
    n = g.max() + 1
    y, a, c = (np.asarray(v, float) for v in (y, model, context))
    per = lambda v: np.bincount(g, weights=v, minlength=n)
    k, sa, sc = per(np.ones(len(y))), per((y - a) ** 2), per((y - c) ** 2)
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    keep = (w @ k) > 0
    w = w[keep]
    skill = 100 * (1 - (w @ sa) / (w @ sc))
    slope = np.polyfit(a, y, 1)[0] if a.std() > 0 else np.nan
    return {"Pitches": len(y), "Games": n, "RMSE": float(np.sqrt(sa.sum() / len(y))), "RMSE context only": float(np.sqrt(sc.sum() / len(y))), "Error reduction %": float(100 * (1 - sa.sum() / sc.sum())),
            "Low95": float(np.percentile(skill, 2.5)), "High95": float(np.percentile(skill, 97.5)), "Mean bias": float((a - y).mean()), "Calibration slope": float(slope)}


class Units:
    """Per-game sums for each unit (a pitcher, or a pitcher and pitch type)."""

    def __init__(self, unit, game, values, minimum=50):
        d = pd.DataFrame(np.asarray(values, float), columns=list(values.columns))
        d["_u"], d["_g"], d["_n"] = np.asarray(unit), np.asarray(game), 1.0
        t = d.groupby(["_u", "_g"], sort=True).sum()
        size, games = t["_n"].groupby("_u").transform("sum"), t["_n"].groupby("_u").transform("size")
        t = t[(size >= minimum) & (games >= 2)]
        self.metrics = list(values.columns)
        self.u, self.names = pd.factorize(t.index.get_level_values("_u"))
        self.n, self.sums = t["_n"].to_numpy(), t[self.metrics].to_numpy()
        self.total = np.bincount(self.u, weights=self.n, minlength=len(self.names))
        self.games = np.bincount(self.u, minlength=len(self.names))

    def halves(self, rng):
        """Each unit's games are shuffled and dealt alternately into two halves; no game is split."""
        order = np.lexsort((rng.random(len(self.u)), self.u))
        start = np.r_[0, np.cumsum(self.games)[:-1]]
        rank = np.empty(len(order), int)
        rank[order] = np.arange(len(order)) - start[self.u[order]]
        half = (rank + rng.integers(0, 2, len(self.names))[self.u]) % 2
        out = []
        for h in (0, 1):
            m = half == h
            n = np.bincount(self.u[m], weights=self.n[m], minlength=len(self.names))
            s = np.stack([np.bincount(self.u[m], weights=self.sums[m, j], minlength=len(self.names)) for j in range(len(self.metrics))], 1)
            out.append((n, s / np.where(n > 0, n, np.nan)[:, None]))
        return out


def components(na, a, nb, b):
    """Between-unit variance from the covariance of halves; noise per pitch (game clustering included) from their difference."""
    ok = (na >= 10) & (nb >= 10)
    na, a, nb, b = na[ok], a[ok], nb[ok], b[ok]
    if ok.sum() < 3:
        return np.nan, np.nan, np.nan, int(ok.sum())
    return corr(a, b), float(np.cov(a, b)[0, 1]), float(np.mean((a - b) ** 2 / (1 / na + 1 / nb))), int(ok.sum())


def reliability(units, splits=200, seed=42):
    """Averages over random game splits; intervals resample units, each draw using a different split."""
    rng = np.random.default_rng(seed)
    point = {m: [] for m in units.metrics}
    boot = {m: [] for m in units.metrics}
    for _ in range(splits):
        (na, a), (nb, b) = units.halves(rng)
        pick = rng.integers(0, len(units.names), len(units.names))
        for j, m in enumerate(units.metrics):
            point[m].append(components(na, a[:, j], nb, b[:, j]))
            boot[m].append(components(na[pick], a[pick, j], nb[pick], b[pick, j]))
    out = {}
    for m in units.metrics:
        r, t, s, k = np.nanmean(np.array(point[m], float), 0)
        rb = np.array(boot[m], float)
        sb = lambda x: 2 * x / (1 + x)
        lo, hi = np.nanpercentile(rb[:, 0], [2.5, 97.5])
        out[m] = {"units": int(round(k)), "r": r, "sb": sb(r), "sb_low": sb(lo), "sb_high": sb(hi), "tau2": max(t, 0.0), "sigma2": s, "boot": np.c_[np.maximum(rb[:, 1], 0), rb[:, 2]]}
    return out


def curve(fit, n):
    n = np.asarray(n, float)
    f = lambda t, s: t / (t + s / n)
    band = np.array([f(t, s) for t, s in fit["boot"] if np.isfinite(s)])
    return f(fit["tau2"], fit["sigma2"]), *np.nanpercentile(band, [2.5, 97.5], axis=0)


def pitches_needed(fit, level):
    """Pitches at which estimated reliability reaches `level`, with a 95% interval. inf means never supported."""
    k = level / (1 - level)
    with np.errstate(divide="ignore"):
        point = k * fit["sigma2"] / fit["tau2"] if fit["tau2"] > 0 else np.inf
        b = np.where(fit["boot"][:, 0] > 0, k * fit["boot"][:, 1] / np.where(fit["boot"][:, 0] > 0, fit["boot"][:, 0], 1), np.inf)
    b = b[~np.isnan(b)]
    return float(point), float(np.quantile(b, .025, method="lower")), float(np.quantile(b, .975, method="higher"))


def grades(units, metric, fit, centre, draws=1000, seed=42):
    """Mean, game-bootstrap interval, a noise floor for units with few games, and shrinkage toward `centre`."""
    j = units.metrics.index(metric)
    rng = np.random.default_rng(seed)
    rows = []
    for i, name in enumerate(units.names):
        m = units.u == i
        n, s = units.n[m], units.sums[m, j]
        w = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=draws)
        b = (w @ s) / (w @ n)
        mean, total = s.sum() / n.sum(), n.sum()
        se = max(float(b.std(ddof=1)), float(np.sqrt(fit["sigma2"] / total)))
        rel = fit["tau2"] / (fit["tau2"] + se ** 2) if fit["tau2"] > 0 else 0.0
        c = centre[name] if isinstance(centre, dict) else centre
        rows.append({"Unit": name, "Pitches": int(total), "Games": len(n), "Mean": mean, "BootLow95": np.percentile(b, 2.5), "BootHigh95": np.percentile(b, 97.5), "SE": se, "Low95": mean - 1.96 * se, "High95": mean + 1.96 * se,
                     "Reliability": rel, "Stabilized": c + rel * (mean - c), "StabilizedLow95": c + rel * (mean - c) - 1.96 * np.sqrt(rel) * se, "StabilizedHigh95": c + rel * (mean - c) + 1.96 * np.sqrt(rel) * se})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- pitcher-level regression
def wls(X, y, w):
    r = np.sqrt(w)
    return np.linalg.lstsq(X * r[:, None], y * r, rcond=None)[0]


def leave_one_out(X, y, w):
    """Prediction for each pitcher from a fit on all the others (closed form)."""
    A = np.linalg.pinv(X.T @ (X * w[:, None]))
    fit = X @ A @ (X.T @ (w * y))
    h = np.einsum("ij,jk,ik->i", X, A, X) * w
    return y - (y - fit) / (1 - h)


def design(t, cols):
    z = t[cols].to_numpy(float) if cols else np.empty((len(t), 0))
    z = (z - z.mean(0)) / np.where(z.std(0) > 0, z.std(0), 1)
    return np.c_[np.ones(len(t)), z]


def nested(t, outcome, weight, models, compare, draws=2000, seed=42):
    """Leave-one-pitcher-out error for each model, and the change from adding a predictor. Pitchers are the resampling unit."""
    y, w = t[outcome].to_numpy(float), t[weight].to_numpy(float)
    e = {k: (y - leave_one_out(design(t, c), y, w)) ** 2 * w for k, c in models.items()}
    base = e["Intercept only"]
    rows = [{"Model": k, "Pitchers": len(t), "Held-out R2": float(1 - v.sum() / base.sum()), "Held-out weighted RMSE": float(np.sqrt(v.sum() / w.sum()))} for k, v in e.items()]
    pick = np.random.default_rng(seed).integers(0, len(t), (draws, len(t)))
    tests = []
    for small, big, added in compare:
        d = (e[small][pick].sum(1) - e[big][pick].sum(1)) / base[pick].sum(1)
        X = design(t, models[big])
        j = 1 + models[big].index(added)
        beta = wls(X, y, w)[j]
        b = np.array([wls(X[p], y[p], w[p])[j] for p in pick])
        tests.append({"Added": added, "To": small, "Pitchers": len(t), "Coefficient per SD": float(beta), "Low95": float(np.percentile(b, 2.5)), "High95": float(np.percentile(b, 97.5)),
                      "Gain in held-out R2": float((e[small].sum() - e[big].sum()) / base.sum()), "Gain Low95": float(np.percentile(d, 2.5)), "Gain High95": float(np.percentile(d, 97.5))})
    return pd.DataFrame(rows), pd.DataFrame(tests)


def correlation(a, b, draws=2000, seed=42):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pick = np.random.default_rng(seed).integers(0, len(a), (draws, len(a)))
    r = [corr(a[p], b[p]) for p in pick]
    rank = lambda v: pd.Series(v).rank().to_numpy()
    return {"Pearson": corr(a, b), "Low95": float(np.nanpercentile(r, 2.5)), "High95": float(np.nanpercentile(r, 97.5)), "Spearman": corr(rank(a), rank(b))}
