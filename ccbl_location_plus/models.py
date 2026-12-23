"""The five original configurations, with the original algorithms and settings, plus train-only Location+ scaling."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .reconcile import SHAPE

CONTEXT = ["PitchType", "Count", "BatterHand", "PitcherHand", "Season", "Park"]
LOCATION = ["PlateLocSide", "PlateLocHeight"]
ZONE = ["InZone", "PlateLocSide", "PlateLocHeight", "LocSide2", "LocHeight2", "LocInteraction"]
XGB = dict(objective="reg:squarederror", n_estimators=450, learning_rate=0.035, max_depth=4, min_child_weight=20, subsample=0.80, colsample_bytree=0.85, reg_alpha=0.05, reg_lambda=2.0,
           random_state=42, n_jobs=-1, tree_method="hist")
MEAN, CTX, RIDGE, LOC, FULL = NAMES = ["Training mean", "Context only", "Polynomial location (ridge)", "Location XGBoost", "Location + shape XGBoost"]


def add_location_features(df):
    x, z = df["PlateLocSide"], df["PlateLocHeight"]
    return df.assign(InZone=(x.between(-.83, .83) & z.between(1.5, 3.5)).astype(int), LocSide2=x ** 2, LocHeight2=z ** 2, LocInteraction=x * z)


def pipeline(numeric, model):
    parts = [("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric)] if numeric else []
    parts.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))]), CONTEXT))
    return Pipeline([("prep", ColumnTransformer(parts, remainder="drop")), ("model", model)])


def configurations(shape):
    from xgboost import XGBRegressor
    return {CTX: (CONTEXT, lambda: pipeline([], XGBRegressor(**XGB))), RIDGE: (CONTEXT + ZONE, lambda: pipeline(ZONE, Ridge(alpha=10.0))),
            LOC: (CONTEXT + LOCATION, lambda: pipeline(LOCATION, XGBRegressor(**XGB))), FULL: (CONTEXT + LOCATION + shape, lambda: pipeline(LOCATION + shape, XGBRegressor(**XGB)))}


def fit_predict(train, y, test):
    """Fit everything on `train`; return test predictions, train-scaled Location+, and the scaling used."""
    shape = [c for c in SHAPE if c in train]
    out = {MEAN: np.full(len(test), float(np.mean(y)))}
    fitted = {}
    for name, (features, factory) in configurations(shape).items():
        fitted[name] = factory().fit(train[features], y)
        out[name] = fitted[name].predict(test[features])
    value = lambda d: fitted[CTX].predict(d[CONTEXT]) - fitted[LOC].predict(d[CONTEXT + LOCATION])
    v = value(train)
    centre, spread = float(np.mean(v)), float(np.std(v))
    out = pd.DataFrame(out, index=test.index)
    out["Location+"] = 100 + 15 * (out[CTX] - out[LOC] - centre) / spread
    return out, {"TrainMeanValue": centre, "TrainSDValue": spread}
