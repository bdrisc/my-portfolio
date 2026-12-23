"""Uses the installed xgboost, or a ridge stand-in so the pipeline logic can still be tested without it."""
import sys
import types
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[2] / "Location+_v2.ipynb"
STAND_IN = False
try:
    import xgboost  # noqa: F401
except ImportError:
    from sklearn.linear_model import Ridge
    STAND_IN = True

    class XGBRegressor(Ridge):
        def __init__(self, **k):
            super().__init__(alpha=5.0)

        def get_params(self, deep=True):
            return {}

    fake = types.ModuleType("xgboost")
    fake.XGBRegressor = XGBRegressor
    fake.__version__ = "ridge stand-in"
    sys.modules["xgboost"] = fake
