"""python -m ccbl_location_plus --data "<workbook.xlsx>" --saved-workbook "<LocationPlus_v2.xlsx>" --out "<folder outside the repo>"
Rerunning with the same --out reuses finished fits and the frozen folds."""
import argparse
import sys
from pathlib import Path

from .pipeline import run

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    p = argparse.ArgumentParser(prog="ccbl_location_plus", description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--saved-workbook")
    p.add_argument("--notebook", default=str(Path(__file__).with_name("Location+_v2.ipynb")))
    p.add_argument("--bootstrap-draws", type=int, default=2000)
    o = p.parse_args(argv)
    for f in filter(None, (o.data, o.saved_workbook, o.notebook)):
        if not Path(f).is_file():
            raise SystemExit(f"File not found: {f}")
    out = Path(o.out).resolve()
    if out == ROOT or ROOT in out.parents:
        raise SystemExit("--out must be outside the repository: it receives private data.")
    try:
        import xgboost  # noqa: F401
    except ImportError:
        raise SystemExit("xgboost is not installed in this Python environment.")
    return run(o.data, o.notebook, out, o.saved_workbook, o.bootstrap_draws)


if __name__ == "__main__":
    sys.exit(main())
