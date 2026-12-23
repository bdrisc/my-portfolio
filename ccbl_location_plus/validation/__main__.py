import argparse
import sys
from pathlib import Path

from .run import __doc__ as usage
from .run import run

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    p = argparse.ArgumentParser(prog="ccbl_location_plus.validation", description=usage)
    p.add_argument("--data", required=True)
    p.add_argument("--phase1", required=True)
    p.add_argument("--out", required=True)
    o = p.parse_args(argv)
    if not Path(o.data).is_file():
        raise SystemExit(f"File not found: {o.data}")
    out = Path(o.out).resolve()
    if out == ROOT or ROOT in out.parents:
        raise SystemExit("--out must be outside the repository: it receives private data.")
    return run(o.data, o.phase1, out)


if __name__ == "__main__":
    sys.exit(main())
