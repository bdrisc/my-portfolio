# CCBL Location+

Phase 1 of a revision to the [original Location+ notebook](../Location%2B_v2.ipynb), which is unchanged. This phase corrects the data, targets and evaluation. It does not change the algorithms, hyperparameters or score formula.

**Status: awaiting independent review. No real-data results from the corrected model are published here yet.**

- [Methodology and audit](PHASE1_METHODOLOGY.md)
- Raw TrackMan data, identifiers and predictions are private and are never written inside this repository.

| File | Purpose |
|---|---|
| `reconcile.py` | Columns, games, seasons, duplicates, pitch labels |
| `plate_appearances.py` | Event definitions, count sequences, plate appearance checks |
| `references.py` | Event weights and train-only count references |
| `models.py` | The five original configurations and train-only scaling |
| `evaluate.py` | Metrics, one-change-at-a-time comparisons, game bootstrap |
| `pipeline.py` | The full local run |
| `audit.py` | Reviewed audit of the original notebook, and the privacy check on shared output |
| `tests/`, `synthetic.py` | Tests on made-up data |

From the repository root, with Python 3.13:

```text
python -m pip install -r ccbl_location_plus/requirements.txt
python -m unittest discover -s ccbl_location_plus/tests -t .
python -m ccbl_location_plus --data "<workbook.xlsx>" --saved-workbook "<LocationPlus_v2.xlsx>" --out "<folder outside the repository>"
```

`share/` receives aggregates that passed the identifier scan. `private/` receives everything else. Running again with the same `--out` reuses finished fits and the frozen folds.
