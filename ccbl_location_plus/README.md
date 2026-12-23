# CCBL Location+

A revision of the [original Location+ notebook](../Location%2B_v2.ipynb), which is unchanged. Phase 1 corrects the data, targets and evaluation. Phase 2 validates the result. Neither changes the algorithms, hyperparameters or score formula.

**Status: Phase 1 is approved. Phase 2 is awaiting independent review.**

- [Phase 1 methodology and results](PHASE1_METHODOLOGY.md)
- [Phase 2 validation plan](PHASE2_VALIDATION.md)
- Raw TrackMan data, identifiers and predictions are private and are never written inside this repository.

| File | Purpose |
|---|---|
| `reconcile.py` | Columns, games, seasons, duplicates, pitch labels |
| `plate_appearances.py` | Event definitions, count sequences, plate appearance checks |
| `references.py` | Event weights and train-only count references |
| `models.py` | The five original configurations and train-only scaling |
| `evaluate.py` | Metrics, one-change-at-a-time comparisons, game bootstrap |
| `pipeline.py` | The full local run |
| `validation/` | Phase 2: subgroups, reliability, command metrics, later performance, figures |
| `audit.py` | Reviewed audit of the original notebook, and the privacy check on shared output |
| `tests/`, `synthetic.py` | Tests on made-up data |

From the repository root, with Python 3.13:

```text
python -m pip install -r ccbl_location_plus/requirements.txt
python -m unittest discover -s ccbl_location_plus/tests -t .
python -m ccbl_location_plus --data "<workbook.xlsx>" --saved-workbook "<LocationPlus_v2.xlsx>" --out "<folder outside the repository>"
python -m ccbl_location_plus.validation --data "<workbook.xlsx>" --phase1 "<that folder>" --out "<another new folder>"
```

`share/` receives aggregates that passed the identifier scan. `private/` receives everything else. Running again with the same `--out` reuses finished fits and the frozen folds. The second command fits no pitch-level model. Editing any `.py` file directly in this folder makes the next Phase 1 run refit everything; files under `validation/` do not.
