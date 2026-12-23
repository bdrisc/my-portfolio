# Workflow

Run everything from the repository root with Python 3.13. Every output folder must be outside the repository.

## Commands

```text
# 1. Corrected model. The only step that fits pitch models.
python -m ccbl_location_plus --data "<workbook.xlsx>" --saved-workbook "<LocationPlus_v2.xlsx>" --out "<phase 1 folder>"

# 2. Validation from the saved predictions
python -m ccbl_location_plus.validation --data "<workbook.xlsx>" --phase1 "<phase 1 folder>" --out "<new folder>"

# 3. Private reports from the saved predictions
python -m ccbl_location_plus.reports --data "<workbook.xlsx>" --phase1 "<phase 1 folder>" --out "<reports folder>" --pitcher "First Last"
```

Report options:

| Option | Use |
|---|---|
| `--pitcher "First Last"` | One pitcher |
| `--team FAL_COM` | Every pitcher on a team with 50 or more pitches (`--minimum` changes this) |
| `--season 2025` | The 2025 season, using scores from held out games. The default is 2026 |
| `--logo-left`, `--logo-right` | Image files for the top corners |
| `--heatmaps` | League heatmaps, with no player identified |
| `--example FILE.png` | The simulated example. Needs no data |

The first report run prepares every grade and saves it in the reports folder. Later runs reuse it. Report grades use the same functions, minimums and seeds as the validation.

Steps 2 and 3 never fit a pitch model. Repeating step 1 with the same `--out` reuses finished fits only while the `.py` files directly in `ccbl_location_plus/` are unchanged. The final reorganization changed one of them, so repeating step 1 on an older folder would refit the models. There is no need to do that: steps 2 and 3 read the saved predictions.

## Private and shared output

`share/` receives aggregates that passed the identifier scan. `private/` receives everything else. The scan reads text, not pictures, so look at any figure before publishing it. Reports name real players and always stay private.

## Files

| File | Purpose |
|---|---|
| `reconcile.py` | Columns, games, seasons, duplicates, pitch labels |
| `plate_appearances.py` | Event definitions, count sequences, plate appearance checks |
| `references.py` | Event weights and count references from training games |
| `models.py` | The five original configurations and scaling |
| `evaluate.py` | Metrics, comparisons and game bootstrap |
| `pipeline.py` | The full local run |
| `validation/` | Subgroups, reliability, location metrics, later performance, figures |
| `reports/` | Pitcher reports |
| `audit.py` | Audit of the original notebook and the identifier scan |
| `tests/`, `synthetic.py` | Tests on made up data |
