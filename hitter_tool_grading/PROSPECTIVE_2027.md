# 2027 prospective validation protocol (v1)

**Predeclared December 21, 2026.** This is a prospective test of the existing experimental statistical measurements, not an external scouting-grade comparison. Independent scouting validation is explicitly out of scope. No 2027 observations were available when this protocol was specified.

## Freeze and archive now

The exact consolidated candidate is `candidate_20261221T222521_379625Z`. The protocol JSON records its original manifest digest, all input/output digests, model split and scoring configuration. Keep the candidate output directory, all five historical input files (including the refresh manifest), the original Python environment and source code. Do not substitute a newly downloaded historical snapshot. No raw data are committed.

From the repository root:

```powershell
python -m hitter_tool_grading.prospective seal
```

This verifies all historical inputs and candidate artifacts against the predeclared hashes, checks the original Python/pandas/numpy/scikit-learn versions, deterministically refits both fixed architectures on **2024 only**, and reconstructs the 2025 reference means, SDs, qualification counts, every player-level point grade and skill value, and both models' 2025 probability diagnostics. Numeric replay tolerance is absolute 1e-8. It refuses to seal on mismatch. The seal records the fixed training-league zone, exact source code digests, package versions (including scipy/joblib/threadpoolctl) and local UTC seal timestamp. Preserve `data/htg_2027_lock/lock.json` and back up the environment and historical files securely. This is a reproducible refit lock, not serialized fitted model weights or an independent timestamp service. The seal deadline is March 1, 2027 UTC, safely before the planned evaluation; it does not permit post-deadline resealing as prospective.

No user-adjustable thresholds are exposed in the CLI. The original candidate, 2024-only model fitting, 2025 fixed reference, eligibility, residual prior, 200 game-bootstrap grade intervals, model hyperparameters and geometry are frozen. The historical replay omits bootstrap intervals because it verifies the fitted predictions and deterministic point estimates, not randomly sampled uncertainty summaries. Future scoring cannot refit on 2027 or change the 2025 anchors. The fixed 2026 grades are used only for player persistence.

## Future data and final evaluation

The confirmatory sample is **the entire 2027 MLB regular season**, not spring training, postseason, April or a midseason sample. No confirmatory interim tests or model modifications; if early-season work is performed separately, do not treat results influenced by it as independently selected. The full-season acquisition refuses unresolved official games and fewer than 2,300 completed regular-season games. The exact schedule comes from MLB, not a hard-coded expected total. Game presence does not certify pitch completeness.

After the regular season is final (and Sprint Speed leaderboards are available):

```powershell
python -m hitter_tool_grading.prospective acquire
```

Acquisition fetches daily official Statcast records (including trajectory fields) and season-level measured Sprint Speed. It saves resumable receipts, per-game row and physical-pitch counts (`game_counts.csv`), schedule, and checksums under separate 2027 paths. If acquisition fails, retain the cache but resolve discrepancies before retrying; never silently fill gaps.

Before scoring, inspect 2027 provider documentation and source quality, particularly whether reported `plate_x` and `plate_z` remain measured at the middle of the plate as in 2026. Review lowest per-game counts, missing keys, potential corrections, and any source/schema changes; game presence alone is not pitch completeness. Record source URLs, access dates, evidence of coordinate convention, reviewer assessment of pitch completeness and remaining issues in a local UTF-8 text file, e.g. `data/htg_2027_inputs/geometry_review.txt`. **Do not run the locked evaluation if the measurement convention is incompatible or uncertain.** The CLI requires this human evidence file and preserves its content and digest, but cannot authenticate the claims automatically. The predeclared 2027 geometry is the 2026 middle-to-front reconstruction plus the frozen 2024 league zone. If the provider changes the convention, do not silently substitute a different transform; close this version as not evaluable and explicitly register a subsequent protocol before inspecting any affected outcome results.

```powershell
python -m hitter_tool_grading.prospective evaluate --geometry-evidence data/htg_2027_inputs/geometry_review.txt
```

Default output: `hitter_tool_grading_outputs/prospective_2027_primary`. Existing output directories are never overwritten. Preserve the first completed outcome; a repeat is a reproducibility check, not another independent confirmation. No automatic publication or production promotion.

## Predeclared gates

These numerical tolerances are research design decisions, not universal industry standards. The former candidate passed point-estimate Brier/log-loss gates on inspected data; the 2027 test is stricter.

| Data gate | Minimum |
|---|---|
| Official final regular-season game/date IDs | Exact match; at least 2,300 games |
| Eligible-model context on retained rows | 97% |
| Complete six-field motion on recognized physical descriptions | 99% |
| Valid official classifications among measured eligible BIP | 99% |
| Valid EV among eligible BIP | 98% |
| Bunt-screening text present on recognized descriptions | 99% |
| 2027 Sprint Speed players matching retained Statcast batters | 300 |

Any failure produces a data-quality review manifest without grade/probability outputs (game-level quality CSV is still produced). No imputation or threshold relaxation. Motion validity and alignment exclusions are also reported; context eligibility is measured after reconstruction.

For **each** contact and chase model: both paired game-bootstrap 95% percentile interval lower bounds for Brier and log-loss gains (logistic minus histogram; 1,000 draws, seed 817) must exceed zero; primary ECE (ten equal-width bins) must be at most .03, absolute signed probability bias at most .025. Overall probability PASS requires both tools to pass. These are joint operational gates, not simultaneous coverage or proof of causal skill. Calibration, AUC, sample sizes, observed/predicted rates and subgroup diagnostics are retained. Failure is a valid result; do not tune on 2027 and report a rerun as independent. Any failed probability tool's grades are diagnostic only.

### Secondary diagnostics, not promotion gates

- All five grades with fixed reference and eligibility, per-tool population counts, distribution mean/SD and counts clipped at 20/80; uncertainty intervals conditional on the fixed model/reference, no aggregate Sprint Speed interval.
- Matched 2026→2027 player persistence (Spearman against later unshrunk metric), including adjusted and unadjusted observed contact/chase comparators; flag samples under 200 paired players, no arbitrary correlation pass threshold. This assesses repeatability, not scouting accuracy.
- Same-pitch strata by pitch type, count, matchup, month, velocity and zone margin, minimum 200 pitches. Flag negative Brier gain or increase in absolute calibration bias greater than .01. Specifically review 3–0 and previously sparse CS/FO pitch codes; overlapping strata are descriptive, not multiplicity-adjusted hypothesis tests.
- Report all qualification and coverage exclusions; impact and running are statistical measurements, not probability model gates or professional evaluator grades.

The five existing tools, no overall/defense/arm grade, and no projected future scouting grades remain unchanged. Independent scouting validation is intentionally excluded.
