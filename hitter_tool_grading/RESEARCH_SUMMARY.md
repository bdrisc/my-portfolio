# Statcast Hitter Tool Grading | Retrospective research results

**Brendan Driscoll — December 21, 2026**

**Experimental candidate, not a validated scouting system.** The objective is to separate measurable hitter skills on a familiar 20–80 scale while preserving their distinct opportunity denominators and uncertainty. The grades describe MLB performance relative to a fixed reference, not future potential.

## Data integrity and time design

- 2024 model training; qualified 2025 hitters anchor each grade; 2026 retrospective evaluation. The later season informed architecture investigation and is not an untouched holdout.
- 2,119,115 retained records after preprocessing. The source snapshot was reconciled to all expected regular-season game IDs (2,429 / 2,430 / 2,429); this alone does not certify every pitch.
- The original 2025/26 caches lacked trajectory fields and official contact classifications. Refreshing Savant records restored official classification and trajectory inputs rather than inventing them. In the two daily probes, fresh-only keys were automatic balls/strikes, demonstrating why game coverage is not pitch completeness.
- The 2026 measurement convention shifted. Frozen training-league zone bounds and estimated front-plane coordinates provide a common geometric convention. Coordinate reconstruction is a constant-acceleration estimate, not observed historical ground truth.
- All 13 consolidated run outputs supplied for review matched SHA-256 digests in the candidate manifest. No full local pitch dataset or full leaderboard is committed here.

## Measurement definitions

| Skill | Grade quantity | Important limitation |
|---|---|---|
| Bat-to-ball | Shrunken observed-minus-expected contact | Not the full hit tool |
| Chase avoidance | Shrunken expected-minus-observed swing outside fixed zone | Not complete swing decision quality |
| Raw impact proxy | EV90 on eligible nonbunt measured contact | Not isolated raw physical power |
| Game impact proxy | Official barrel rate on eligible classified nonbunt contact | Conditional on making contact, not power projection |
| Running speed | Measured Sprint Speed | Not baserunning value |

50 is the qualified 2025 reference mean and 10 grade points are one reference SD before clipping at 20 and 80. Contact/chase require 150 opportunities and 20 games; impact requires 100 qualifying contact events and 20 games; running requires 10 competitive runs. Unavailable grades remain unavailable. The residual prior is 100 opportunities. No overall grade is computed.

## Model results

Models use 2024 training data only. Comparisons below use common eligible pitches. The fixed histogram gradient-boosting candidate improves Brier and log loss in both later seasons.

| Tool | Season | Evaluation n | Brier logistic → histogram | Log loss logistic → histogram | AUC logistic → histogram |
|---|---:|---:|---|---|---|
| Contact | 2025 | 336,252 | .15457 → .15026 | .48083 → .46798 | .74314 → .76268 |
| Contact | 2026 | 336,971 | .15432 → .14992 | .47978 → .46695 | .74396 → .76409 |
| Chase | 2025 | 409,254 | .16823 → .15269 | .50509 → .46226 | .79473 → .83339 |
| Chase | 2026 | 399,740 | .16822 → .15246 | .50443 → .46120 | .79288 → .83271 |

All four comparative probability gates passed and the earlier paired game-bootstrap gain intervals excluded zero. Calibration did not uniformly improve: ECE changes were −.00281 / +.00241 for contact in 2025/26 and +.00184 / +.00095 for chase. Brier improved in 91/91 contact strata and 85/89 chase strata (overlapping groups, not independent trials). Exceptions were 2025 CS and FO pitch codes and 3–0 counts, and 2026 3–0 counts. The latter count showed approximately 1.3 percentage points of increased absolute calibration bias in both seasons. These are flagged for future locked evaluation.

## Player-level evidence

| Skill | 2025 qualified | 2026 qualified | Matched players | 2025 scoring metric vs. 2026 unshrunk metric (Spearman) |
|---|---:|---:|---:|---:|
| Contact | 481 | 494 | 375 | .836 |
| Chase avoidance | 507 | 502 | 389 | .821 |
| EV90 | 387 | 398 | 295 | .873 |
| Barrel% | 387 | 398 | 295 | .770 |
| Sprint Speed | 579 | 567 | 441 | .935 |

387 and 398 hitters qualify across all five measures in 2025 and 2026 respectively. Cross-season persistence conditions on matched qualified players and fixed fitted models; it is not a prospective validation.

The prior benchmark compared measured grades with official MLB hitting aggregates and Savant leaderboards. All 785 qualified 2025/26 hitter-season barrel **counts** matched the official leaderboard; the deliberately narrower nonbunt classified rate denominator is distinct from official BBE (779/795 all-BBE counts matched exactly; maximum difference two events). Official aggregate barrel rates and our game impact proxy are therefore related but not identical constructs.

The 2026 EV90 proxy correlated .882 with official bat speed, versus .716 for game impact. Game impact correlated .804 with HR/PA and .782 with ISO, versus .608 and .598 for EV90. These are descriptive construct checks on the preceding experiment (the three impact/speed grades were unchanged in consolidation); they share underlying MLB performance data and cannot establish human scouting-grade validity. Unadjusted contact and chase rates also correlated more strongly with K avoidance and unintentional walk rate than their adjusted predecessors; context adjustment has a different target and is not proven universally superior.

### Example profiles, 2026

Selected illustrative profiles, rounded from the consolidated output. These are not rankings or historical scouting reports.

| Hitter | Contact | Chase avoidance | EV90 | Barrel% | Run |
|---|---:|---:|---:|---:|---:|
| Aaron Judge | 38 | 55 | 71 | 78 | 45 |
| Luis Arraez | 78 | 45 | 21 | 33 | 46 |
| Steven Kwan | 73 | 70 | 20 | 32 | 52 |
| Juan Soto | 50 | 67 | 58 | 63 | 37 |
| Shohei Ohtani | 40 | 48 | 66 | 68 | 53 |
| Bobby Witt Jr. | 55 | 44 | 61 | 56 | 70 |
| Elly De La Cruz | 46 | 58 | 71 | 68 | 58 |
| Kyle Schwarber | 35 | 59 | 65 | 66 | 37 |

The [Aaron Judge report](examples/aaron_judge_2026.html) includes actual opportunity counts and approximate game-bootstrap intervals (200 draws conditional on fixed model/reference). Sprint Speed has no interval because only the aggregate was supplied. Judge's contact score describes performance on swings relative to expected contact, not his overall hitting ability. His decision utility estimate is supplemental, not a causal or comprehensive judgment.

## Remaining work and release criteria

- The candidate, geometry, reference, features, eligibility, prior and architecture were frozen on December 21, 2026 using the [predeclared 2027 prospective protocol](PROSPECTIVE_2027.md). The historical replay passed. Reassess calibration, matched-pitch probability gains, player persistence and flagged 3–0/sparse-pitch strata on the full unseen 2027 season.
- Independent scouting-grade benchmarking is intentionally outside the project scope; statistical validation does not establish equivalence with evaluator grades.
- The attack and modeled swing/take utility research is supplemental: it uses a fixed count-state outcome proxy and observational action contrasts, not causal counterfactual values. The primary chase grade remains narrower.
- Running speed is not fielding or baserunning skill. Defense, arm, overall grades and future projections are outside scope.

## Reproducibility

See the [technical workflow](TECHNICAL_WORKFLOW.md) for acquisition, measurement diagnostics, benchmarking and consolidated candidate commands. The [notebook](../Grading_Statcast.ipynb) reads the consolidated run, verifies output checksums, and displays the diagnostics and selected player profiles without refitting or silently falling back to synthetic data. Run ID: `candidate_20261221T222521_379625Z`. The sample report is the verified output from that run.
