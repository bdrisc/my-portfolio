# Phase 1 methodology and audit

## What the audit found

Source: the sanitized real-data audit of December 2026 (114,410 rows, workbook SHA-256 `acf2a68d...`).

| Finding | Evidence | Correction |
|---|---|---|
| Count references used held-out games | Targets moved 0.0021 runs on average, 0.0099 at most | References fitted on training games only |
| The forward test scored 2026 with 2026 weights | Targets moved 0.0105 on average, 0.175 at most | 2025 weights and references frozen |
| One blank field changed how every plate appearance was identified | The run used the last-resort method; 156 of its plate appearances had two or more batters | Positions checked game by game |
| Six games were pasted twice, often with differences | 1,409 repeats: 93 identical, 1,316 different, mostly in fielder positions and times | Differences classified by whether they matter |
| Some rows are shifted sideways | 14 rows have the league name in the stadium column | Recovered only with matching evidence, otherwise excluded |
| Season sources disagreed on 17,604 rows | At least 30 rows had a bare number read as a 1970 date; the local run separates the rest | Only valid dates count as evidence |
| Run values did not add up in 351 plate appearances | 255 also had a broken count sequence | Rebuilt if confirmed, otherwise excluded |

**The missing pitch.** The saved run has 111,432 pitches and the current workbook gives 111,431. The difference is one 2025 pitch that ended a plate appearance with an out and no longer has a terminal event. Its `PitchCall`, `PlayResult`, `KorBB` and count are unchanged, so an earlier guess that `PlayResult` had been edited was wrong. The remaining candidates are a changed `OutsOnPlay` or a changed plate appearance position. The Phase 2 report shows the pitch's current state.

## Data rules

**Second copies of columns (`.1`)** fill blanks only when the row's two PitchUIDs agree. They never override a value.

**Games.** Rows are grouped by GameUID. A row whose GameID is malformed is recovered only if a known GameID sits in a neighboring column, the date matches, and HomeTeam matches.

**Season** needs the date and the GameID year to agree, or one of them with no valid date against it.

**Duplicates.** The last copy is kept.

- Blanks are completed from the other copy.
- Conflicting events are settled only if exactly one version fits the surrounding counts.
- Conflicting pitch labels make the label unusable but not the plate appearance.
- Any other conflict in a field the model uses excludes the plate appearance.

**Plate appearances** must run from pitch 1 to n, start 0-0, follow legal counts and end with one event. A wrong count is rebuilt from the pitch calls only when the final count, or a recorded walk or strikeout, confirms the result. A single change of batter is accepted as a substitution. Targets are built before pitches are dropped for missing features.

**Pitch labels** use the manual tag, then the operator tag, then the automatic tag. Blank and Undefined fall through; an explicit Other does not. Unresolved labels are excluded.

**Locations** must be within 5 ft of center and between -2 and 7 ft high. Negative heights are kept; exact (0, 0) is rejected.

Each workbook row gets one primary reason, in a fixed order. Overlapping flags are reported separately.

## Event rules

| Event | Treatment |
|---|---|
| Error, fielder's choice, sacrifice fly | Out |
| Strikeout with a stolen base, caught stealing or error | Out |
| Two-strike foul recorded as a strikeout | Out |
| Sacrifice bunt (identified by hit type), intentional walk, interference | Plate appearance excluded |
| Hit by pitch also recorded as a walk, fewer than 3 balls | Hit by pitch, because a walk was impossible |
| Same, with 3 balls | Excluded: ball four and hit batter cannot be told apart |
| Ball in play with no result | Excluded, never assumed an out |
| Other contradictions between call, result and count | Excluded |
| Plate appearance ended by a runner, or otherwise incomplete | Excluded from training and primary results; scored as a sensitivity check |

## Targets and models

A pitch's target is the run value after it minus the run value before it. Positive favors the batter. Count values are the average outcome of plate appearances that reached each count, shrunk toward the two-season average with a prior of 200, as before.

| Specification | References | Weights | Events | Sample |
|---|---|---|---|---|
| S0 | All games (leaky) | Season-specific | Original | Original |
| S1 | Training games | Season-specific | Original | Original |
| S2 | Training games | 2025 for both | Original | Original |
| S3 | Training games | 2025 for both | Corrected | Original, less excluded events |
| **S4 (primary)** | Training games | 2025 for both | Corrected | Reconciled |
| S5 | Training games | Season-specific | Corrected | Reconciled |
| F0 | All games (leaky) | Season-specific | Original | Original |
| **F4 (primary forward)** | 2025 only | 2025 for both | Corrected | Reconciled |

Each step changes one thing. On pitches common to both steps, the report separates the change in target, the change in predictions, and the change in sample. **RMSE on different targets is not a measure of improvement.**

Folds are created once from the original sample, saved privately and reused everywhere, because 332 games tie on pitch count.

Season-specific weights are retrospective: each season's constants include its held-out games. The 2025 weights were available before 2026 only if they were final by then. **2026 has been examined before, so F4 is a forward check, not an untouched holdout.**

Intervals resample whole games 2,000 times with both models' errors paired. They hold the fitted models fixed.

## Location+ score

`100 + 15 x (V - mean of V) / SD of V`, where V is expected run value from context alone minus expected run value with location added.

- **Higher is better for the pitcher.**
- **100** means the location helped as much as the average training pitch, given pitch type, count, hands, season and park.
- The mean and SD come from training pitches only. They use the models' predictions on those same pitches, which could have compressed held-out scores. It did not: held-out SDs were 14.7 to 15.5 against a training SD of 15.

## Results

Actual XGBoost, 109,552 eligible pitches, 400 games. All required checks passed; the largest baseline difference from the saved notebook was 0.0010, in the shape model's forward R2.

| Model | Grouped CV RMSE | Grouped CV R2 | Forward 2026 RMSE | Forward 2026 R2 |
|---|---:|---:|---:|---:|
| Training mean | 0.21315 | 0.0000 | 0.21106 | 0.0000 |
| Context only | 0.21333 | -0.0018 | 0.21137 | -0.0029 |
| Polynomial location | 0.20983 | 0.0308 | 0.20776 | 0.0310 |
| **Location XGBoost** | **0.20648** | **0.0616** | **0.20463** | **0.0600** |
| Location + shape XGBoost | 0.20670 | 0.0596 | 0.20498 | 0.0568 |

Removing the leak did not lower measured accuracy. R2 is lower than in the original mainly because 2025 weights change what is being predicted. Adding pitch shape made predictions slightly worse in both tests.

All 20 hit batters also recorded as walks came with 3 balls, so all 20 were excluded.

## Limitations

1. The original package versions were never recorded, so a small baseline difference is expected.
2. The event weights come from a third-party app with no dated copy. How they treat errors, sacrifices and intentional walks is unconfirmed.
3. Excluded plate appearances are not random; very short or oddly recorded ones are more likely to be dropped.
4. Some sacrifices tagged as ground balls may be bunts. They stay as outs and are counted.
5. Unknown handedness remains a category, as in the original.
6. A single wrong batter name at the start or end of a plate appearance looks like a substitution.
7. Folds separate games, not pitchers, so the same pitcher can appear in training and evaluation.
