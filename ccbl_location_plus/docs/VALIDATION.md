# Validation

Location+ is tested as it stands. Nothing here refits, tunes or rescales the model; every pitch score comes from the saved predictions of the [corrected model](METHODOLOGY.md).

## Which scores are used

| Season | Source | What it can support |
|---|---|---|
| 2026 | Model trained only on 2025 | Reliability, grades and forecasting within 2026 |
| 2025 | Cross-validation on held-out games | Description only, because those models also trained on 2026 games |

2026 was examined during earlier work, so it is not an untouched test set.

## Methods

**Subgroups.** Season, pitch type, each hand, and count. Each group shows coverage, error against the context-only model on the same pitches, calibration slope, and an interval from resampling whole games. Groups under 1,000 pitches or 30 games are marked insufficient. Groups with under 5 pitchers are withheld for privacy. Intervals are not adjusted for the number of groups.

**Reliability.** Each pitcher's games are split at random into two halves, 200 times. The agreement between halves gives true spread between pitchers and noise per pitch, which give a reliability curve and the pitches needed for 0.50 and 0.70. Pitch-type grades are first centered on the league mean of the type.

**Command metrics.** The zone is fixed: 0.83 ft either side of center, 1.5 to 3.5 ft high. Distance is the larger of the horizontal and vertical distance from center, in half-zone units.

| Metric | Distance |
|---|---|
| Zone% | up to 1 |
| Heart% | up to 0.67 |
| Edge% | 0.67 to 1.33 |
| Chase% | 1.33 to 2 |
| Waste% | over 2 |

Walk rate uses valid plate appearances only, without intentional walks. **None of these, Location+ included, knows where the pitcher was aiming.** They describe location quality, not command of an intended target.

**Later performance.** Each pitcher's 2026 games are cut in time order at half of his pitches. Early games supply predictors and later games supply outcomes.

- **Main test, set before any result was seen:** does early Location+ add to Zone%, Heart%, Edge% and Chase% in predicting later run value allowed, among pitchers with 50 or more pitches on each side?
- **Secondary:** walk rate, a 100-pitch minimum, one calendar cutoff for everyone, and adding the pitcher's earlier results.
- Models are weighted linear regressions, scored on pitchers left out of the fit. Intervals resample pitchers.

**Grade uncertainty.** Games are resampled within pitcher. The standard error is never allowed below the league-wide noise estimate, because a few similar games can look falsely precise. Stabilized grades are pulled toward average by their reliability.

**Pitcher identity.** When two copies of a pitch name different pitchers, it is kept only if the same team's previous and next undisputed pitches in that game agree on one of the names. Otherwise it is left out of every pitcher result.

## Results

All status checks passed and no pitch model was fitted. Brackets are 95% intervals.

### Accuracy and calibration

| | Held out games | Forward 2026 |
|---|---:|---:|
| Squared error reduction against context only | 6.3% (5.9 to 6.7) | 6.3% (5.7 to 6.9) |
| Calibration slope | 1.06 | 1.03 |

![Calibration](figures/calibration.png)

The reduction was positive in every subgroup with enough data. It was largest on 3-0 (26% on held out games) and smallest on 0-2 (1.2%) and 0-1 (2.3%). Calibration was weakest in the same two counts, with slopes of 0.77 on 0-2 and 0.76 on 0-1. A linear correction did not help, so none is applied.

### Reliability

| Minimum pitches | 2026 | 2025 |
|---|---:|---:|
| 50 | 0.47 (0.28 to 0.63) | 0.44 |
| 100 | 0.58 | 0.49 |
| 150 | 0.66 | 0.51 |
| 200 | 0.67 | 0.63 |
| 300 | 0.80 (0.54 to 0.91) | 0.69 |

![Reliability curves](figures/reliability_curves.png)

| 2026 | Pitches for 0.50 | Pitches for 0.70 |
|---|---:|---:|
| Pitcher | 145 (80 to 340) | 335 (180 to 790) |
| Pitcher and pitch type | 85 (55 to 145) | 195 (125 to 340) |

Pitch types with 25 or more pitches (600 units) had a reliability of 0.39. Only 18 units reached the size needed for 0.70, so ranking pitch types is not supported.

**Recommended minimums.** Pitchers: 150 pitches to report a grade with its interval, 350 to compare or rank. Pitch types: 100 to report with an interval, no ranking.

| Pitches | Typical 95% margin |
|---|---:|
| 50 to 99 | 4.6 |
| 100 to 149 | 3.3 |
| 150 to 199 | 2.8 |
| 200 to 299 | 2.4 |
| 300 or more | 1.9 |

Of the pitchers with 300 or more pitches, 16% were clearly above or below average. Among 34 pitchers matched across seasons, the year to year correlation was 0.21 (-0.05 to 0.45).

### Location metrics

| Metric | Reliability | Correlation with Location+, same pitches |
|---|---:|---:|
| Location+ | 0.47 | |
| Waste% | 0.42 | -0.70 |
| Zone% | 0.36 | 0.76 |
| Chase% | 0.21 | -0.52 |
| Heart% | 0.11 | 0.62 |
| Edge% | 0.04 | 0.51 |

The reliability intervals overlap. The correlation with walk rate was -0.63. Average Location+ by region was 109.5 in the heart, 107.0 on the edge, 89.2 in the chase region and 78.4 in the waste region.

![Location metrics](figures/command_metric_comparison.png)

### Later performance

**Location+ did not predict later run value.** Among 177 pitchers, adding early Location+ to the four location shares gave a coefficient of -0.19 per standard deviation (-0.75 to 0.38) and changed held out R2 by -0.009 (-0.024 to 0.005). The smallest correlation this test could reliably detect was about 0.21, so a weaker relationship cannot be ruled out.

Early Location+ was related to later walk rate (r = -0.34), but it added nothing beyond the location shares or the pitcher's own earlier walk rate (r = 0.36).

This is why Location+ is presented as an evaluation of pitch location and not as a forecast.

### Sensitivity

Grades using only manual pitch labels correlated at 0.995 or higher with the primary grades, and grades including incomplete plate appearances at 0.999 or higher. Fifteen eligible pitches whose copies named different pitchers were left out of every pitcher result.

## Limits

1. A summer season is short. The report states the smallest correlation the main test could detect; a null result above that size is informative, below it is not.
2. The strike zone does not adjust for batter height.
3. Pitchers who appear early and late in the season are not a random sample.
4. Later run value depends on hitters and defense as well as the pitcher.
5. Reliability means a grade repeats. It does not show the grade is right.
