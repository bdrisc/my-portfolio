# Phase 2 validation

Location+ is tested as it stands. Nothing here refits, tunes or rescales the model; every pitch score comes from saved Phase 1 predictions.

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

## Limits

1. A summer season is short. The report states the smallest correlation the main test could detect; a null result above that size is informative, below it is not.
2. The strike zone does not adjust for batter height.
3. Pitchers who appear early and late in the season are not a random sample.
4. Later run value depends on hitters and defense as well as the pitcher.
5. Reliability means a grade repeats. It does not show the grade is right.
