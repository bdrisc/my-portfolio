# Technical workflow for Statcast Hitter Tool Grading

**Brendan Driscoll | Baseball Operations & Analytics**

The project asks how much we can describe separate hitter skills from public tracking, without passing off a statistical index as a scouting verdict. Its output is five independently interpretable, fixed-reference 20–80 grades — not a whole-player projection or a replacement for an evaluator.

This guide preserves the order of the original experiments and their commands. The final candidate passed its historical replay and was sealed on December 21, 2026. See the [project overview](README.md) for the current model, [research findings](RESEARCH_SUMMARY.md) for results, and [2027 protocol](PROSPECTIVE_2027.md) for the future evaluation. Earlier commands described below are historical research paths, not the locked candidate.

## What changed

| v1 | v2 |
|---|---|
| In-sample swing/contact predictions and downstream cross-validation | Earlier-only context models, separate reference and later evaluation seasons |
| Outcome-dependent decision score with ad hoc payouts | Context-adjusted chase avoidance; not counterfactual decision value |
| Bat speed inferred from EV residuals | High-end observed EV as a raw impact proxy; measured bat speed shown separately |
| Home-to-first inferred from batted-ball distance | Measured Savant Sprint Speed only; unavailable if not supplied |
| IQR grade calculation and mean-filled missing values | Fixed year distribution; no fabricated measurements or grades |
| Same-sample xwOBA proxy validation | Pitch-level probability diagnostics, identical-sample baselines, calibration and descriptive persistence |

The original notebook and its saved results are preserved in the [pre-rebuild Git revision](https://github.com/bdrisc/my-portfolio/blob/e6e8976f76ad643531ad76d523c33dab448d0c27/Grading_Statcast.ipynb). Its old R² is not evidence for v2.

## Skill definitions

| Label | Scoring quantity (higher is better) | Eligibility |
|---|---|---|
| Bat-to-ball / adjusted contact | Mean observed-minus-expected contact on context-eligible swings, shrunken toward zero | 150 swings, 20 games |
| Discipline / adjusted chase avoidance | Mean expected-minus-observed swing on context-eligible outside pitches, shrunken toward zero | 150 outside opportunities, 20 games |
| Raw impact proxy (EV90) | 90th percentile EV of eligible batted balls; not raw power or bat speed itself | 100 recorded EV, 20 games |
| Game impact proxy (Barrel%) | Classified barrels / valid classified batted balls | 100 classified BIP, 20 games |
| Running speed | Season-level Savant Sprint Speed (ft/s), merged by MLBAM ID and season | 10 competitive runs, no pitch-data proxy |

Rules are predeclared starting points, not empirically optimized thresholds. Reference qualification applies per skill, and requires at least 30 qualified reference hitters with nonzero dispersion. A score of 50 denotes the mean among those hitters, not a professional scout's average grade. One reference standard deviation corresponds to 10 points before clipping to 20–80. Grades are continuous internally and rounded for display; no overall grade is constructed.

The model cannot measure the full hit tool, raw power in batting practice, fielding, arm, baserunning instinct, game power projection, or prospect upside. No future grades are provided. Bat speed (mean of all available recognized swings, not the official Savant top-90% average), hard-hit rate, recognized-swing contact, geometric chase, and available xwOBA-on-contact are supporting measurements with their own denominators. They are not inputs to the five grades.

## Reproduce locally

From the portfolio repository root, install the research dependencies. Replaying the sealed candidate requires its original environment recorded in the 2027 lock (Python 3.14.7 and the exact package versions).

```bash
python -m pip install -r hitter_tool_grading/requirements.txt
python -m unittest discover -s hitter_tool_grading/tests -v
python -m hitter_tool_grading --demo
```

### Acquire or reuse local data

Install the additional Parquet and Savant acquisition dependencies, then scan local cache folders. The scan reads headers only by default; add `--inspect` to calculate season and game counts on candidate files.

```bash
python -m pip install -r hitter_tool_grading/requirements-data.txt
python -m hitter_tool_grading.acquire --scan
```

The default search includes Downloads, Documents and common baseball project cache folders. Add `--root PATH` to search an additional location. Select only compatible exact files from the scan output; no automatic source selection, archive extraction or unsafe pickle loading is performed.

```bash
python -m hitter_tool_grading.acquire --source "path/to/existing_statcast.parquet" --download-missing --download-sprint
```

If no compatible cache exists, omit `--source` and retain `--download-missing` to acquire all three seasons. If the cache is complete, omit `--download-missing` to check game IDs without downloading pitches. Use `--sprint-source PATH` instead of `--download-sprint` for an existing normalized leaderboard.

The acquisition utility checks game IDs against the MLB schedule API, requests entire missing dates through pybaseball, and keeps per-date download receipts for restartability. It refuses conflicting pitch keys, nonmatching game IDs, and existing output directories. Existing cache sources are read-only. Source files and generated inputs stay local; the acquisition manifest records source/output hashes and game counts. Game presence alone does not certify every pitch is present in a cached game, and independent pitch-level reconciliation remains required. Requests can take considerable time, and upstream endpoint or schema failures stop rather than silently accept incomplete data. To retry a completed output use a different `--out` path. A partially written cache pair requires manual inspection before retrying.

### Run the actual analysis

For actual analysis, supply authorized full regular-season Savant exports (CSV, gzip CSV or Parquet). Use data from **2024 (training), 2025 (reference), 2026 (evaluation)**. Earlier seasons may be included with the default cutoff but must use comparable definitions; the example uses 2024 only.

```bash
python -m hitter_tool_grading --statcast data/htg_inputs/statcast_2024.csv.gz data/htg_inputs/statcast_2025.csv.gz data/htg_inputs/statcast_2026.csv.gz --sprint data/htg_inputs/sprint_2025_2026.csv --batter 592450
```

This command runs the original logistic experiment. The current notebook instead reads the existing consolidated candidate outputs and verifies their hashes. Omit `--sprint` if unavailable. Running grades will be blank, never reconstructed. Omit `--batter` to use the first evaluation-cohort ID. Add `--player-name` to supply a verified display name. Outputs are written to a fresh timestamped folder under `hitter_tool_grading_outputs/`; existing folders cannot be overwritten. They contain raw derived player metrics, so keep them local until rights and methodological release gates are reviewed.

### Required source schema

Pitch CSV columns:

```text
game_pk,at_bat_number,pitch_number,game_date,game_type,batter,
description,pitch_type,stand,p_throws,balls,strikes,plate_x,plate_z,
sz_top,sz_bot,release_speed,launch_speed,launch_speed_angle
```

Optional: `bat_speed`, `estimated_woba_using_speedangle`, `des` (play text to identify some bunt balls in play). Use the [official Statcast Search CSV documentation](https://baseballsavant.mlb.com/csv-docs). Pitch-level IDs are authoritative; never join player names. Missing required columns or conflicting duplicate pitch keys stop the run. Unrecognized descriptions, pitchouts, HBP, automatic calls and identified bunts are excluded and counted. Ordinary fouls and balls in play are contact; foul tips follow the project's whiff convention. Some bunt balls in play can remain if not identifiable in supplied text. No claim of exact Savant published rate parity is made.

Download all-position season leaderboards from [Savant Sprint Speed](https://baseballsavant.mlb.com/leaderboard/sprint_speed), verify competitive run counts, and normalize to this explicit schema (numeric MLBAM ID, never a name join):

```text
season,batter,sprint_speed,competitive_runs
```

No raw data is bundled. Check the source schedule, full season coverage, game IDs, duplicate/conflict records, missing measurements, and source terms before analysis. Volume checks and hashes help audit the supplied input but do not independently certify it as complete.

## Original logistic experiment design

1. **Train:** Fit regularized logistic models on observed outcomes in 2024 and any earlier included seasons. For contact use recognized swings; for chase use recognized pitches with valid geometry outside the zone. No batter identity, outcome, contact result, bat tracking, or future-season information is supplied as model input. Count, pitch type, handedness and release speed form a simple reference; normalized height, lateral location and nonlinear location terms form the full model.
2. **Reference:** Score 2025 with the same frozen training model. Calculate player residuals and per-skill mean/SD only from qualified 2025 hitters. The model-adjusted estimates are shrunk with a 100-observation zero-residual prior; all other scores are direct observed metrics.
3. **Evaluate:** Score 2026 using identical fitted features, coefficients, reference statistics and thresholds. Never recalibrate or tune from the evaluation outcomes. The full model and simpler comparisons are evaluated on the exact same eligible rows. Export Brier, log loss, AUC and reliability bins. A model must improve both Brier and log loss relative to the best simple baseline in each scoring season to avoid the diagnostic-only label. This is a point-estimate screen, not statistical proof. Both seasons remain experimental until coverage and review gates pass. Even failed screens retain explicit diagnostic grades for investigation, not publication.
4. **Player stability:** Compare matched hitters on 2025 versus 2026 using descriptive Spearman correlations against a common later unshrunk metric. For contact and chase, include the observed rate (chase reversed) against that same later adjusted target, not a different outcome. These do not establish predictive gains, causal effects or transfer to unfamiliar hitters.
5. **Uncertainty:** Game-cluster bootstrap percentile intervals for eligible pitch-derived metrics, conditional on the model, reference and original shrinkage weight. Fixed seed, 200 draws by default. They omit uncertainty from fit, reference sampling, tracking coverage, selection and measurement error. No uncertainty interval for a leaderboard-only Sprint Speed aggregate. Small samples receive no grade.
6. **Season definition shift:** Savant documentation states that 2026 strike-zone bounds are ABS-defined, while 2025 used operator-set bounds. The location measurement plane also changes from the front of home plate through 2025 to its middle in 2026 for both lateral and vertical position. The geometric center-of-ball definition (horizontal half-width 17/24 ft and supplied vertical boundaries) is not called-strike probability or Savant Zone%. Cross-season changes may partly reflect the measurement definition. Review this before claiming longitudinal changes.

### Output contract

| File | Purpose |
|---|---|
| grades.csv | Player-season-tool scores, raw and shrunken estimates, fixed references, samples, intervals, eligibility and publication status |
| reference.csv | Frozen reference counts, means, SDs, eligibility |
| validation.csv / calibration.csv / gates.csv | Identical-sample model diagnostic results, reliability and baseline screens |
| stability.csv | Matched-player descriptive persistence comparisons |
| coverage.csv / coverage_games.csv | Month and game counts and tracking availability — reconcile to independent schedule/coverage records |
| supporting.csv | Observed tracking measures with denominator counts, not fabricated scouting grades |
| manifest.json | Source hashes, parameters, versions, filter audit and CSV hashes |
| player_report.html | Self-contained review card and model diagnostics |

No raw pitch files or full MLB player rankings are checked into this repository. The synthetic example uses artificial player IDs beginning 9000000; the separate Aaron Judge example is a verified output of the real consolidated candidate.

## Required before publication

- Verify full input inventory, expected games, eligible rows and source rights; reconcile independently with Savant or an authorized canonical source.
- Reconcile foul-tip, bunt and barrel definitions and coverage; report changes due to the 2026 strike-zone definition.
- Evaluate baselines and calibration, season transfer and player-level stability; inspect by counts, handedness and pitch types, and test sensitivity to qualification and shrinkage.
- For any tool that fails the probability screen, keep it diagnostic; investigate without reusing 2026 as a supposedly untouched test.
- Present results as statistical research, not independently validated scouting grades. Independent evaluator comparisons are outside the project scope.
- Do not treat descriptive grades or scenario residuals as causal development recommendations.

This is an independent portfolio project, not affiliated with MLB. Source data are not redistributed. See the [MLB Statcast glossary](https://www.mlb.com/glossary/statcast) and the linked official data definitions.

## Recover missing classifications and investigate measurement drift

The initial local run had valid classifications for 122,687 of 122,693 measured-EV 2024 batted balls, but no usable classifications for either 2025 (124,452) or 2026 (124,060). Game coverage was complete by game ID, not independently certified pitch-by-pitch. The model withheld game-impact grades rather than interpreting missing classifications as non-barrels.

For an acquisition probe, request one scheduled high-volume missing-classification date per scoring season:

```bash
python -m hitter_tool_grading.repair --download --probe
```

The probe uses cached/checksummed full-day downloads when available and prints key and classification reconciliation counts. If the probe succeeds, run the full recovery. This can require hundreds of requests if no compatible local donor has the official classifications.

```bash
python -m hitter_tool_grading.repair --download
```

Alternatively, pass exact trusted local donor paths with `--source PATH [PATH ...]`, optionally combined with `--download` for remaining dates. Donors require exact pitch keys, game date, regular-season marker, batter ID, batted-ball description, exit velocity and official classification. Only classifications missing on measured-EV target batted balls are filled when identity and EV agree (0.051 mph tolerance); existing valid classifications are preserved and conflicting labels stop the process. Fresh-only and cached-only pitch keys are reported, never automatically inserted or removed. The original data folder is untouched. Repaired inputs, audit and manifest are written to the ignored `data/htg_inputs_repaired/` folder, which must not already exist. Review classification coverage and key differences before using repaired results.

Run an independent measurement-convention diagnostic on the original acquired files:

```bash
python -m hitter_tool_grading.diagnose
```

The diagnostic trains each alternative on 2024 only and scores 2025 and 2026. For contact, all alternatives share identical eligible swings. For chase, all alternatives share the intersection of their geometric outside-pitch populations. It compares native zone bounds with frozen 2024 batter-specific median bounds (100 valid pitches minimum, otherwise training-league median) and fixed training-league bounds. Outputs include seasonal geometry distributions, changed zone membership, common-sample probability calibration and calibration by pitch type, count and handedness. It does not harmonize the change in measurement plane, infer causal effects, or automatically choose a new production model. Optionally add `--source-root PATH` to inventory complete trajectory inputs and launch angles in the original source shards for possible future plane harmonization.

These results are exploratory since the 2026 evaluation has already been inspected. A new model selected in response to the diagnostics requires independent confirmation on fresh later data or a locked evaluation protocol; do not advertise 2026 as a second untouched holdout. Source references: [Savant CSV definitions](https://baseballsavant.mlb.com/csv-docs), [MLB barrel glossary](https://www.mlb.com/glossary/statcast/barrel).

### Combined official-label and trajectory refresh

For the measurement-plane investigation, prefer a combined refresh instead of the classification-only recovery. This keeps the six trajectory parameters and launch angle alongside the original modeling columns, and checks fresh-only and cached-only keys and descriptions, batter/description/EV differences, motion completeness and official classification coverage. It does not estimate missing barrel labels or overwrite the prior input data.

```bash
python -m hitter_tool_grading.refresh --probe
python -m hitter_tool_grading.refresh
```

Run the probe first and review its output. The full run downloads every scheduled regular-season date in 2025–2026, with resumable checksum-verified daily cache files, and copies 2024 and Sprint Speed unchanged to `data/htg_inputs_refreshed/`. This is a separate research snapshot, not automatic approval to use the refreshed data as the production source. Review `refresh_manifest.json` and `refresh_daily_audit.json` before modeling. The plane harmonization itself is not implemented by this command.

### Measurement-plane diagnostic

After a successful full refresh, run:

```bash
python -m hitter_tool_grading.plane
```

The command verifies the refreshed manifest and original input checksums and lists changes in matched batter IDs, descriptions and measured exit velocity. For 2026 only, it estimates front-of-plate coordinates by applying constant-acceleration displacement between the documented middle and front planes (8.5 and 17 inches from the rear tip). It uses velocity at y=50 ft and the six motion fields, rejects invalid trajectory solutions or displacements over 0.5 ft, and leaves 2024 and 2025 coordinates unchanged. All comparisons use identical eligible samples per tool; chase uses the intersection of all outside-zone definitions. It compares native, frozen 2024 league bounds, and estimated front-plane coordinates with frozen league bounds. It reports excluded rows and zone membership differences, signed bias, calibration and probability metrics. It does not modify the inputs or automatically promote a revised grading model. Constant-acceleration reconstruction is an estimate, not an independent verification of historical plate coordinates. See [Savant CSV definitions](https://baseballsavant.mlb.com/csv-docs) and [Statcast event tracking definitions](https://developer.sportradar.com/baseball/page/mlb-statcast-event-tracking-metrics).

### Revised research grading experiment

After reviewing the plane diagnostic, run:

```bash
python -m hitter_tool_grading.experiment --batter 592450 --player-name "Aaron Judge"
```

This verifies the refreshed inputs and runs native, frozen training-league zone, and reconstructed front-plane plus frozen-zone variants. All use the same feature parameterization as the plane diagnostic. The final variant is the provisional research primary because it has a consistent physical convention, not because it minimizes every metric on the inspected 2026 season. Each model trains on 2024 only, uses its own eligibility population, and independently normalizes against qualified 2025 hitters. The 2026 season remains exploratory. No 2026 probability recalibration is performed. The primary model alone receives game-bootstrap intervals. The existing CLI is unchanged.

The run exports all five provisional grades, baseline gates, variant grades, paired grade sensitivity, and correlations against the same 2026 primary residual or observed rate on shared qualified hitters. Cross-variant probability metrics on different populations are not directly comparable; use the earlier common-pitch plane diagnostic for that question. Cross-season persistence is not independent validation or proof of scouting validity. The three power/sprint measures do not depend on location harmonization.

### Player-level benchmark audit

```bash
python -m hitter_tool_grading.player_validation --run hitter_tool_grading_outputs/experiment_20261221T212958_777997Z
```

The audit verifies every experiment CSV checksum, compares prior adjusted and simple observed rates against two distinct later targets (unshrunk context residual and observed rate, with chase direction reversed), and computes paired player-bootstrap intervals for differences in Spearman rank correlation. Target choice matters: performance relative to pitch difficulty is a different quantity from raw observed contact or chase. These comparisons condition on the already fitted models and jointly qualified player sample; they do not provide an independent future validation. The player distribution output reports clipping and year-level shifts. Bat-to-ball grades must not be labeled overall hit-tool grades.

## Construct validation and model refinement (exploratory)

Use the **existing** primary experiment output, without repeating the full grading run:

```powershell
python -m hitter_tool_grading.benchmark --run hitter_tool_grading_outputs/experiment_20261221T212958_777997Z --download
python -m hitter_tool_grading.refine
```

Benchmarking without `--download` uses existing verified grades and supporting data only. With it, the audit acquires MLB regular-season hitting aggregates (150 PA minimum for rate benchmarks), Savant exit-velocity/barrel leaderboards (100 BBE), and the official competitive-swing bat-speed leaderboard (150 competitive swings; if unavailable, the other results remain valid and the failure is recorded). It retains raw responses, hashes, matched populations, signed reconciliation deltas and correlations; no benchmark changes a grade. K avoidance, AVG, unintentional BB%, ISO, HR/PA and SB/PA are indirect outcome checks, not scouting labels. Savant aggregates share the underlying tracking source, so agreement is reconciliation, not independent validation. The existing mean measured bat speed differs from Savant's competitive-swing definition; neither speed nor EV90 measures isolated physical raw power. Barrel rate is conditional on batted-ball contact; barrels/PA and HR/PA additionally capture access to impact. Cross-season comparisons use common qualified predictors and target availability, and report their sample size.

Sources: [MLB Statcast bat-tracking leaderboard](https://baseballsavant.mlb.com/leaderboard/bat-tracking), [Statcast CSV documentation](https://baseballsavant.mlb.com/csv-docs), [pybaseball leaderboard methods](https://github.com/jldbc/pybaseball/blob/master/docs/statcast_batter.md), [MLB Stats API](https://statsapi.mlb.com/api/v1/stats). A provider schema or completeness failure is not silently interpreted as missing players.

The refinement isolates matched-pitch comparisons of fixed 2024-trained logistic and histogram gradient-boosting classifiers, and a separate chronological calibration test: logistic fit before August 1, 2024, sigmoid recalibration on the remainder of 2024, scored against the same early-fit uncalibrated model. It reports calibration, Brier/log-loss gains with paired game resampling, and player-level persistence against a fixed baseline residual and each model's own residual. The calibration test is not a recalibration of the 2026 season. Game-resampling intervals condition on fitted models; player residuals are not independent external targets. The benchmark also tests fixed residual priors 0/50/100/200/400 on common qualified players. Neither module promotes a candidate or modifies the original grading code.

2025 is the reference population; 2026 has already been inspected repeatedly. Treat both modules as exploratory. Do not choose a candidate from 2026 and then label that year an independent holdout. Future untouched data are required for prospective statistical validation. No claim of professional scouting-grade validity is made. Defense and arm remain outside this project.

## Final-stage research audits

```powershell
python -m hitter_tool_grading.review --benchmark hitter_tool_grading_outputs/benchmark_20261221T214856_598900Z --refinement hitter_tool_grading_outputs/refinement_20261221T215041_878922Z
python -m hitter_tool_grading.robustness --benchmark hitter_tool_grading_outputs/benchmark_20261221T214856_598900Z
python -m hitter_tool_grading.decision --benchmark hitter_tool_grading_outputs/benchmark_20261221T214856_598900Z
```

The player review requires only existing output files and checks their manifest hashes. It reconstructs integer barrel counts, separates denominator effects from official rate rounding, and computes candidate grades using each model's fixed qualified 2025 reference. It compares logistic and histogram residuals with the same external benchmarks on common qualified players. The complete candidate profiles are exploratory, not scouting evaluations. In the December 21 run, all 785 qualified 2025/26 hitter-season barrel counts matched the official leaderboard exactly; differences in rate and hard-hit denominators remain a separate question.

The robustness audit uses refreshed pitch data, checks each denominator candidate against official BBE, and compares the two fixed architectures across pitch type, count, handedness, month, velocity and distance from the frozen-zone boundary. Subgroups use common evaluation pitches, require at least 200 pitches, and overlap. Reported subgroup differences are diagnostic, not simultaneous confidence tests. No production grade changes.

The discipline experiment evaluates three candidates: chase avoidance, in-zone attack propensity, and a model-based decision utility contrast. The first two are signed observed-minus-expected swing residuals from one all-location 2024 swing model. The third estimates expected swing and take transition utility separately in 2024, conditioning only on existing pitch-context features. The fixed count-state utility is a research proxy: tracked expected wOBA for contact, 0.70 for inferred ordinary walk and zero for inferred strikeout; nonterminal pitches transition to the 2024 count value. If terminal proxy coverage is insufficient, decision utility is unavailable instead of fabricated. The terminal inference excludes unsupported outcomes and can misclassify dropped third strikes; no official wOBA or run-value claim is made. Model-based swing/take utility is observational, not an identified causal counterfactual; post-release pitch features are not necessarily available to the hitter at decision time. All models fit 2024; 2025 anchors the grades and 2026 is already inspected. Utility tests compare observed-action prediction with a count/action-mean baseline; these tests cannot validate counterfactual actions. This audit does not replace the current chase grade or claim that swinging at any pitch in the zone is desirable.

An untouched season is required for prospective statistical validation. Independent scouting comparisons are outside scope. The candidate grade exports are not a production release.

## Consolidated experimental candidate

After completing refinement, robustness and decision research, run:

```powershell
python -m hitter_tool_grading.candidate --experiment hitter_tool_grading_outputs/experiment_20261221T212958_777997Z --refinement hitter_tool_grading_outputs/refinement_20261221T215041_878922Z --robustness hitter_tool_grading_outputs/robustness_20261221T221149_749860Z --decision hitter_tool_grading_outputs/decision_20261221T221731_526432Z --batter 592450 --player-name "Aaron Judge"
```

This separate candidate reproduces the fixed histogram gradient-boosting models for bat-to-ball and outside-zone chase avoidance, retains the previous five tool definitions and qualified 2025 reference, and computes game-bootstrap intervals. It compares probability performance on identical pitches against the logistic model, verifies all five tools' opportunity counts and qualification against the earlier primary experiment, requires numerical reproduction of the qualified histogram residuals from refinement, and rejects changes to the three location-independent grades. A failed probability gate labels the affected grades diagnostic only. The earlier commands remain unchanged.

Attack propensity, shared-model chase avoidance and modeled decision utility appear in the report as supplemental research, not additional primary grades or an overall score. The candidate exports the exact subgroup comparisons and denominator diagnostics with the source manifest hashes. All 2026 findings are retrospective and have been examined; the report remains experimental, even when every gate passes. The source-specific text-bunt exclusion is imperfect (especially when earlier descriptions are unavailable); the nonbunt measured/classified denominators are intentionally not claimed to be official all-BBE denominators. Prospective statistical evidence is still needed; independent scouting comparisons are outside scope. No merge or replacement of the previous run is performed.

## Locked 2027 prospective validation

See [the predeclared prospective protocol](PROSPECTIVE_2027.md). The existing candidate was sealed on December 21, 2026 at 22:39 UTC. The historical command was `python -m hitter_tool_grading.prospective seal`; no resealing is necessary. Full-season acquisition and evaluation are separate later commands; no 2027 data are used in fitting, recalibration or reference construction. Independent scouting comparisons are out of scope by project decision. Retrospective results remain experimental; no 2027 result exists yet.
