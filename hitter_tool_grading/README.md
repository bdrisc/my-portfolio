# Statcast Hitter Tool Grading

Brendan Driscoll | Baseball Operations & Analytics

I wanted to find a way to evaluate different offensive skills using public Statcast data. A hitter with excellent bat control is not necessarily a hitter who produces a lot of power, and a high walk rate does not always tell the whole story about swing decisions. The goal of this project is to describe those skills separately rather than combine them into one score.

The current version uses more than 2.1 million retained pitch records from the 2024, 2025 and 2026 MLB regular seasons. Each skill is placed on a 20 to 80 scale, with 50 representing the average of the qualified 2025 reference group.

## What the grades measure

| Skill | Measurement | Minimum sample |
|---|---|---|
| Contact | Contact rate relative to the difficulty of pitches a hitter swings at | 150 swings and 20 games |
| Discipline | Chase avoidance relative to the expected swing rate on pitches outside the zone | 150 opportunities and 20 games |
| Raw impact | 90th percentile exit velocity | 100 measured balls in play and 20 games |
| Game impact | Barrel rate on eligible classified contact | 100 classified balls in play and 20 games |
| Running speed | Measured Statcast Sprint Speed | 10 competitive runs |

Contact and discipline are adjusted for pitch characteristics, including location, pitch type, velocity, count and handedness. The model does not use batter identity as a predictor. I shrink the adjusted results toward zero to account for smaller samples. Players who do not meet the minimum requirements receive no grade for that skill.

The two power measurements are proxies. Exit velocity does not isolate physical raw power, and barrel rate describes the quality of contact rather than how often a hitter gets to that power in every plate appearance. Sprint Speed measures running speed, not baserunning ability.

## Data and model development

I trained the contact and chase models using 2024 data, established the grading reference using 2025 data, and evaluated the results in 2026. I started with logistic regression and later compared it with histogram gradient boosting on the same pitches.

One of the larger challenges was getting the underlying data into a comparable format. Existing data for 2025 and 2026 were missing official barrel classifications and trajectory measurements. I retrieved the missing information from Baseball Savant instead of trying to estimate the classifications.

Another issue was the change in how pitch location and strike zone boundaries were recorded in 2026. To make the seasons more comparable, I used fixed league strike zone boundaries from the training data and estimated pitch location at the front of the plate using the available trajectory fields. This reconstruction is an approximation, not a direct measurement of the historical location.

I also checked game coverage against the MLB schedule, reviewed missing measurements, compared pitch keys and verified the output files using checksums. Matching all scheduled game IDs does not guarantee that every individual pitch was recorded.

## Results

The histogram models improved both Brier score and log loss compared with logistic regression in 2025 and 2026. Here are the 2026 results on the same eligible pitches:

| Model | Logistic Brier | Histogram Brier | Logistic log loss | Histogram log loss |
|---|---:|---:|---:|---:|
| Contact | 0.15432 | 0.14992 | 0.47978 | 0.46695 |
| Discipline | 0.16822 | 0.15246 | 0.50443 | 0.46120 |

The improvements were not uniform across every situation. Calibration on 3 and 0 counts is one area I plan to revisit when new data become available.

I also looked at how well the measurements held up from one season to the next among qualified hitters who appeared in both seasons.

| Skill | Matched hitters | Spearman correlation |
|---|---:|---:|
| Contact | 375 | .836 |
| Discipline | 389 | .821 |
| Raw impact | 295 | .873 |
| Game impact | 295 | .770 |
| Running speed | 441 | .935 |

These correlations describe the relationship between the 2025 scoring metric and the corresponding 2026 unshrunk metric. They provide evidence of repeatability but do not establish that the grades predict future performance or match traditional scouting grades.

In 2026, 398 hitters qualified for all five measurements. Full results, calibration notes and the sample distributions are available in the [research summary](RESEARCH_SUMMARY.md).

## Sample player grades

The following examples illustrate how the system separates different offensive profiles. All grades come from the 2026 consolidated research run.

| Player | Contact | Discipline | Raw impact | Game impact | Run |
|---|---:|---:|---:|---:|---:|
| Aaron Judge | 38 | 55 | 71 | 78 | 45 |
| Luis Arraez | 78 | 45 | 21 | 33 | 46 |
| Steven Kwan | 73 | 70 | 20 | 32 | 52 |
| Juan Soto | 50 | 67 | 58 | 63 | 37 |
| Bobby Witt Jr. | 55 | 44 | 61 | 56 | 70 |

Judge's contact grade is not an overall evaluation of his hitting ability. It measures how often he makes contact when he swings relative to what the model expects from those pitches. His impact grades describe a different part of his offensive profile.

[View the Aaron Judge player report](examples/aaron_judge_2026.html) (download the HTML file and open it in your browser).

## Project status

The experimental model was completed and sealed on December 21, 2026. The historical replay reproduced the original reference grades and probability diagnostics using the frozen 2024 training inputs. All four retrospective comparative probability gates passed.

I plan to evaluate the model on the full 2027 regular season without changing the models, grading reference or validation criteria. Since I used 2026 results during development, I do not consider that season an untouched test.

The project does not assign future grades, an overall scouting grade, fielding grades or arm grades. Independent scouting validation is outside its scope.

## Reproducing the work

The [research notebook](../Grading_Statcast.ipynb) reads the verified candidate outputs and shows the model diagnostics and player grades. Raw MLB data and full player leaderboards are not included in this repository.

For the complete sequence of acquisition, diagnostics and candidate commands, see the [technical workflow](TECHNICAL_WORKFLOW.md). The [2027 validation protocol](PROSPECTIVE_2027.md) contains the requirements for the future evaluation.

To run the software tests or try the synthetic demonstration from the repository root:

```bash
python -m pip install -r hitter_tool_grading/requirements.txt
python -m unittest discover -s hitter_tool_grading/tests -v
python -m hitter_tool_grading --demo
```

The demo uses artificial hitter data. It is not an MLB evaluation. The original research environment and input files must be preserved to reproduce the sealed candidate.

## Data sources

[Baseball Savant](https://baseballsavant.mlb.com/) | [Statcast CSV documentation](https://baseballsavant.mlb.com/csv-docs) | [Sprint Speed](https://baseballsavant.mlb.com/leaderboard/sprint_speed) | [MLB Stats API](https://statsapi.mlb.com/api/v1/stats)

This is an independent baseball research project and is not affiliated with MLB.
