# CCBL Location+

Brendan Driscoll | Baseball Operations & Analytics

I built Location+ to answer a simple question: how good was the location of that pitch? Zone rate treats a fastball down the middle on 0 and 2 the same as one on 3 and 0, and it treats a slider just off the plate the same as one in the dirt. I wanted a grade that accounts for the situation and can be used on individual pitchers and pitch types.

It is designed to sit next to my [CCBL Stuff+ model](https://github.com/bdrisc/ccbl-stuff-plus). Stuff+ grades the pitch itself through velocity, movement and release without considering where it ended up. Location+ grades where it ended up. Looking at both helps separate a pitcher with good stuff and poor locations from one who locates well with ordinary stuff. Location+ describes the pitches that were thrown. It does not predict how a pitcher will perform in the future.

## How it works

The data are CCBL TrackMan pitches from the 2025 and 2026 seasons. After cleaning, 109,552 pitches from 400 games were eligible.

I use two estimates of the run value of each pitch. The first knows only the context: pitch type, count, pitcher and batter hand, season and ballpark. The second knows the same context plus the location. The difference between them is how much the location helped or hurt the pitcher.

**A score of 100 means the location helped as much as the average pitch in the same context.** Higher is better for the pitcher, and 15 points is one standard deviation for a single pitch. Season grades sit much closer to 100 because good and bad pitches average out.

![Average Location+ by pitch location](docs/figures/location_heatmaps.png)

*Average Location+ by pitch location in 2026, from the pitcher's view. Areas without enough pitches are left blank.*

## Validation

My first version had problems that I found when I audited it. Some of the run values had been built using the same games I was testing on, repeated and shifted rows had slipped into the data, and some plate appearances were pieced together incorrectly. I fixed those issues without changing the algorithm or its settings, then tested it in two ways. The first holds out entire games. The second trains only on 2025 and scores 2026.

| Model | Held out games R² | 2026 R² |
|---|---:|---:|
| Context only | -.002 | -.003 |
| Simple location model | .031 | .031 |
| **Location+** | **.062** | **.060** |

An R² of .06 looks small, but the result of a single pitch is mostly noise. Adding location reduced the squared error by 6.3% in both tests. The improvement was largest in hitter's counts and smallest on 0 and 2.

I also checked whether the predicted run values matched what happened. A slope of 1 is ideal, and the model came in at 1.06 on held out games and 1.03 in 2026. It is less precise on 0 and 1 and 0 and 2 counts.

![Calibration of predicted run value](docs/figures/calibration.png)

I looked at 2026 during earlier work, so I consider it a forward check and not an untouched test.

## How many pitches are needed

Reliability describes how closely a pitcher's grade in one half of his games matches the other half. It is .47 among the 269 pitchers with at least 50 pitches in 2026 and .80 among those with at least 300.

![Reliability by number of pitches](docs/figures/reliability_curves.png)

| Sample | How I use the grade |
|---|---|
| Pitcher, under 150 pitches | Small sample, no conclusion |
| Pitcher, 150 to 349 | Report it with its range |
| Pitcher, 350 or more | Compare or rank pitchers |
| Pitch type, 100 or more | Report it with its range |

There is not enough data to rank individual pitch types. These cutoffs are estimates from one summer and have wide ranges of their own. The number needed to reach a reliability of .70, for example, could be anywhere from about 180 to 790 pitches.

## Compared with other location metrics

| Metric | Reliability | Correlation with Location+ |
|---|---:|---:|
| **Location+** | **.47** | |
| Waste% | .42 | -.70 |
| Zone% | .36 | .76 |
| Chase% | .21 | -.52 |
| Heart% | .11 | .62 |
| Edge% | .04 | .51 |

Location+ had the highest reliability of the group, but its range overlaps with Waste% and Zone%, so I would not call it clearly better. What it adds is one number that considers the count, pitch type and matchup.

## Using it

The report generator creates a one page summary for a pitcher with his overall and pitch type grades, grades adjusted for sample size, 95% ranges, pitch locations and trends by pitch count. The example below uses a made up pitcher.

The stabilized grade pulls small samples toward the league average, and the 95% range applies to that grade. Pitch locations are shown from the pitcher's view and colored by Location+, with blue better and orange worse. The box is a standardized strike zone, 0.83 ft to each side of center and 1.5 to 3.5 ft high, not the zone of each hitter. The trend charts combine every outing by pitch number and smooth the result, so a line shows the usual pattern and not one game.

![Sample Location+ report](examples/sample_pitcher_report.png)

For scouting, the grades can point to a pitcher whose results and locations do not match, or show which pitch he locates best. For player development, they can show which pitch needs work, or whether locations slip later in an outing. They are a starting point for video and conversation, not a final evaluation.

## Limitations

* TrackMan records where the pitch went and not where the catcher set up. Location+ measures the quality of the location, not whether the pitcher hit his spot.
* Most pitchers are close to average. Even with 300 or more pitches, only 16% were clearly above or below 100.
* The strike zone does not change with the height of the hitter.
* Park and pitch type labels come from the TrackMan files, and some errors may remain.

## Technical details

* [Methodology](docs/METHODOLOGY.md): audit findings, data rules, run values and model comparisons
* [Validation](docs/VALIDATION.md): methods and complete results
* [Workflow](docs/WORKFLOW.md): code layout and commands
* [Original notebook](Location%2B_v2.ipynb): the first version, kept for reference with its outputs cleared

TrackMan data, individual predictions and real pitcher reports are private and are not included. The tests and the sample report run without them:

```bash
python -m pip install -r ccbl_location_plus/requirements.txt
python -m unittest discover -s ccbl_location_plus/tests -t .
python -m ccbl_location_plus.reports --example sample_report.png
```

This is an independent project and is not affiliated with the Cape Cod Baseball League or TrackMan.
