"""Event weights and count references. Fitting and applying are separate steps of audit.Targets:

    refs = targets.fit(training_rows, spec)          # learns the 12 count values from training games only
    y    = targets.transform(any_rows, refs, spec)   # learns nothing

Weights are external season constants (source: https://cdthoms.shinyapps.io/CCBL/), not estimated here.
"""
from .audit import Targets
from .plate_appearances import BALLS, FOULS, STRIKES

WOBA = {
    2025: dict(league=.350, scale=1.209, BB=.793, HBP=.811, Single=.988, Double=1.398, Triple=1.766, HomeRun=2.111, r_pa=.122),
    2026: dict(league=.350, scale=1.162, BB=.813, HBP=.846, Single=.998, Double=1.378, Triple=1.546, HomeRun=2.010, r_pa=.127),
}


def event_run_values(season):
    w = WOBA[int(season)]
    runs = lambda x: w["r_pa"] + (x - w["league"]) / w["scale"]
    return {"Out": runs(0.0), **{e: runs(w[e]) for e in ("BB", "HBP", "Single", "Double", "Triple", "HomeRun")}}


SPEC = {"COUNT_EXPECTANCY_PRIOR": 200, "BALL_CALLS": BALLS, "STRIKE_CALLS": STRIKES, "FOUL_CALLS": FOULS, "event_run_values_for_season": event_run_values}


def targets(frame):
    return Targets(SPEC, frame)
