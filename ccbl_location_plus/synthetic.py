"""Made-up TrackMan-like seasons for tests. No real players, games or measurements."""
import numpy as np
import pandas as pd

U = "Undefined"


def simulate(games=12, seed=7):
    rng, rows, gid = np.random.default_rng(seed), [], 0
    for year in (2025, 2026):
        for g in range(games):
            gid += 1
            no, day = 0, pd.Timestamp(f"{year}-06-14") + pd.Timedelta(days=g)
            for inn in range(1, 10):
                for half in ("Top", "Bottom"):
                    outs = pa = 0
                    while outs < 3:
                        pa += 1
                        b = s = k = 0
                        side, bat, now = rng.choice(["Left", "Right"]), f"Batterson, Sam{rng.integers(90)}", outs
                        while True:
                            no, k = no + 1, k + 1
                            x, z = rng.normal(0, .85), rng.normal(2.4, .9)
                            inside = abs(x) < .83 and 1.5 < z < 3.5
                            pb, ps, pf = (.08, .38, .22) if inside else (.62, .14, .10)
                            u, pr, kb, oo, end, B, S = rng.random(), U, U, 0, False, b, s
                            if u < .003: call, end = "HitByPitch", True
                            elif u < pb:
                                call, b = "BallCalled", b + 1
                                if b == 4: kb, end = "Walk", True
                            elif u < pb + ps:
                                call, s = rng.choice(["StrikeCalled", "StrikeSwinging"]), s + 1
                                if s == 3: kb, end, outs = "Strikeout", True, outs + 1
                            elif u < pb + ps + pf: call, s = "FoulBallNotFieldable", min(2, s + 1)
                            else:
                                call, end = "InPlay", True
                                pr = rng.choice(["Out", "Single", "Double", "Triple", "HomeRun", "Error"], p=[.65, .23, .055, .01, .03, .025])
                                if pr == "Out": oo, outs = 1, outs + 1
                            rows.append((f"game-uid-{gid:03d}", f"{day:%Y%m%d}-Park{g % 5}-1", day, no, inn, half, pa, k, f"Pitchman, Al{gid % 8}{half}", bat, "Right" if gid % 3 else "Left", side, x, z, "Fastball" if rng.random() < .6 else "Slider",
                                         call, B, S, pr, kb, oo, now, f"pitch-uid-{gid:03d}-{no:04d}", rng.normal(90, 3), rng.normal(2200, 150), f"S{gid % 5}"))
                            if end: break
    c = "GameUID GameID Date PitchNo Inning Top/Bottom PAofInning PitchofPA Pitcher Batter PitcherThrows BatterSide PlateLocSide PlateLocHeight MyPitchType PitchCall Balls Strikes PlayResult KorBB OutsOnPlay Outs PitchUID RelSpeed SpinRate Stadium"
    d = pd.DataFrame(rows, columns=c.split())
    return d.assign(TaggedPitchType=d["MyPitchType"], AutoPitchType=d["MyPitchType"], TaggedHitType="")
