"""An invented pitcher for the public example. Locations and grades are drawn at random; the model is not involved."""
import numpy as np
import pandas as pd

from .data import guidance


def sample(seed=11):
    rng, rows = np.random.default_rng(seed), []
    kinds = {"Four-Seam": (.52, -.1, 2.75, .72, .8), "Slider": (.22, -.55, 1.85, .7, .75), "Curveball": (.15, -.25, 1.75, .75, .9), "ChangeUp": (.11, .45, 1.8, .65, .7)}
    names, share = list(kinds), [k[0] for k in kinds.values()]
    for g in range(7):
        for n in range(1, int(rng.integers(38, 66))):
            t = rng.choice(names, p=share)
            _, x, z, sx, sz = kinds[t]
            x, z = rng.normal(x, sx), rng.normal(z, sz)
            r = max(abs(x) / .83, abs(z - 2.5))
            rows.append({"Outing": g, "PitchNumber": n, "PitchType": t, "PlateLocSide": x, "PlateLocHeight": z, "Location+": 110 - 13 * max(r - .85, 0) ** 1.3 + rng.normal(0, 4)})
    p = pd.DataFrame(rows)

    def row(x, is_type):
        n, m = len(x), x["Location+"].mean()
        k = 84 if is_type else 143  # typical amounts of shrinkage
        rel, se = n / (n + k), 24 / np.sqrt(n)
        mid = 100 + rel * (m - 100)
        return {"Pitches": n, "Mean": m, "Guidance": guidance(n, is_type), "Stabilized": mid, "Low": mid - 1.96 * np.sqrt(rel) * se, "High": mid + 1.96 * np.sqrt(rel) * se}

    types = sorted(({"Pitch": t, **row(x, True)} for t, x in p.groupby("PitchType")), key=lambda r: -r["Pitches"])
    return {"name": "Sample Pitcher", "season": 2026, "team": "", "pitches": p, "games": 7, "overall": row(p, False), "types": types, "dates": ("2026-06-14", "2026-08-02")}
