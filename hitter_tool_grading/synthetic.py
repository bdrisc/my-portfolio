"""Deterministic artificial data. Never use as baseball evidence."""
import numpy as np
import pandas as pd

def make_fixture(players=40, pitches=750, seed=21):
    rng=np.random.default_rng(seed)
    rows=[]; runs=[]
    for season in (2024,2025,2026):
        for player in range(1,players+1):
            skill=(player-(players+1)/2)/players
            runs.append(dict(season=season,batter=9000000+player,sprint_speed=27+4*skill+rng.normal(0,.12),competitive_runs=30))
            for i in range(pitches):
                game=100000*season + player*50 + i%30
                x=rng.uniform(-1.4,1.4); z=rng.uniform(.8,4.4)
                outside=abs(x)>17/24 or z<1.5 or z>3.5
                swing=rng.random() < (np.clip(.62-.33*abs(x)-.16*abs(z-2.5)-.25*skill,.04,.9) if outside else .76)
                contact=rng.random() < np.clip(.85+.2*skill-.15*outside-.06*abs(x),.05,.99)
                if swing and contact:
                    desc="hit_into_play" if rng.random()<.75 else "foul"
                elif swing:
                    desc="foul_tip" if rng.random()<.08 else "swinging_strike"
                else:
                    desc="ball" if outside else "called_strike"
                ev=float(np.clip(rng.normal(90+13*skill,9),40,125)) if desc=="hit_into_play" else np.nan
                angle_class=int(6 if rng.random()<np.clip(.1+.15*skill,0,.5) else rng.integers(1,6)) if desc=="hit_into_play" else np.nan
                rows.append(dict(game_pk=game,at_bat_number=i//30+1,pitch_number=1,game_date=f"{season}-{4+(i%5):02d}-{1+i%27:02d}",
                                 game_type="R",batter=9000000+player,description=desc,pitch_type=rng.choice(["FF","SL","CH","SI"]),
                                 stand="L" if player%2 else "R",p_throws="R" if i%3 else "L",
                                 balls=int(rng.integers(0,4)),strikes=int(rng.integers(0,3)),plate_x=x,plate_z=z,
                                 sz_top=3.5,sz_bot=1.5,release_speed=rng.normal(91,4),launch_speed=ev,
                                 launch_speed_angle=angle_class,bat_speed=rng.normal(72+skill*6,3) if swing else np.nan,
                                 estimated_woba_using_speedangle=rng.uniform(0,1.5) if desc=="hit_into_play" else np.nan))
    # Each artificial game has a consistent date; keys remain unique within games.
    d=pd.DataFrame(rows)
    d["game_date"]=d.groupby("game_pk").game_date.transform("first")
    return d,pd.DataFrame(runs)
