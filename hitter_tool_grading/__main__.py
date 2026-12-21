from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from .model import Config, read_table, read_sprint, run, export
from .report import render
from .synthetic import make_fixture

def main():
    p=ArgumentParser(description="Experimental hitter skill grading; local authorized inputs only.")
    p.add_argument("--statcast",nargs="+",type=Path,help="One or more Savant pitch CSV, CSV.gz or Parquet files.")
    p.add_argument("--sprint",type=Path,help="Normalized measured sprint leaderboard CSV (optional).")
    p.add_argument("--out",type=Path,default=None)
    p.add_argument("--batter",type=int,help="MLBAM ID to report; default first eligible ID.")
    p.add_argument("--player-name",help="Optional display label for selected MLBAM ID.")
    p.add_argument("--train-through",type=int,default=2024)
    p.add_argument("--reference-year",type=int,default=2025)
    p.add_argument("--evaluation-year",type=int,default=2026)
    p.add_argument("--bootstrap-draws",type=int,default=200)
    p.add_argument("--demo",action="store_true",help="Synthetic artificial data; not baseball evidence.")
    a=p.parse_args()
    if a.demo and (a.statcast or a.sprint): p.error("--demo cannot be mixed with real inputs")
    if not a.demo and not a.statcast: p.error("Provide --statcast or explicitly use --demo")
    cfg=Config(train_through=a.train_through,reference_year=a.reference_year,evaluation_year=a.evaluation_year,bootstrap_draws=a.bootstrap_draws)
    source_paths=[]
    if a.demo:
        if (a.train_through,a.reference_year,a.evaluation_year)!=(2024,2025,2026): p.error("Demo requires default season split")
        raw,sprint=make_fixture()
    else:
        # Validate each file independently before concat so missing columns cannot become silent nulls.
        from .model import REQUIRED
        frames=[]
        for f in a.statcast:
            d=read_table(f)
            if missing:=sorted(set(REQUIRED)-set(d)): p.error(f"{f.name}: missing {missing}")
            frames.append(d)
        raw=pd.concat(frames,ignore_index=True)
        sprint=read_sprint(a.sprint)
        source_paths=[*a.statcast]+([a.sprint] if a.sprint else [])
    dest=a.out or Path("hitter_tool_grading_outputs")/datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    result=run(raw,sprint,cfg)
    available=result["grades"].query("season == @cfg.evaluation_year")
    batter=a.batter if a.batter is not None else int(available.batter.min())
    if not available.batter.eq(batter).any(): p.error("Requested batter is not in evaluation cohort")
    export(result,dest,source_paths,synthetic=a.demo)
    render(result,batter,cfg.evaluation_year,dest/"player_report.html",a.demo,a.player_name)
    print(f"{'SYNTHETIC DEMO' if a.demo else 'EXPERIMENTAL RESEARCH'} | {dest}")
    print(result["reference"].to_string(index=False))
    print(result["validation"].to_string(index=False))
if __name__=="__main__": main()
