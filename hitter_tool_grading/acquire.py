from __future__ import annotations

import argparse
from datetime import date
import json
import os
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import pandas as pd

from .model import REQUIRED, OPTIONAL, KEY, NORMAL, file_hash, read_sprint

YEARS = (2024, 2025, 2026)
COLS = REQUIRED + OPTIONAL
SUFFIXES = (".csv", ".csv.gz", ".parquet")
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".cache", "htg_inputs", "htg_inputs_refreshed", "htg_acquisition_cache", "hitter_tool_grading_outputs"}

def default_roots():
    home = Path.home()
    return [home / "Downloads/Respected_Plus_MLB_V1_Full_Package",
            home / "Documents/GitHub/mlb-hitter-dashboard-flask/data/cache/statcast",
            home / "Documents/GitHub/mlb-pitcher-dashboard-flask/data/cache/statcast",
            home / "Documents/GitHub/mlb-pitch-intelligence-flask/data/cache/statcast",
            home / "Documents/GitHub/baseball-video-scouting/data/raw/statcast",
            home / "Documents/GitHub", home / "Downloads/statcast_cache",
            home / "Downloads/hitter_reports/cache", home / "Downloads",
            home / "Documents", Path.cwd() / "data"]

def files_under(roots):
    seen = set()
    for root in roots:
        root = Path(root).expanduser()
        if not root.exists():
            continue
        candidates = [root] if root.is_file() else (
            Path(d) / f for d, dirs, names in os.walk(root)
            if not _prune(dirs) for f in names)
        for p in candidates:
            if p.name.lower().endswith(SUFFIXES) and p.resolve() not in seen:
                seen.add(p.resolve())
                yield p

def _prune(dirs):
    dirs[:] = [d for d in dirs if d.lower() not in SKIP_DIRS and not d.startswith(".")]
    return False

def header(path):
    if path.name.lower().endswith(".parquet"):
        import pyarrow.parquet as pq
        return list(pq.ParquetFile(path).schema_arrow.names)
    return list(pd.read_csv(path, nrows=0).columns)

def scan(roots, max_files=8000, inspect=False):
    results, errors = [], []
    for i, path in enumerate(files_under(roots)):
        if i >= max_files:
            break
        if path.stat().st_size < 1000:
            continue
        try:
            cols = set(header(path))
            if set(KEY + ["game_date", "batter", "description"]).issubset(cols):
                missing = sorted(set(REQUIRED) - cols)
                record = dict(path=str(path.resolve()), bytes=path.stat().st_size, missing_required=missing,
                              missing_optional=sorted(set(OPTIONAL)-cols), status="schema_candidate" if not missing else "incomplete_schema")
                if inspect and not missing:
                    data = read_projected(path, ["game_date", "game_type", "game_pk"])
                    data = data.loc[data.game_type.eq("R")].copy()
                    data["year"] = pd.to_datetime(data.game_date, errors="raise").dt.year
                    record["seasons"] = data.groupby("year").agg(rows=("game_pk","size"), games=("game_pk","nunique")).reset_index().to_dict("records")
                results.append(record)
            elif {"sprint_speed"}.issubset(cols) and ({"player_id","batter"} & cols):
                results.append(dict(path=str(path.resolve()), bytes=path.stat().st_size, status="sprint_candidate", columns=sorted(cols)))
        except Exception as exc:
            if "statcast" in str(path).lower() or "sprint" in str(path).lower():
                errors.append(dict(path=str(path), reason=str(exc)))
    return dict(candidates=results, relevant_errors=errors, max_files=max_files,
                note="Schema and optional counts only; not a coverage certification. ZIP and pickle caches are not automatically opened.")

def read_projected(path, cols):
    if path.name.lower().endswith(".parquet"):
        return pd.read_parquet(path, columns=cols)
    return pd.read_csv(path, usecols=cols, low_memory=False)

def normalize_frame(raw, extra_columns=()):
    columns = list(dict.fromkeys(COLS + list(extra_columns)))
    if missing := sorted(set(REQUIRED + list(extra_columns)) - set(raw)):
        raise ValueError(f"Required columns missing: {missing}")
    x = raw.loc[raw.game_type.eq("R"), [c for c in columns if c in raw]].copy()
    for c in OPTIONAL:
        if c not in x:
            x[c] = pd.NA
    x = x[columns]
    x["game_date"] = pd.to_datetime(x.game_date, errors="raise").dt.strftime("%Y-%m-%d")
    physical = x.description.astype("string").str.strip().str.lower().isin(NORMAL)
    for c in KEY:
        n = pd.to_numeric(x[c], errors="coerce")
        invalid = n.isna() | n.le(0) | n.mod(1).ne(0)
        if (invalid & (physical if c != "game_pk" else True)).any():
            raise ValueError(f"Invalid physical pitch key: {c}")
        x[c] = n.mask(invalid).astype("Int64")
    x = x.drop_duplicates()
    if x.loc[x[KEY].notna().all(axis=1)].duplicated(KEY).any():
        raise ValueError("Conflicting pitch keys in source; select a single reconciled cache.")
    return x

def load_sources(paths):
    frames, receipts = [], []
    for path in paths:
        path = Path(path).expanduser()
        if not path.is_file():
            raise ValueError(f"Supply exact source files, not folders: {path}")
        cols = header(path)
        if missing := sorted(set(REQUIRED) - set(cols)):
            raise ValueError(f"{path.name}: missing {missing}")
        data = normalize_frame(read_projected(path, [c for c in COLS if c in cols]))
        frames.append(data)
        receipts.append(dict(path=str(path.resolve()), sha256=file_hash(path), rows=len(data)))
    if not frames:
        return pd.DataFrame(columns=COLS), receipts
    return normalize_frame(pd.concat(frames, ignore_index=True)), receipts

def json_request(url, params):
    query = urlencode(params)
    with urlopen(Request(f"{url}?{query}", headers={"User-Agent":"hitter-tool-grading/2.0"}), timeout=60) as response:
        return json.load(response)

def official_games(year):
    payload = json_request("https://statsapi.mlb.com/api/v1/schedule", {"sportId":1,"season":year,"gameType":"R",
                "startDate":f"{year}-01-01","endDate":f"{year}-12-31"})
    games = {}
    unresolved = []
    for day in payload.get("dates", []):
        for game in day.get("games", []):
            if game.get("gameType") != "R":
                continue
            state = game.get("status", {}).get("abstractGameState", "")
            detail = game.get("status", {}).get("detailedState", "")
            if detail.lower() in {"cancelled","canceled","postponed"}:
                continue
            if state == "Final":
                g = int(game["gamePk"])
                official = game.get("officialDate") or day["date"]
                date.fromisoformat(official)
                if g in games and games[g] != official:
                    raise ValueError(f"Ambiguous schedule date for game {g}")
                games[g] = official
            else:
                unresolved.append((game.get("gamePk"), detail))
    if not games or unresolved:
        raise ValueError(f"Schedule not final/available for {year}: {unresolved[:10]}")
    return games

def game_counts(frame):
    return {int(k):int(v) for k,v in frame.groupby("game_pk").size().items()}

def missing_game_dates(frame,games):
    present = set(frame.game_pk.astype(int))
    missing = set(games) - present
    return sorted({games[g] for g in missing})

def atomic_csv(frame, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    frame.to_csv(tmp,index=False,compression="gzip" if target.name.endswith(".gz") else None)
    os.replace(tmp,target)

def acquire_day(day, expected, cache, fetch=None, retries=3, delay=1.0, extra_columns=()):
    path = cache / f"statcast_{day}.csv.gz"
    receipt = path.with_suffix(".receipt.json")
    if path.exists() or receipt.exists():
        if not (path.exists() and receipt.exists()):
            raise ValueError(f"Incomplete cache pair {path}; move incomplete file aside before retry")
        meta=json.loads(receipt.read_text(encoding="utf-8"))
        if meta.get("sha256")!=file_hash(path) or set(meta.get("games",[]))!=set(expected):
            raise ValueError(f"Cache receipt mismatch: {path}")
        frame=normalize_frame(pd.read_csv(path,low_memory=False),extra_columns)
        if set(frame.game_pk)!=set(expected) or not frame.game_date.eq(day).all():
            raise ValueError(f"Cached game/date mismatch: {path}")
        return frame
    if fetch is None:
        from pybaseball import statcast
        fetch=lambda d: statcast(start_dt=d,end_dt=d,verbose=False,parallel=False)
    for i in range(retries):
        try:
            frame=normalize_frame(fetch(day),extra_columns)
            if set(frame.game_pk)!=set(expected) or not frame.game_date.eq(day).all():
                raise ValueError(f"Expected {len(expected)} scheduled games on {day}; received {frame.game_pk.nunique()} regular-season games, missing {sorted(set(expected)-set(frame.game_pk))[:10]}")
            atomic_csv(frame,path)
            receipt.write_text(json.dumps(dict(date=day,games=sorted(expected),rows=len(frame),sha256=file_hash(path)),indent=2),encoding="utf-8")
            time.sleep(delay)
            return frame
        except Exception:
            if path.exists() or receipt.exists() or i == retries-1:
                raise
            time.sleep(delay*2**i)

def normalized_sprint(raw, year):
    aliases={"batter":("batter","player_id"),"competitive_runs":("competitive_runs","attempts","opportunities"),"sprint_speed":("sprint_speed",)}
    result = {}
    for key, opts in aliases.items():
        names = [c for c in opts if c in raw]
        if len(names)!=1:
            raise ValueError(f"Unrecognized or ambiguous Sprint Speed field {key}; actual headers: {list(raw.columns)}")
        result[key]=pd.to_numeric(raw[names[0]],errors="coerce")
    out = pd.DataFrame(result).assign(season=year)
    if out.empty or out.isna().any().any() or out.batter.le(0).any() or out.batter.mod(1).ne(0).any() or out.competitive_runs.lt(10).any() or out.competitive_runs.mod(1).ne(0).any() or not out.sprint_speed.between(10,40).all() or out.batter.duplicated().any():
        raise ValueError(f"Invalid Sprint Speed leaderboard for {year}")
    return out[["season","batter","sprint_speed","competitive_runs"]]

def prepare_inputs(sources, years, destination, cache, download_missing=False, sprint_source=None, download_sprint=False):
    if sprint_source and download_sprint:
        raise ValueError("Choose --sprint-source or --download-sprint, not both")
    if download_sprint and not set(years).intersection({2025,2026}):
        raise ValueError("Sprint Speed download requires 2025 or 2026")
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}; choose a new path")
    raw, source_receipts = load_sources(sources)
    seasons={}
    audits=[]
    for year in years:
        games=official_games(year)
        season=raw.loc[raw.game_date.astype(str).str.startswith(str(year))].copy()
        extra=set(season.game_pk.astype(int)) - set(games)
        if extra:
            raise ValueError(f"{year} cache has {len(extra)} unexpected regular-season games")
        missing=missing_game_dates(season,games)
        if missing and not download_missing:
            raise ValueError(f"{year}: {len(set(games)-set(season.game_pk))} games missing across {len(missing)} dates; add a source or --download-missing")
        chunks=[]
        for day in missing:
            expected={g for g,d in games.items() if d==day}
            fresh=acquire_day(day,expected,cache)
            season=season.loc[~season.game_pk.isin(expected)]
            chunks.append(fresh)
            print(f"{year} {day}: {len(fresh):,} cached/acquired pitches",flush=True)
        if chunks:
            season=normalize_frame(pd.concat([season,*chunks],ignore_index=True))
        if set(season.game_pk.astype(int)) != set(games):
            raise ValueError(f"{year}: season game coverage mismatch")
        seasons[year]=season
        counts=game_counts(season)
        audits.append(dict(season=year,expected_games=len(games),observed_games=len(counts),rows=len(season),
                           dates_reacquired=missing,game_rows=counts,official_game_dates=games))
    sprint=None
    if sprint_source:
        sprint=read_sprint(sprint_source)
    if download_sprint:
        from pybaseball import statcast_sprint_speed
        sprint=pd.concat([normalized_sprint(statcast_sprint_speed(y,min_opp=10),y) for y in years if y in (2025,2026)],ignore_index=True)
    destination.mkdir(parents=True,exist_ok=False)
    outputs={}
    for year,season in seasons.items():
        path=destination/f"statcast_{year}.csv.gz"
        atomic_csv(season,path)
        outputs[path.name]=file_hash(path)
    if sprint is not None:
        path=destination/"sprint_2025_2026.csv"
        atomic_csv(sprint,path)
        outputs[path.name]=file_hash(path)
    manifest=dict(status="GAME_ID_COVERAGE_PASS_PITCH_COMPLETENESS_REVIEW_REQUIRED",source_files=source_receipts,
                  seasons=audits,outputs=outputs, sprint_source=({"path":str(Path(sprint_source).resolve()), "sha256":file_hash(sprint_source)} if sprint_source else ("Baseball Savant via pybaseball; min_opp=10" if download_sprint else None)), note="Game presence is verified, not every pitch. Reconcile per-game physical pitch keys against independent source before publication.")
    (destination/"acquisition_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--scan",action="store_true")
    parser.add_argument("--root",type=Path,action="append",default=[])
    parser.add_argument("--inspect",action="store_true")
    parser.add_argument("--max-files",type=int,default=8000)
    parser.add_argument("--source",type=Path,nargs="+",default=[])
    parser.add_argument("--years",type=int,nargs="+",default=list(YEARS),choices=YEARS)
    parser.add_argument("--download-missing",action="store_true")
    parser.add_argument("--sprint-source",type=Path)
    parser.add_argument("--download-sprint",action="store_true")
    parser.add_argument("--out",type=Path,default=Path("data/htg_inputs"))
    parser.add_argument("--cache",type=Path,default=Path("data/htg_acquisition_cache"))
    args=parser.parse_args()
    if args.scan:
        print(json.dumps(scan(default_roots()+args.root,args.max_files,args.inspect),indent=2))
        return
    if not args.source and not args.download_missing:
        parser.error("Use --scan, supply --source files, or enable --download-missing")
    result=prepare_inputs(args.source,sorted(set(args.years)),args.out,args.cache,args.download_missing,args.sprint_source,args.download_sprint)
    print(result["status"])
    for row in result["seasons"]:
        print(f"{row['season']}: {row['observed_games']}/{row['expected_games']} games, {row['rows']:,} pitches")
    print(args.out/"acquisition_manifest.json")

if __name__=="__main__":
    main()
