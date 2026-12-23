"""Source reconciliation: columns, games, seasons, duplicates and pitch labels.

Nothing is repaired without evidence from the row itself or from its game. Every row that cannot
be trusted gets one RowReason; every repair and disagreement is counted.
"""
import re

import numpy as np
import pandas as pd

from .audit import blank, clean, num, token

SEASONS = (2025, 2026)
GAME_ID = re.compile(r"^20\d{6}-.+-\d+$")
LABELS = ["MyPitchType", "TaggedPitchType", "AutoPitchType"]
PITCH_TYPES = {
    "Four-Seam": "ff fa fastball fourseam fourseamfastball 4seam", "Two-Seam": "twoseam twoseamfastball 2s 2seam", "ChangeUp": "changeup ch change",
    "Curveball": "curveball cb curve", "Slider": "slider sl sweeper sw", "Cutter": "cutter cuttter ct", "Sinker": "sinker si",
    "Splitter": "splitter splittter sp splitchange", "Knuckleball": "knuckleball kn", "Other": "other", "Undefined": "undefined",
}
PITCH_TYPES = {alias: name for name, aliases in PITCH_TYPES.items() for alias in aliases.split()}
USABLE_TYPES = set(PITCH_TYPES.values()) - {"Other", "Undefined"}
SHAPE = ["RelSpeed", "InducedVertBreak", "HorzBreak", "SpinRate", "RelHeight", "RelSide", "Extension", "VertApprAngle", "HorzApprAngle"]
EVENT_FIELDS = ["Balls", "Strikes", "PitchCall", "KorBB", "PlayResult", "OutsOnPlay", "TaggedHitType"]
STRICT_FIELDS = ["GameUID", "Date", "Inning", "Top/Bottom", "PAofInning", "PitchofPA", "PitchNo", "PitcherThrows", "BatterSide", "Stadium", "PlateLocSide", "PlateLocHeight", *SHAPE]
IDENTITY_FIELDS = ["Pitcher", "PitcherId", "Batter", "BatterId"]


def pitch_type(value):
    t = clean(value).replace("-", "")
    return "Undefined" if not t else PITCH_TYPES.get(t, "Unmapped")


def resolve_labels(df):
    """Manual, then tagged, then automatic. Blank or Undefined falls through; an explicit Other does not."""
    label = pd.Series("Undefined", index=df.index, dtype="object")
    source = pd.Series("none", index=df.index, dtype="object")
    for c in LABELS:
        if c in df:
            v = df[c].map(pitch_type)
            take = label.eq("Undefined") & v.ne("Undefined")
            label[take], source[take] = v[take], c
    return label, source


def parse_date(s):
    """Dates only. Excel serials are converted; other bare numbers (displaced measurements) are not dates."""
    if pd.api.types.is_datetime64_any_dtype(s):
        out = pd.to_datetime(s, errors="coerce", utc=True)
    else:
        out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
        text = s[~blank(s)].astype(str).str.strip()
        n = pd.to_numeric(text, errors="coerce")
        serial = n[n.between(40000, 60000)]
        out[serial.index] = pd.to_datetime(serial, unit="D", origin="1899-12-30", utc=True).astype("datetime64[ns, UTC]")
        words = text[n.isna()]
        if len(words):
            out[words.index] = pd.to_datetime(words, errors="coerce", utc=True, format="mixed").astype("datetime64[ns, UTC]")
    return out.where(out.dt.year.between(2000, 2100))


def key_of(s):
    """Comparable form: numbers as numbers, everything else as cleaned text."""
    n = pd.to_numeric(s, errors="coerce") if not pd.api.types.is_datetime64_any_dtype(s) else pd.Series(np.nan, index=s.index)
    return pd.Series(np.where(n.notna(), n.round(9).astype(str), s.map(clean)), index=s.index, dtype="object")


def suffixed_columns(raw, df, rep):
    """Second copies (".1"): used only to fill blanks, and only where the row's second PitchUID agrees with its first."""
    uid2 = raw.get("PitchUID.1")
    has2 = ~blank(uid2) if uid2 is not None else pd.Series(False, index=raw.index)
    aligned = has2 & key_of(uid2).eq(key_of(raw["PitchUID"])) if uid2 is not None else has2
    rows = []
    for c in [c for c in raw.columns if re.search(r"\.\d+$", str(c))]:
        base = re.sub(r"\.\d+$", "", str(c))
        if base not in df or base == "PitchUID":
            continue
        a, b = df[base], raw[c]
        if "Date" in base:
            pa, pb = parse_date(a), parse_date(b)
            differ, usable = pa.notna() & pb.notna() & pa.dt.date.ne(pb.dt.date), pb.notna()
        else:
            differ, usable = key_of(a).ne(key_of(b)), pd.Series(True, index=raw.index)
        both = ~blank(a) & ~blank(b)
        want = blank(a) & ~blank(b)
        fill = want & aligned & usable
        if fill.any():
            df[base] = a.astype("object").where(~fill, b)
        rows.append({"Column": base, "BlankFilled": int(fill.sum()), "FillRefused": int((want & ~fill).sum()), "DifferAlignedRows": int((both & differ & aligned).sum()), "DifferMisalignedRows": int((both & differ & ~aligned).sum())})
    rep["Second-copy columns"] = pd.DataFrame(rows, columns=["Column", "BlankFilled", "FillRefused", "DifferAlignedRows", "DifferMisalignedRows"])
    extra = [c for c in raw.columns if str(c).startswith("Unnamed")]
    rep["facts"].update({"Rows with a second PitchUID": int(has2.sum()), "...agreeing with the first (aligned)": int(aligned.sum()), "...not agreeing (misaligned block, never used)": int((has2 & ~aligned).sum()),
                         "Rows with values in unnamed overflow columns": int((~raw[extra].isna()).any(axis=1).sum()) if extra else 0})


def identify_games(df, rep):
    """A row whose GameID is not a GameID is misaligned. It is recovered only if a known GameID sits in a neighboring
    column, the date matches it, and HomeTeam (left of the damage) matches that game."""
    gid, guid = df["GameID"].astype("string").str.strip(), df["GameUID"].astype("string").str.strip()
    ok = gid.str.match(GAME_ID).fillna(False).astype(bool) & ~blank(guid)
    pairs = pd.DataFrame({"i": gid[ok], "u": guid[ok]}).drop_duplicates()
    unique = pairs.groupby("i")["u"].nunique()
    known = pairs[pairs["i"].map(unique).eq(1)].set_index("i")["u"]
    df.loc[ok & ~gid.isin(known.index), "RowReason"] = "game_unidentified"
    mode = lambda c: df[ok].groupby(gid[ok])[c].agg(lambda x: x.mode().iloc[0] if x.notna().any() else pd.NA) if c in df else pd.Series(dtype="object")
    home, park = mode("HomeTeam"), mode("Stadium")
    day = df["_Date"].dt.strftime("%Y%m%d")
    recovered = 0
    for i in df.index[~ok]:
        found = {str(df.at[i, c]).strip() for c in ("League", "Level", "Stadium", "PitchUID", "EffectiveVelo") if c in df} & set(known.index)
        g = found.pop() if len(found) == 1 else None
        if g and day[i] == g[:8] and "HomeTeam" in df and clean(df.at[i, "HomeTeam"]) == clean(home.get(g)):
            if not blank(pd.Series([df.at[i, "GameID"]])).iloc[0]:
                df.at[i, "PitchUID"] = df.at[i, "GameID"]
            df.at[i, "GameID"], df.at[i, "GameUID"] = g, known[g]
            if "Stadium" in df:
                df.at[i, "Stadium"] = park.get(g)
            df.at[i, "GameRecovered"] = True
            recovered += 1
        else:
            df.at[i, "RowReason"] = "game_unidentified"
    rep["facts"].update({"Rows whose GameID is not a GameID": int((~ok).sum()), "...recovered from the row and its game": recovered, "...quarantined": int(df["RowReason"].eq("game_unidentified").sum())})


def assign_seasons(raw, df, rep):
    """Season needs Date and the GameID year to agree, or one of them with no valid date against it."""
    a = df["_Date"].dt.year
    b = pd.to_numeric(df["GameID"].astype("string").str.extract(r"^(20\d{2})\d{4}-", expand=False), errors="coerce").astype(float)
    season = a.where(a.notna(), b)
    contradicted = a.notna() & b.notna() & a.ne(b)
    rows, valid_other = [], pd.Series(False, index=df.index)
    for c in ["LocalDateTime", "UTCDate", "UTCDateTime"]:
        if c not in df:
            continue
        p = parse_date(df[c])
        other = p.notna() & season.notna() & p.dt.year.ne(season)
        valid_other |= other
        rows.append({"Column": c, "Agrees": int((p.notna() & ~other).sum()), "Blank": int(blank(df[c]).sum()), "NotADate": int((~blank(df[c]) & p.isna()).sum()), "DifferentValidYear": int(other.sum())})
    unresolved = contradicted | (valid_other & (a.isna() | b.isna())) | ~season.isin(SEASONS)
    df["Season"] = season.where(~unresolved).astype("Int64")
    df.loc[unresolved & df["RowReason"].isna(), "RowReason"] = "season_unresolved"
    # what the first audit counted: naive parsing of blank-filled columns, where bare numbers become 1970
    naive = {}
    for c in ["Date", "LocalDateTime", "UTCDate", "UTCDateTime"]:
        if c in raw:
            x = raw[c].astype("object")
            if c + ".1" in raw:
                x = x.where(x.notna(), raw[c + ".1"])
            naive[c] = pd.to_datetime(x, errors="coerce", utc=True).dt.year
    naive["GameID"] = pd.to_numeric(raw["GameID"].astype("string").str.extract(r"^(20\d{2})", expand=False), errors="coerce")
    flagged = pd.DataFrame(naive).astype(float).nunique(axis=1).gt(1)
    genuine = contradicted | valid_other
    rep["Season evidence by column"] = pd.DataFrame(rows, columns=["Column", "Agrees", "Blank", "NotADate", "DifferentValidYear"])
    rep["facts"].update({"Season disagreements under the first audit's parsing": int(flagged.sum()), "...parsing or displaced-number artifacts": int((flagged & ~genuine).sum()), "...genuine disagreements between valid dates": int((flagged & genuine).sum()),
                         "Date year contradicts GameID year": int(contradicted.sum()), "Rows with no usable season": int(unresolved.sum())})


def collapse_duplicates(df, rep):
    """Keep the last copy as before. Complementary blanks are filled; contradictions are resolved later or quarantined."""
    uid = df["PitchUID"].astype("string").str.strip()
    known = ~blank(uid)
    dup = known & uid.duplicated(keep=False)
    kinds, columns, alternatives = {}, {}, {}
    sub = df[dup]
    keys = {c: key_of(sub[c]) for c in sub.columns if c not in ("RowReason", "_Date")}
    material = [c for c in [*EVENT_FIELDS, *STRICT_FIELDS, *LABELS, *IDENTITY_FIELDS] if c in keys]
    empty = {"", "undefined"}
    label = resolve_labels(sub)[0] if len(sub) else None
    tables = pd.DataFrame(keys)
    for _, g in tables.groupby(uid[dup], sort=False):
        ix = list(g.index)
        keep = ix[-1]
        differ = [c for c in g.columns if g[c].nunique() > 1]
        kind = "identical" if not differ else "metadata_only"
        for c in differ:
            if c not in material:
                continue
            values = {v for v in g[c] if v not in empty}
            if len(values) <= 1 and c not in LABELS:
                if g.at[keep, c] in empty and values:
                    df.at[keep, c] = df.at[next(i for i in ix if g.at[i, c] not in empty), c]
                kind = "completed_from_other_copy" if kind in ("identical", "metadata_only") else kind
            elif c in IDENTITY_FIELDS:
                df.at[keep, "IdentityConflict"] = True
                kind = "player_identity_differs" if kind in ("identical", "metadata_only", "completed_from_other_copy") else kind
            elif c in STRICT_FIELDS:
                df.at[keep, "RowReason"] = df.at[keep, "RowReason"] if isinstance(df.at[keep, "RowReason"], str) else "duplicate_conflict"
                kind = "unresolved_conflict"
            elif c in EVENT_FIELDS:
                alternatives[keep] = [{f: df.at[i, f] for f in EVENT_FIELDS if f in df} for i in ix]
                kind = kind if kind == "unresolved_conflict" else "event_conflict"
            columns[c] = columns.get(c, 0) + 1
        if label.loc[ix].nunique() > 1:
            real = set(label.loc[ix]) - {"Undefined"}
            if len(real) == 1:
                src = next(i for i in ix if label[i] in real)
                for c in LABELS:
                    if c in df:
                        df.at[keep, c] = df.at[src, c]
            else:
                df.at[keep, "LabelConflict"] = True
                kind = "label_conflict" if kind not in ("unresolved_conflict", "event_conflict") else kind
        kinds[kind] = kinds.get(kind, 0) + 1
    drop = known & uid.duplicated(keep="last")
    rep["Duplicate pitches"] = pd.DataFrame(sorted(kinds.items()), columns=["Class", "Pitches"])
    rep["Material columns that differ between copies"] = pd.DataFrame(sorted(columns.items(), key=lambda x: -x[1]), columns=["Column", "Pitches"])
    rep["facts"].update({"Duplicate rows collapsed": int(drop.sum()), "Rows with no PitchUID (cannot be matched)": int((~known).sum())})
    return df[~drop].copy(), alternatives


def reconcile(raw):
    """Returns one row per pitch with RowReason, plus aggregate reports and unresolved event alternatives."""
    rep = {"facts": {}}
    df = raw[[c for c in raw.columns if not re.search(r"\.\d+$", str(c)) and not str(c).startswith("Unnamed")]].copy()
    df["_Row"] = np.arange(len(df))
    for c in ("GameID", "GameUID", "PitchUID", "Stadium", *EVENT_FIELDS, *LABELS):
        if c in df:
            df[c] = df[c].astype("object")
    suffixed_columns(raw, df, rep)
    df["RowReason"] = pd.Series(pd.NA, index=df.index, dtype="object")
    df["GameRecovered"], df["IdentityConflict"], df["LabelConflict"] = False, False, False
    df["_Date"] = parse_date(df["Date"])
    identify_games(df, rep)
    assign_seasons(raw, df, rep)
    df, alternatives = collapse_duplicates(df, rep)
    df["PitchType"], df["LabelSource"] = resolve_labels(df)
    df.loc[df["LabelConflict"], "PitchType"] = "Conflicting"
    for c in ["PlateLocSide", "PlateLocHeight", *SHAPE]:
        if c in df:
            df[c] = num(df, c)
    hand = lambda c: token(df[c]).map({"r": "R", "right": "R", "l": "L", "left": "L", "s": "S", "switch": "S"}).fillna("Unknown")
    df["PitcherHand"], df["BatterHand"] = hand("PitcherThrows"), hand("BatterSide")
    df["Park"] = (df["Stadium"] if "Stadium" in df else pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str)
    df["_Group"] = df["GameUID"].astype("string").str.strip()
    return df, rep, alternatives
