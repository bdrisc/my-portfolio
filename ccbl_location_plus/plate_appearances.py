"""Event definitions, count sequences and plate-appearance validation."""
import numpy as np
import pandas as pd

from .audit import HITS, STRIKEOUT, WALK, blank, clean, col, num, token
from .reconcile import EVENT_FIELDS

BALLS = {"ballcalled", "ballindirt", "pitchout", "ballintentional"}
STRIKES = {"strikecalled", "strikeswinging", "strikeswingingblocked", "foultip"}
FOULS = {"foulball", "foulballfieldable", "foulballnotfieldable"}
IN_PLAY = {"inplay", "inplaynoout", "inplayrun"}
FIELD_OUTS = {"out", "error", "fielderschoice", "fielderschoiceout", "sacrifice", "sacrificefly"}
PA_REASONS = ["contains_quarantined_pitch", "pa_position_unknown", "intentional_walk", "interference", "sacrifice_bunt", "sequence_gap", "unknown_call", "event_conflict",
              "in_play_without_result", "count_inconsistent", "pitch_after_terminal_event", "batter_inconsistent", "incomplete"]


def classify(df, b, s):
    """One pitch at a time: the event it ends the PA with (if any), the count that follows, and any contradiction.

    Errors and fielder's choices are outs, as in the wOBA denominators behind the weights. Base-running results
    (stolen base, caught stealing) never change the batter's event.
    """
    call, kbb, par, res = (token(col(df, c)) for c in ("PitchCall", "KorBB", "PAResult", "PlayResult"))
    hit = token(col(df, "TaggedHitType")) + " " + token(col(df, "AutoHitType"))
    walk, k = kbb.isin(WALK) | par.isin(WALK), kbb.isin(STRIKEOUT) | par.isin(STRIKEOUT)
    ball, strike, foul, bip, hbp = call.isin(BALLS), call.isin(STRIKES), call.isin(FOULS), call.isin(IN_PLAY), call.eq("hitbypitch")
    fielded, is_hit = res.isin(FIELD_OUTS), res.isin(set(HITS))
    interference = call.str.contains("interference") | res.str.contains("interference")
    event = pd.Series(None, index=df.index, dtype="object")
    event[bip & is_hit] = res[bip & is_hit].map(HITS)
    event[bip & fielded] = "Out"
    event[strike & s.ge(2)] = "Out"
    event[foul & s.ge(2) & k] = "Out"  # two-strike bunt foul (or caught foul tip) scored a strikeout
    event[ball & b.ge(3)] = "BB"
    event[hbp] = "HBP"
    intentional = call.eq("ballintentional") | kbb.eq("intentionalwalk") | par.eq("intentionalwalk")
    event[ball & walk & intentional] = "BB"
    conflict = ((bip & (walk | k)) | (is_hit & ~bip) | (hbp & k) | (hbp & walk & b.ge(3))  # ball four or hit batter: cannot tell
                | (ball & k) | (ball & walk & b.lt(3) & ~intentional) | (strike & walk) | (foul & walk) | (strike & k & s.lt(2)) | (foul & k & s.lt(2)) | (foul & fielded) | (walk & k))
    known = ball | strike | foul | bip | hbp | interference
    problem = pd.Series(None, index=df.index, dtype="object")
    problem[bip & ~is_hit & ~fielded] = "in_play_without_result"
    problem[conflict] = "event_conflict"
    problem[~known] = "unknown_call"
    return pd.DataFrame({"Event": event, "NextB": b + ball, "NextS": s + (strike | (foul & s.lt(2))), "Problem": problem, "Intentional": intentional, "Interference": interference,
                         "SacBunt": bip & res.eq("sacrifice") & hit.str.contains("bunt"),
                         "f_hbp_recorded_as_walk_resolved": hbp & walk & b.lt(3), "f_hbp_recorded_as_walk_at_3_balls": hbp & walk & b.ge(3), "f_two_strike_foul_strikeout": foul & k & s.ge(2),
                         "f_walk_without_KorBB": ball & b.ge(3) & ~walk, "f_strikeout_without_KorBB": strike & s.ge(2) & ~k, "f_strikeout_with_baserunning_or_reach": k & ~blank(res) & ~res.isin({"undefined", "out"}),
                         "f_fielding_result_on_pitch_not_in_play": fielded & ~bip & ~(strike & s.ge(2)), "f_sacrifice_without_hit_type": bip & res.eq("sacrifice") & ~hit.str.contains("bunt|ground|fly|line|popup"),
                         "f_sacrifice_tagged_groundball": bip & res.eq("sacrifice") & hit.str.contains("ground") & ~hit.str.contains("bunt")})


def excluded_events(c, key, last):
    """Plate appearances removed by definition, given classified pitches."""
    ends_walk = (c["Event"].eq("BB") | c["Intentional"]) & last
    any_int = c["Intentional"].groupby(key).transform("any")
    out = pd.Series(None, index=c.index, dtype="object")
    out[(c["SacBunt"] & last).groupby(key).transform("any")] = "sacrifice_bunt"
    out[c["Interference"].groupby(key).transform("any")] = "interference"
    out[any_int & ends_walk.groupby(key).transform("any")] = "intentional_walk"
    return out


def candidate_keys(df):
    """Two independent PA reconstructions per game: recorded position, and resets of PitchofPA."""
    d = df.sort_values(["_Group", "_no", "_Row"], kind="stable")
    half = token(col(d, "Top/Bottom")).str[:3].where(lambda x: x.isin(["top", "bot"]))
    parts = [d["_Group"], num(d, "Inning"), half, num(d, "PAofInning")]
    full = ~pd.concat([p.isna() for p in parts], axis=1).any(axis=1)
    key = pd.Series(pd.NA, index=d.index, dtype="object")
    key[full] = (parts[0].astype(str) + "|" + parts[1].astype(str) + "|" + half.astype(str) + "|" + parts[3].astype(str))[full]
    before, after = key.groupby(d["_Group"]).ffill(), key.groupby(d["_Group"]).bfill()
    key[~full & before.eq(after).fillna(False)] = before[~full & before.eq(after).fillna(False)]  # same PA on both sides
    p = d["_pp"]
    prev = p.groupby(d["_Group"]).shift()
    reset = (prev.isna() | p.eq(1) | p.le(prev)).astype(int).groupby(d["_Group"]).cumsum()
    return {"recorded position": key.reindex(df.index), "PitchofPA resets": (d["_Group"].astype(str) + "|R" + reset.astype(str)).where(p.notna()).reindex(df.index)}


def replay(call):
    b = s = 0
    out = []
    for c in call:
        out.append((b, s))
        b += c in BALLS
        s += c in STRIKES or (c in FOULS and s < 2)
    return out


def assess(df, key):
    """Validate every PA under one key. Returns row-level counts, events, one PA reason and diagnostic flags."""
    d = df.assign(_key=key.where(key.notna(), "?" + df["_Row"].astype(str)), _nokey=key.isna()).sort_values(["_key", "_pp", "_no", "_Row"], kind="stable")
    k = d["_key"]
    g = d.groupby("_key", sort=False)
    last, first = ~k.duplicated(keep="last"), ~k.duplicated()
    seq = d["_pp"].eq(g.cumcount() + 1).groupby(k).transform("all")
    b, s = num(d, "Balls"), num(d, "Strikes")

    def check(b, s):
        c = classify(d, b, s)
        legal = b.isin([0, 1, 2, 3]) & s.isin([0, 1, 2])
        start = ~first | (b.eq(0) & s.eq(0))
        nb, ns = b.groupby(k).shift(-1), s.groupby(k).shift(-1)
        step = last | c["Event"].notna() | (nb.eq(c["NextB"]) & ns.eq(c["NextS"]))
        return c, legal, start, step

    c, legal, start, step = check(b, s)
    fine = (legal & start & step & c["Problem"].isna()).groupby(k).transform("all")
    call = token(col(d, "PitchCall"))
    kbb = token(col(d, "KorBB"))
    repaired = pd.Series(False, index=d.index)
    todo = seq & ~fine & call.isin(BALLS | STRIKES | FOULS | IN_PLAY | {"hitbypitch"}).groupby(k).transform("all")
    b2, s2 = b.copy(), s.copy()
    for _, ix in d.index[todo].to_series().groupby(k[todo], sort=False):
        ix = list(ix)
        counts = replay(call[ix])
        fb, fs = counts[-1]
        # a rebuilt count is accepted only when something independent confirms where it ended
        confirmed = (b[ix[-1]] == fb and s[ix[-1]] == fs) or (kbb[ix[-1]] in WALK and fb == 3) or (kbb[ix[-1]] in STRIKEOUT and fs == 2)
        if confirmed and all(x <= 3 and y <= 2 for x, y in counts):
            b2[ix], s2[ix], repaired[ix] = [float(x) for x, _ in counts], [float(y) for _, y in counts], True
    if repaired.any():
        c2, l2, st2, sp2 = check(b2, s2)
        good = repaired & (l2 & st2 & sp2 & c2["Problem"].isna()).groupby(k).transform("all") & ~(c2["Event"].notna() & ~last).groupby(k).transform("any")
        repaired = good
        b, s = b.where(~good, b2), s.where(~good, s2)
        c, legal, start, step = check(b, s)
    anyof = lambda m: m.groupby(k).transform("any")
    who = d["_batter"]
    known = who.where(who.ne(""))
    seen = known.groupby(k).ffill()
    switches = (seen.notna() & seen.groupby(k).shift().notna() & seen.ne(seen.groupby(k).shift())).groupby(k).transform("sum")
    distinct = known.groupby(k).transform("nunique")
    excl = excluded_events(c, k, last)
    tests = {
        "contains_quarantined_pitch": anyof(d["RowReason"].notna()), "pa_position_unknown": d["_nokey"], "intentional_walk": excl.eq("intentional_walk"), "interference": excl.eq("interference"), "sacrifice_bunt": excl.eq("sacrifice_bunt"),
        "sequence_gap": ~seq, "unknown_call": anyof(c["Problem"].eq("unknown_call")), "event_conflict": anyof(c["Problem"].eq("event_conflict")), "in_play_without_result": anyof(c["Problem"].eq("in_play_without_result")),
        "count_inconsistent": anyof(~(legal & start & step)), "pitch_after_terminal_event": anyof(c["Event"].notna() & ~last), "batter_inconsistent": switches.gt(1) | distinct.gt(2),
        "incomplete": ~anyof(c["Event"].notna())}
    reason = pd.Series(None, index=d.index, dtype="object")
    for name in reversed(PA_REASONS):
        reason[tests[name].astype(bool)] = name
    out = pd.DataFrame({"_PAKey": k, "Balls": b, "Strikes": s, "Event": c["Event"], "PAReason": reason, "count_repaired": repaired, "batter_substitution": switches.eq(1) & distinct.eq(2),
                        "batter_side_changes": d["BatterHand"].where(d["BatterHand"].isin(["L", "R"])).groupby(k).transform("nunique").gt(1), "last_in_pa": last})
    for x in c.columns[c.columns.str.startswith("f_")]:
        out[x[2:]] = c[x].astype(bool)
    for name in PA_REASONS:
        out["t_" + name] = tests[name].astype(bool)
    return out.reindex(df.index)


def settle_event_conflicts(df, alternatives):
    """Two copies of a pitch disagree on its event: keep the copy that fits the counts around it, if exactly one does."""
    settled = 0
    key = candidate_keys(df)["recorded position"]
    for i, options in alternatives.items():
        if i not in df.index or isinstance(df.at[i, "RowReason"], str):
            continue
        pa = df.index[key.eq(key[i]).fillna(False)] if pd.notna(key[i]) else [i]
        fits = []
        for o in options:
            t = df.loc[pa].copy()
            for f, v in o.items():
                t.at[i, f] = v
            t["RowReason"] = t["RowReason"].where(t.index != i, None)
            a = assess(t, key[pa])
            if a["PAReason"].isna().all() and not a["count_repaired"].any():
                fits.append(o)
        distinct = {tuple(clean(v) for v in o.values()) for o in fits}
        if len(distinct) == 1:
            for f, v in fits[0].items():
                df.at[i, f] = v
            settled += 1
        else:
            df.at[i, "RowReason"] = "duplicate_conflict"
    return settled


def build(df, alternatives, rep):
    """Choose the better-validated reconstruction game by game, then attach counts, events and reasons."""
    df = df.copy()
    df["_no"], df["_pp"] = num(df, "PitchNo"), num(df, "PitchofPA")
    ids = col(df, "BatterId")
    names = token(col(df, "Batter"))
    df["_batter"] = token(ids).str.replace(r"\.0$", "", regex=True).where(~blank(ids), names)
    settled = settle_event_conflicts(df, alternatives)
    results = {m: assess(df, k) for m, k in candidate_keys(df).items()}
    structural = {"sequence_gap", "count_inconsistent", "pa_position_unknown", "pitch_after_terminal_event", "batter_inconsistent"}
    score = pd.DataFrame({m: (~a["PAReason"].isin(structural)).groupby(df["_Group"]).sum() for m, a in results.items()})
    first, second = results
    pick = pd.Series(np.where(score[second].gt(score[first]), second, first), index=score.index)
    use = df["_Group"].map(pick).eq(second).fillna(False).astype(bool)
    out = results[first].copy()
    out.loc[use] = results[second].loc[use]
    rep["PA reconstruction by game"] = pick.value_counts().rename_axis("Method").reset_index(name="Games")
    rep["facts"].update({"Event conflicts between copies settled by surrounding counts": settled, "Rows sharing GameUID and PitchNo": int(df.duplicated(["_Group", "_no"], keep=False).sum())})
    df = df.drop(columns=["Balls", "Strikes"]).join(out)
    df["TerminalEvent"] = df["Event"].where(df["PAReason"].isna())
    df["Count"] = df["Balls"].fillna(-1).astype(int).astype(str) + "-" + df["Strikes"].fillna(-1).astype(int).astype(str)
    return df
