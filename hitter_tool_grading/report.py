
from html import escape
from pathlib import Path
import math

from .model import TOOLS, VERSION

def fmt(value, digits=1):
    try:
        return f"{float(value):.{digits}f}" if math.isfinite(float(value)) else "—"
    except (TypeError,ValueError):
        return "—"

def metric_fmt(tool, value):
    try:
        if tool in ("contact","discipline","game_power"): return f"{float(value)*100:+.1f} pp" if tool != "game_power" and math.isfinite(float(value)) else (f"{float(value)*100:.1f}%" if math.isfinite(float(value)) else "—")
        if tool == "raw_power": return f"{float(value):.1f} mph" if math.isfinite(float(value)) else "—"
        if tool == "run": return f"{float(value):.1f} ft/s" if math.isfinite(float(value)) else "—"
    except (TypeError,ValueError): pass
    return "—"

def render(result, batter: int, season: int, dest: Path, synthetic=False, player_name=None):
    g=result["grades"].query("batter == @batter and season == @season")
    if len(g)!=5: raise ValueError("Requested player-season has no profile.")
    support=result["supporting"].query("batter == @batter and season == @season").iloc[0]
    ref=result["config"]["reference_year"]
    title=escape(player_name or f"MLBAM {batter}") if not synthetic else f"Synthetic hitter {batter}"
    rows=[]
    for tool,label in TOOLS.items():
        r=g.loc[g.tool.eq(tool)].iloc[0]
        available=bool(r.grade_available)
        width=max(0,min(100,(r.grade-20)/60*100)) if available else 0
        interval=f"{fmt(r.grade_low,0)}–{fmt(r.grade_high,0)}" if math.isfinite(r.grade_low) and math.isfinite(r.grade_high) else "Not estimated"
        note= "Approx. game-bootstrap interval" if interval!="Not estimated" else "No interval available"
        evidence=(f"Observed {fmt(r.observed*100)}% · Expected {fmt(r.expected*100)}%"
                   if tool in ("contact","discipline") and math.isfinite(r.observed) else
                   f"{int(r.n):,} {'runs' if tool=='run' else 'eligible observations'}")
        n=f"{int(r.n):,}"
        games=f"{int(r.games):,}" if math.isfinite(r.games) else "—"
        rows.append(f"""<div class="tool"><div class="skill"><strong>{escape(label)}</strong><small>{escape(evidence)}</small></div>
<div><div class="bar" role="img" aria-label="{'Grade '+fmt(r.grade,0) if available else 'Grade unavailable'}"><i style="width:{width:.3f}%"></i><b></b></div><div class="ticks"><span>20</span><span>50</span><span>80</span></div></div>
<div class="stat"><strong>{fmt(r.grade,0)}</strong><small>{escape(metric_fmt(tool,r.skill_value)) if available else 'Unavailable'}</small></div>
<div class="sample"><strong>{n} / {games}</strong><small>n / games</small><small>{escape(interval)} · {escape(note)}</small><small>{escape(r.eligible_reason)}</small><small>{escape(r.publication_status)}</small></div></div>""")
    validation=result["validation"]
    vr=[]
    for tool in ("contact","discipline"):
        v=validation.query("tool == @tool and season == @season")
        for r in v.itertuples():
            vr.append(f"<tr><td>{escape(r.tool)}</td><td>{escape(r.model)}</td><td>{r.n:,}</td><td>{r.brier:.4f}</td><td>{r.log_loss:.4f}</td></tr>")
    geometry=escape(result["config"].get("geometry","native"))
    architecture=escape(result["config"].get("architecture","logistic context + location"))
    extras=""
    if "decision_support" in result:
        d=result["decision_support"].query("batter == @batter and season == @season")
        labels={"attack":"In-zone attack propensity","chase":"Shared-model chase avoidance","decision":"Modeled decision utility"}
        sections=[]
        for r in d.itertuples():
            sections.append(f"<tr><td>{escape(labels.get(r.tool,r.tool))}</td><td>{fmt(r.grade,0)}</td><td>{r.n:,}</td></tr>")
        extras=f'<h2>Supporting decision research</h2><table><thead><tr><th>Measurement</th><th>Experimental grade</th><th>Opportunities</th></tr></thead><tbody>{"".join(sections)}</tbody></table><p class="content">These measures do not enter the primary five grades. Attack propensity is not inherently positive. Modeled decision utility uses observational swing/take contrasts and a count-value proxy, not causal effects or official run value.</p>'
    banner="SYNTHETIC EXAMPLE — NOT MLB RESULTS" if synthetic else "EXPERIMENTAL RESEARCH — NOT A SCOUTING VERDICT"
    css="""*{box-sizing:border-box}body{margin:0;background:#eef1f2;color:#172b32;font:15px system-ui,sans-serif}main{max-width:1060px;margin:28px auto;background:white;padding:30px 36px;box-shadow:0 5px 24px #172b3212}header{background:#17343d;color:white;padding:24px 28px;border-radius:6px;display:flex;justify-content:space-between;align-items:center;gap:15px}h1{font-size:32px;margin:4px 0}h2{font-size:20px;margin:28px 0 12px}p{line-height:1.55}small{display:block;color:#54666c;font-size:12px;line-height:1.45}header small{color:#d1e1e5}.flag{font-size:12px;font-weight:700;letter-spacing:.07em;color:#ffe3a6}.tool{display:grid;grid-template-columns:1.35fr 1.35fr .65fr 1.25fr;gap:20px;border-bottom:1px solid #e1e7e9;padding:16px 0;align-items:center}.skill strong{font-size:15px}.stat strong{font-size:30px}.bar{height:12px;background:#e5ecee;position:relative;border-radius:4px;overflow:hidden}.bar i{display:block;background:#237d70;height:100%;border-radius:4px}.bar b{position:absolute;height:100%;width:2px;background:#263f46;left:50%;top:0}.ticks{display:flex;justify-content:space-between;font-size:11px;color:#62767e;margin-top:4px}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.tile{border:1px solid #dce4e7;padding:13px;border-radius:4px}.tile strong{display:block;font-size:24px}.content{padding:12px 16px;background:#f3f6f6;border-left:3px solid #327c72;font-size:13px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:9px;border-bottom:1px solid #e1e7e9;text-align:left}th{background:#eff4f4}footer{margin-top:24px;color:#54666c;font-size:12px}@media(max-width:700px){main{margin:0;padding:18px}.tool{grid-template-columns:1fr 1fr;gap:10px}.stats{grid-template-columns:repeat(2,1fr)}header{display:block}h1{font-size:24px}}@media print{body{background:white}main{max-width:none;margin:0;box-shadow:none;padding:8px}.tool,.tile{break-inside:avoid}header{-webkit-print-color-adjust:exact;print-color-adjust:exact}}"""
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Hitter skill evaluation — {title}</title><style>{css}</style></head><body><main>
<header><div><div class="flag">{banner}</div><h1>{title}</h1><small>{season} · Statcast hitter skill evaluation</small></div><div><strong>{VERSION}</strong><small>{ref} fixed reference · {geometry}</small><small>{architecture}</small></div></header>
<h2>Skill profile</h2><p>20–80 statistical grades (50 = qualified reference mean; 10 points = one reference SD before clipping). No overall grade, defensive grades or future projection.</p>
{''.join(rows)}
<h2>Supporting measurements</h2>
<div class="stats">
<div class="tile"><small>Recognized swing contact</small><strong>{fmt(support.contact_rate*100)}%</strong><small>n={int(support.recognized_swings):,}</small></div>
<div class="tile"><small>Geometric chase rate</small><strong>{fmt(support.chase_rate*100)}%</strong><small>n={int(support.located_outside_pitches):,}</small></div>
<div class="tile"><small>Mean available bat speed</small><strong>{fmt(support.mean_measured_bat_speed)} mph</strong><small>n={int(support.bat_speed_n):,}; not Savant qualified average</small></div>
<div class="tile"><small>Hard-hit rate</small><strong>{fmt(support.hard_hit_rate*100)}%</strong><small>n={int(support.tracked_bip):,}</small></div>
</div>
{extras}<h2>Model diagnostics · {season}</h2><table><thead><tr><th>Skill</th><th>Model</th><th>Pitches</th><th>Brier ↓</th><th>Log loss ↓</th></tr></thead><tbody>{''.join(vr)}</tbody></table>
<p class="content">The contact and discipline grades reflect shrunken residuals against a pitch-context and location reference, not causal ability or a full hit-tool estimate. EV90 is an observed contact proxy, not measured raw power. Barrel% uses classified batted balls. Sprint Speed is an external measured season statistic. Sample intervals condition on the fitted model and reference. Missing data remain missing. Model comparison does not establish future performance.</p>
<footer>Brendan Driscoll · Independent research · Source: Baseball Savant / Statcast (or synthetic demo) · {VERSION}</footer></main></body></html>"""
    Path(dest).write_text(html,encoding="utf-8")
