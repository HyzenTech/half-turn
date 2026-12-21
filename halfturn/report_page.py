"""Phase 4: render one HTML report per club and match (halfturn.report builds the numbers).

Self-contained page in Opposition Scout's board style (its colours, borders and type stack); pitches are
inline SVG drawn by the page's own script from the embedded numbers. No video frames, ever.
Written to build/reports/ (git-ignored: the numbers come from SoccerNet labels, research use only).
"""
from __future__ import annotations

import html
import json

from halfturn.report import LOW_N

HOW_SURE = ("<b>How sure:</b> on synthetic players with a known truth the 3D angle was off by 7.6 degrees on average "
            "(check 2, a best case); on real broadcast receptions from matches it had not seen, one reviewer agreed "
            "within one of 8 arrows on 78% (check 3b, 95% interval 70 to 85%). The first version failed that test at 67% "
            "(check 3).")

WEAK_SPOTS = [
    "Check 3 FAILED: the first rule read the body too early, and a coach agreed within one arrow on only 67% (81 of "
    "121) against a 75% line. The rule now reads 0.32 s later and passed check 3b (78%), but its 95% interval (70 to 85%) reaches "
    "below the line, and 3D beat the 2D baseline by too little to be sure (McNemar p = 0.42).",
    "Check 6 FAILED: 3D pose did not tell pass, shot, challenge and run apart better than 2D on unseen matches "
    "(macro-F1 0.483 against 0.523; difference -0.041, 95% interval -0.149 to +0.060). Challenge ended with 77 "
    "labelled windows, 3 under the pre-registered 80, and shot with 28.",
    "Check 2's players are synthetic, and synthetic players are easier than real ones (clean renders, no motion blur, "
    "compression, crowding or real kits), so its 7.6 degree error is a best case.",
    "Receptions are the finder's candidates, not confirmed by an analyst: it finds every reception (check 4, recall "
    "100%) but about 44% of candidates are not receptions (precision 56%).",
    "Only short clips: SoccerNet GSR has 30 s clips around events, 14 to 21 per match here, not the whole match. "
    "Clubs have no names in the labels, and some players have no shirt number (shown as a track).",
    "Players far from the camera are small and their pose is noisy; frames without a camera fit are skipped.",
    "One reviewer, who is also the client, scored every check. Speed (check 5: 30 s per 30 s clip on a laptop GPU) is measured from labelled clips, not raw video.",
    "Closed is not a mistake: shielding near the touchline is often right. The report does not grade players.",
]

LIMITS = ("Half-Turn v1. Numbers come from the labels of SoccerNet Game State Reconstruction (Somers et al., "
          "CVPRW 2024; Hugging Face lists GPL-3.0, SoccerNet's FAQ says research use only, not commercial) and the "
          "tool's own pose estimates (RTMPose 2D, VideoPose3D 3D). No video frames are shown. Angles are estimates, "
          "not truth, and the report does not grade players.")

CSS = """
:root { --ink:#0c3b22; --paper:#fff8d6; --page:#f4efd9; --muted:#4f6b5a; --line:#c9c2a3; --grey:#8d9a8f;
  --you:#ffd21a; --pitch:#1f5c46; --pline:#f6f3e7; --open:#2fbf71; --half:#ffd21a; --closed:#ff6b6b; }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink);
  font:15px/1.45 "Archivo", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width:1100px; margin:0 auto; padding:18px 16px 50px; }
header.top { border-bottom:4px solid var(--ink); padding-bottom:10px; margin-bottom:14px; }
.kicker { font-weight:800; font-size:12px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); }
h1 { font-size:34px; line-height:1.05; margin:2px 0 4px; font-weight:900; font-stretch:85%; }
.sub { color:var(--muted); font-weight:600; }
.summary { background:var(--paper); border:3px solid var(--ink); box-shadow:6px 6px 0 var(--you); padding:10px 14px; margin:0 0 20px; }
.summary h2 { font-size:15px; margin:0 0 6px; font-weight:800; }
.summary ol { margin:0; padding:0; list-style:none; }
.summary li { padding:3px 0; border-top:1px solid var(--line); display:grid; grid-template-columns:34px 1fr; gap:6px; }
.summary li:first-child { border-top:0; }
section.q { background:var(--paper); border:3px solid var(--ink); margin:0 0 18px; padding:12px 14px 14px; }
section.q > h2 { font-size:19px; margin:0; font-weight:900; display:flex; gap:10px; align-items:baseline; }
section.q > h2 .id { background:var(--ink); color:var(--paper); padding:1px 7px; font-size:14px; }
.qsum { margin:4px 0 10px; color:var(--muted); font-weight:600; }
.cols { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.1fr); gap:16px; align-items:start; }
table.nums { width:100%; border-collapse:collapse; font-size:14px; font-variant-numeric:tabular-nums; }
table.nums th { text-align:right; font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted);
  font-weight:800; padding:2px 6px; border-bottom:2px solid var(--ink); }
table.nums th:first-child, table.nums td:first-child { text-align:left; }
table.nums td { padding:5px 6px; border-bottom:1px solid var(--line); text-align:right; }
tr.low td { color:var(--grey); }
tr.me td { background:var(--you); color:var(--ink); font-weight:800; }
.picker { margin:0 0 12px; font-weight:700; }
.picker select { min-width:min(420px, 100%); }
.chip { display:inline-block; font-size:11px; font-weight:800; padding:0 6px; margin-left:6px; border:1px solid var(--ink); }
.chip.low { background:#e4e1d4; color:#5f6a62; border-color:#b9b5a4; }
.bar { display:flex; height:26px; border:2px solid var(--ink); margin:4px 0 6px; }
.bar span { display:flex; align-items:center; justify-content:center; font-weight:900; font-size:13px; overflow:hidden; }
.key { font-size:12.5px; color:var(--muted); }
.key i { display:inline-block; width:10px; height:10px; border:1px solid var(--ink); margin:0 4px 0 10px; }
.sure { margin-top:10px; font-size:13px; border-left:4px solid var(--you); padding:2px 0 2px 8px; }
svg.pitch { width:100%; height:auto; display:block; border:2px solid var(--ink); background:var(--pitch); }
.note { font-size:12.5px; color:var(--muted); margin-top:6px; }
select { font:inherit; padding:3px 6px; border:2px solid var(--ink); background:#fff; max-width:100%; }
footer { border-top:4px solid var(--ink); padding-top:10px; font-size:13px; }
footer h2 { font-size:15px; margin:0 0 4px; font-weight:900; }
footer ul { margin:0 0 8px; padding-left:20px; }
footer li { margin:2px 0; }
@media (max-width:760px) { .cols { grid-template-columns:1fr; } h1 { font-size:27px; } main { padding:12px 10px 40px; } }
"""

JS = r"""
const D = JSON.parse(document.getElementById("data").textContent);
const C = {open: "var(--open)", half: "var(--half)", closed: "var(--closed)"};
const pct = v => v == null ? "–" : Math.round(v * 100) + "%";
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent) { const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function pitch(host, opts = {}) {
  const svg = el("svg", {viewBox: "-2 -2 109 72", class: "pitch", role: "img"}, null);
  const L = {fill: "none", stroke: "var(--pline)", "stroke-width": 0.35};
  el("rect", {x: 0, y: 0, width: 105, height: 68, ...L}, svg);
  el("line", {x1: 52.5, y1: 0, x2: 52.5, y2: 68, ...L}, svg);
  el("circle", {cx: 52.5, cy: 34, r: 9.15, ...L}, svg);
  for (const x of [0, 105 - 16.5]) el("rect", {x, y: 13.84, width: 16.5, height: 40.32, ...L}, svg);
  for (const x of [0, 105 - 5.5]) el("rect", {x, y: 24.84, width: 5.5, height: 18.32, ...L}, svg);
  if (opts.thirds) for (const x of [35, 70]) el("line", {x1: x, y1: 0, x2: x, y2: 68, ...L, "stroke-dasharray": "1.2 1"}, svg);
  const t = el("text", {x: 99, y: 66, fill: "var(--pline)", "font-size": 2.6, "text-anchor": "end", "font-weight": 700}, svg);
  t.textContent = "attacking →";
  host.appendChild(svg); return svg;
}
function arrow(svg, p, hi) {
  const a = p.facing * Math.PI / 180, x = p.x + 52.5, y = 34 - p.y, L = hi ? 6 : 4;
  const x2 = x + L * Math.cos(a), y2 = y - L * Math.sin(a);
  const g = el("g", {opacity: hi === false ? 0.25 : 1}, svg);
  el("line", {x1: x, y1: y, x2, y2, stroke: C[p.shape], "stroke-width": hi ? 0.9 : 0.6, "stroke-linecap": "round"}, g);
  el("circle", {cx: x, cy: y, r: hi ? 1.2 : 0.75, fill: C[p.shape], stroke: "var(--ink)", "stroke-width": 0.2}, g);
  const tt = el("title", {}, g); tt.textContent = `${p.player}, ${p.shape}, ${p.clip}`;
}
function bar(s) {
  return `<div class="bar">${["open", "half", "closed"].map(k => s[k] ? `<span style="width:${s[k] * 100}%;background:${C[k]}">${pct(s[k])}</span>` : "").join("")}</div>`;
}
function rows(list, first) {
  return `<table class="nums"><tr><th>${first}</th><th>n</th><th>open</th><th>half</th><th>closed</th></tr>` +
    list.map(r => `<tr class="${r.low ? "low" : ""}"><td>${esc(r.label || r.player)}${r.low ? '<span class="chip low">under 8</span>' : ""}</td>
      <td>${r.n}</td><td>${pct(r.open)}</td><td>${pct(r.half)}</td><td>${pct(r.closed)}</td></tr>`).join("") + "</table>";
}
const esc = t => String(t).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const QN = ["Q1", "Q2", "Q3", "Q4", "Q5"];
const sel = document.getElementById("q4sel"), vsel = document.getElementById("vsel");
let V = D.views[0];
function showView(key) {
  V = D.views.find(v => v.key === key) || D.views[0];
  vsel.value = V.key;
  const pts = V.ids.map(i => D.points[i]);
  document.getElementById("vnote").innerHTML = V.kind === "club" ? "" :
    `Showing ${esc(V.label)}: ${V.q1.n} receptions in ${V.clips} clip${V.clips === 1 ? "" : "s"}` +
    (V.q1.low ? `<span class="chip low">under 8: too few to trust</span>` : "") + `. Q5 still compares the whole club.`;
  document.getElementById("insum").innerHTML = V.lines.map((t, i) => `<li><span><b>${QN[i]}</b></span><span>${esc(t)}</span></li>`).join("");
  document.getElementById("q1bar").innerHTML = V.q1.n ? bar(V.q1) : "";
  document.getElementById("q1two").textContent = `2D baseline on the same receptions: open ${V.shape_2d.open}, half ${V.shape_2d.half}, closed ${V.shape_2d.closed}.`;
  const h1 = document.getElementById("q1pitch"); h1.innerHTML = "";
  const s1 = pitch(h1); pts.forEach(p => arrow(s1, p));
  document.getElementById("q2tab").innerHTML = rows(V.q2, "zone");
  const h2 = document.getElementById("q2pitch"); h2.innerHTML = "";
  const s2 = pitch(h2, {thirds: true}); pts.filter(p => p.shape === "closed").forEach(p => arrow(s2, p));
  document.getElementById("q3tab").innerHTML = rows(V.q3, "nearest opponent");
  document.getElementById("q5tab").innerHTML = rows(D.q5, "player");
  if (V.kind === "player") document.querySelectorAll("#q5tab tr").forEach(tr => {
    if (tr.cells[0] && tr.cells[0].firstChild && tr.cells[0].firstChild.textContent === V.label) tr.classList.add("me"); });
  sel.innerHTML = "";
  V.ids.forEach(i => { const p = D.points[i], o = document.createElement("option"); o.value = i;
    o.textContent = `${p.player} · ${p.shape} · ${p.zone} · ${p.opp_m == null ? "no opponent seen" : p.opp_m + " m to opponent"} · ${p.clip}`;
    sel.appendChild(o); });
  const enc = encodeURIComponent(V.key);
  if (location.hash.slice(1) !== enc) history.replaceState(null, "", V.kind === "club" ? location.pathname + location.search : "#" + enc);
  showQ4();
}
D.views.forEach(v => { const o = document.createElement("option"); o.value = v.key;
  o.textContent = v.kind === "club" ? v.label : (v.kind === "player" ? "Player " : "Clip ") + v.label + (v.kind === "player" ? ` (${v.q1.n})` : "");
  if (v.kind === "club") vsel.insertBefore(o, vsel.firstChild); else document.getElementById("vg_" + v.kind).appendChild(o); });
function showQ4() {
  const host = document.getElementById("q4pitch"); host.innerHTML = "";
  const svg = pitch(host), k = +sel.value;
  if (!V.ids.length) { document.getElementById("q4txt").textContent = "No receptions in this view."; document.getElementById("q4skel").innerHTML = ""; return; }
  V.ids.forEach(i => { if (i !== k) arrow(svg, D.points[i], false); });
  arrow(svg, D.points[k], true);
  const p = D.points[k];
  document.getElementById("q4txt").innerHTML = `<b>${esc(p.player)}</b>, ${p.shape} (${p.to_goal}° from the line to goal), ` +
    `${p.zone}, ${p.opp_m == null ? "no opponent in the labels" : p.opp_m + " m from the nearest opponent"}; ` +
    `2D baseline said ${p.shape_2d || "–"}${p.turning ? "; turning fast at that moment (angle less sure)" : ""}.`;
  if (window.drawSkeleton) window.drawSkeleton(p.id);
}

// Q4: turnable 3D skeleton (VideoPose3D at the read frame, turned to the tool's pitch facing; drag to turn)
const BONES = [[0,1],[1,2],[2,3],[0,4],[4,5],[5,6],[0,7],[7,8],[8,9],[9,10],[8,11],[11,12],[12,13],[8,14],[14,15],[15,16]];
const LEFT = new Set([4,5,6,11,12,13]);
let yaw = -55, elev = 18, curId = null;
window.drawSkeleton = function (id) {
  curId = id;
  const host = document.getElementById("q4skel"), p = D.points.find(q => q.id === id);
  if (!p || !p.skel) { host.textContent = "No 3D skeleton saved for this reception."; return; }
  const a = yaw * Math.PI / 180, e = elev * Math.PI / 180;
  const proj = ([x, y, z]) => { const u = Math.cos(a) * x + Math.sin(a) * y, v = -Math.sin(a) * x + Math.cos(a) * y;
    return [u * 90, -(z * Math.cos(e) - v * Math.sin(e)) * 90, v * Math.cos(e) + z * Math.sin(e)]; };
  const P = p.skel.map(proj), foot = Math.min(...p.skel.map(q => q[2]));
  const svg = el("svg", {viewBox: "-110 -110 220 220", class: "pitch", style: "background:var(--paper);touch-action:none;cursor:grab"}, null);
  const ring = []; for (let k = 0; k <= 48; k++) { const t = k / 48 * 2 * Math.PI; const q = proj([0.9 * Math.cos(t), 0.9 * Math.sin(t), foot]); ring.push(q[0] + "," + q[1]); }
  el("polyline", {points: ring.join(" "), fill: "none", stroke: "var(--line)", "stroke-width": 1}, svg);
  const g0 = proj([0, 0, foot]), g1 = proj([1.05, 0, foot]);
  el("line", {x1: g0[0], y1: g0[1], x2: g1[0], y2: g1[1], stroke: "var(--ink)", "stroke-width": 1.4, "stroke-dasharray": "4 3"}, svg);
  const tg = el("text", {x: g1[0] + 3, y: g1[1], "font-size": 9, fill: "var(--ink)", "font-weight": 800}, svg); tg.textContent = "attacking";
  const f = p.facing * Math.PI / 180, f1 = proj([0.8 * Math.cos(f), 0.8 * Math.sin(f), foot]);
  el("line", {x1: g0[0], y1: g0[1], x2: f1[0], y2: f1[1], stroke: C[p.shape], "stroke-width": 3, "stroke-linecap": "round"}, svg);
  BONES.map(b => [b, (P[b[0]][2] + P[b[1]][2]) / 2]).sort((x, y) => y[1] - x[1]).forEach(([b]) =>
    el("line", {x1: P[b[0]][0], y1: P[b[0]][1], x2: P[b[1]][0], y2: P[b[1]][1], "stroke-linecap": "round",
      stroke: LEFT.has(b[1]) ? "#2b7359" : "var(--ink)", "stroke-width": 4}, svg));
  el("circle", {cx: P[10][0], cy: P[10][1], r: 6, fill: "var(--paper)", stroke: "var(--ink)", "stroke-width": 2.5}, svg);
  host.innerHTML = ""; host.appendChild(svg);
  const n = document.createElement("div"); n.className = "note";
  n.textContent = "Drag to turn. Dark green: left side. Coloured line on the floor: body facing; dashed: direction of attack.";
  host.appendChild(n);
};
(() => { const host = document.getElementById("q4skel"); let x0 = null;
  host.addEventListener("pointerdown", ev => { x0 = [ev.clientX, ev.clientY]; host.setPointerCapture(ev.pointerId); });
  host.addEventListener("pointermove", ev => { if (!x0) return; yaw += (ev.clientX - x0[0]) * 0.6;
    elev = Math.max(-10, Math.min(80, elev + (ev.clientY - x0[1]) * 0.4)); x0 = [ev.clientX, ev.clientY]; drawSkeleton(curId); });
  host.addEventListener("pointerup", () => { x0 = null; }); host.addEventListener("pointercancel", () => { x0 = null; }); })();
sel.addEventListener("change", showQ4);
vsel.addEventListener("change", () => showView(vsel.value));
window.addEventListener("hashchange", () => showView(decodeURIComponent(location.hash.slice(1))));
showView(decodeURIComponent(location.hash.slice(1)));
"""


def esc(s) -> str:
    return html.escape(str(s))


def title(d: dict) -> str:
    return f"Match {d['game_id']}, club {d['club']}"


def render(d: dict) -> str:
    halves = " and ".join({1: "first half", 2: "second half"}[h] for h in d["halves"])
    data = json.dumps({k: d[k] for k in ("q5", "points", "views")}).replace("</", "<\\/")
    qs = [("Q1", "How often does he receive open, half-turned or closed?"),
          ("Q2", "Where on the pitch does he receive closed?"),
          ("Q3", "Does pressure close him?"),
          ("Q4", "Show me the moment"),
          ("Q5", "How does he compare with teammates?")]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Half-Turn: {esc(title(d))}</title><link rel="icon" href="data:,"><style>{CSS}</style></head>
<body><main>
<header class="top"><div class="kicker">Half-Turn v1 report · body shape when receiving</div>
<h1>{esc(title(d))}</h1>
<div class="sub">SoccerNet GSR {esc(d['split'])} split, {d['clips']} clips of 30 s ({halves}); {d['q1']['n']} receptions with a 3D angle.
Club {esc(d['club'])} is the team on the left of the camera in the first half (the labels give no club names).</div></header>
<div class="picker"><label for="vsel">Show</label> <select id="vsel"><optgroup id="vg_player" label="One player (receptions)"></optgroup><optgroup id="vg_clip" label="One clip"></optgroup></select>
<div id="vnote" class="note"></div></div>
<div class="summary"><h2>In short</h2><ol id="insum"></ol>
<div class="sure">{HOW_SURE}</div></div>

<section class="q"><h2><span class="id">Q1</span>{qs[0][1]}</h2>
<div class="qsum">Share of receptions by body shape: angle between the body facing and the line to the goal attacked
(open under 60°, half-turned 60 to 120°, closed over 120°).</div>
<div class="cols"><div><div id="q1bar"></div><div class="key"><i style="background:var(--open)"></i>open<i style="background:var(--half)"></i>half-turned<i style="background:var(--closed)"></i>closed</div>
<p class="note" id="q1two"></p></div>
<div id="q1pitch"></div></div>
<div class="note">One arrow per reception, pointing where the body faces; the team attacks to the right.</div></section>

<section class="q"><h2><span class="id">Q2</span>{qs[1][1]}</h2><div class="qsum">The same split by thirds of the pitch; the pitch shows the closed receptions only.</div>
<div class="cols"><div id="q2tab"></div><div id="q2pitch"></div></div></section>

<section class="q"><h2><span class="id">Q3</span>{qs[2][1]}</h2><div class="qsum">The same split by the distance to the nearest opponent at the moment the body is read.</div>
<div id="q3tab"></div></section>

<section class="q"><h2><span class="id">Q4</span>{qs[3][1]}</h2><div class="qsum">Pick a reception: its arrow is drawn large on the pitch, and its 3D skeleton (VideoPose3D, at the moment the body is read) can be turned by dragging.</div>
<select id="q4sel" aria-label="reception"></select><p id="q4txt"></p>
<div class="cols"><div id="q4pitch"></div><div id="q4skel"></div></div></section>

<section class="q"><h2><span class="id">Q5</span>{qs[4][1]}</h2><div class="qsum">Players of this club, by open share; under {LOW_N} receptions greyed and listed last.</div>
<div id="q5tab"></div></section>

<footer><h2>Weak spots</h2><ul>{''.join(f'<li>{esc(w)}</li>' for w in WEAK_SPOTS)}</ul>
<div class="note">{esc(LIMITS)}</div></footer>
</main>
<script type="application/json" id="data">{data}</script>
<script>{JS}</script>
</body></html>
"""


def write_reports(teams: list[dict], cfg) -> None:
    from halfturn.report import REPO
    out = REPO / "build" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    for d in teams:
        p = out / f"match{d['game_id']}_club{d['club']}.html"
        p.write_text(render(d))
    idx = "".join(f'<li><a href="match{d["game_id"]}_club{d["club"]}.html">{esc(title(d))}</a> '
                  f'({d["split"]}, {d["q1"]["n"]} receptions)</li>' for d in teams)
    (out / "index.html").write_text(f'<!DOCTYPE html><meta charset="utf-8"><meta name="viewport" content="width=device-width, '
                                    f'initial-scale=1"><title>Half-Turn reports</title><style>{CSS}</style><main>'
                                    f'<h1>Half-Turn reports</h1><ul>{idx}</ul></main>')
    print(f"wrote {len(teams)} reports and an index to {out}")
