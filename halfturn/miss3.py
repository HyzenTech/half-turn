"""Where VideoPose3D missed in check 3, and the v1.1 reading moment chosen on check 3 (development set).

    python -m halfturn.miss3      # -> results/check3_misses.md and results/v11_dev.md

Read-only: it uses Hafiz's frozen check 3 marks and the DuckDB tables, changes neither, and never
re-scores check 3 (results/check3.md stays the record: FAIL, 67%). Check 3's receptions are the
development set for v1.1 (Hafiz, 2026-12-19); check 3b on the validation split is the test.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from halfturn import camera as cam
from halfturn.contact import angle_at, turn_deg
from halfturn.db import connect
from halfturn.orient import body_shape
from halfturn.review import wilson
from halfturn.review3 import check3_rows
from halfturn.synth_geometry import angle_diff_deg, wrap_deg
from halfturn.utils import REPO_ROOT, load_config

WITHIN = 45.0


def _nearest(index: np.ndarray, f: int) -> int:
    return int(index[np.argmin(np.abs(index - f))])


def build_rows(cfg, con) -> tuple[pd.DataFrame, dict]:
    """One row per scored check 3 reception: Hafiz's arrow, each method's angle and the things that might explain a miss.
    Also returns each reception's facing per frame of its window (for the reading-moment tests)."""
    pack = cfg["paths"]["data"] / "review3"
    key = json.loads((pack / "key.json").read_text())
    marks3 = json.loads((cfg["paths"]["review_marks"] / "check3.json").read_text())
    sh = con.execute("SELECT * FROM receptions_shape").df().set_index("candidate_id")
    r = pd.DataFrame(check3_rows(key["check3"], marks3, sh.to_dict("index")))
    r = r.join(sh[["clip", "frame", "team", "kind", "pitch_x", "pitch_y", "goal_dir_deg", "facing_vp", "facing_mb",
                   "facing_2d", "to_goal_vp"]], on="candidate_id")
    cand = con.execute("SELECT candidate_id, track_id, role FROM candidates").df().set_index("candidate_id")
    r = r.join(cand, on="candidate_id")
    cams = con.execute("SELECT clip, frame, cam_x, cam_y FROM cameras").df()
    cam_idx = {c: g.set_index("frame") for c, g in cams.groupby("clip")}
    fac = con.execute("SELECT candidate_id, frame, facing_vp, facing_mb, facing_2d FROM facing").df()
    windows = {c: g.sort_values("frame") for c, g in fac[fac.candidate_id.isin(r.candidate_id)].groupby("candidate_id")}
    extra = []
    for x in r.itertuples():
        me = con.execute("""SELECT frame, box_h, pitch_x, pitch_y FROM positions WHERE clip = ? AND track_id = ?
                            AND frame BETWEEN ? AND ? ORDER BY frame""",
                         [x.clip, int(x.track_id), int(x.frame) - 12, int(x.frame)]).df()
        px, py = cam.to_pitch(me.pitch_x.to_numpy(), me.pitch_y.to_numpy(), "gsr")
        dt = (me.frame.iloc[-1] - me.frame.iloc[0]) / cfg["gsr"]["fps"]
        speed = float(np.hypot(px[-1] - px[0], py[-1] - py[0]) / dt) if dt > 0 else np.nan
        ball = con.execute("""SELECT pitch_x, pitch_y FROM positions WHERE clip = ? AND category = 'ball'
                              AND frame BETWEEN ? AND ? ORDER BY frame LIMIT 1""",
                           [x.clip, int(x.frame) - 15, int(x.frame) - 5]).fetchone()
        if ball:
            bx, by = cam.to_pitch(ball[0], ball[1], "gsr")
            ball_from = float(np.degrees(np.arctan2(by - x.pitch_y, bx - x.pitch_x)))
        else:
            ball_from = np.nan
        c = cam_idx[x.clip]
        cr = c.loc[_nearest(c.index.to_numpy(), int(x.frame))]
        cam_dir = float(np.degrees(np.arctan2(cr.cam_y - x.pitch_y, cr.cam_x - x.pitch_x)))
        w = windows[x.candidate_id]
        extra.append({"box_h": float(me.box_h.iloc[-1]), "speed": speed, "ball_from": ball_from, "cam_dir": cam_dir,
                      "turn8": turn_deg(w.frame, w.facing_vp, int(x.frame) + 8, 8)})
    r = pd.concat([r, pd.DataFrame(extra, index=r.index)], axis=1)
    r["close"] = r.box_h >= cfg["review3"]["close_box_px"]
    r["player"] = r["clip"] + "#" + r.track_id.astype(str)
    for m in ("vp", "mb", "2d"):
        r[f"hit_{m}"] = r[f"err_{m}"] <= WITHIN
    r["signed_vp"] = [float(wrap_deg(a - h)) for a, h in zip(r.facing_vp, r.his_deg)]
    r["his_vs_cam"] = [float(wrap_deg(h - c)) for h, c in zip(r.his_deg, r.cam_dir)]
    r["his_vs_ball"] = [float(angle_diff_deg(a, b)) for a, b in zip(r.his_deg, r.ball_from)]
    r["vp_vs_ball"] = [float(angle_diff_deg(a, b)) for a, b in zip(r.facing_vp, r.ball_from)]
    r["his_to_goal"] = [abs(float(wrap_deg(h - g))) for h, g in zip(r.his_deg, r.goal_dir_deg)]
    r["vp_to_goal"] = r.to_goal_vp.abs()
    r["his_arrow_shape"] = [body_shape(a) for a in r.his_to_goal]
    r["vp_mb"] = [float(angle_diff_deg(a, b)) for a, b in zip(r.facing_vp, r.facing_mb)]
    return r, windows


def _pct(k, n):
    lo, hi = wilson(int(k), int(n))
    return f"{int(k)} of {int(n)} ({100 * k / n:.0f}%, {100 * lo:.0f}-{100 * hi:.0f}%)" if n else "-"


def _breakdown(r, by, title, order=None):
    L = [f"**{title}**", "", "| | receptions | VideoPose3D within one arrow | 2D within one arrow |", "|---|---:|---:|---:|"]
    groups = r.groupby(by, observed=True)
    keys = order or list(groups.groups)
    for k in keys:
        if k not in groups.groups:
            continue
        g = groups.get_group(k)
        L.append(f"| {k} | {len(g)} | {g.hit_vp.sum()} ({100 * g.hit_vp.mean():.0f}%) | {g.hit_2d.sum()} ({100 * g.hit_2d.mean():.0f}%) |")
    return L + [""]


def misses_report(r: pd.DataFrame) -> str:
    m = r[~r.hit_vp]
    n, k = len(r), int(r.hit_vp.sum())
    off = pd.cut(m.err_vp, [45, 90, 135, 180.01], labels=["45-90 deg", "90-135 deg", "over 135 deg (wrong way round)"])
    L = ["# Check 3: where VideoPose3D missed", "",
         f"Diagnosis of check 3 after it was scored (`python -m halfturn.miss3`). **Check 3 stays a FAIL**: VideoPose3D "
         f"within one arrow on {k} of {n} receptions against a 75% line set before the review (results/check3.md). "
         "Nothing here re-scores it. Shares in brackets are 95% intervals where given; most groups are small.", "",
         f"Misses: {len(m)}. MotionBERT-Lite is wrong on {int((~m.hit_mb).sum())} of them and 2D on {int((~m.hit_2d).sum())}.", "",
         "## How far off", "", "| VideoPose3D off by | misses |", "|---|---:|"]
    for lab, cnt in off.value_counts().sort_index().items():
        L.append(f"| {lab} | {cnt} |")
    L += ["", f"{int(((m.err_vp > 45) & (m.err_vp <= 67.5)).sum())} misses are within 67.5 degrees (one and a half arrows). "
          "The tool is rarely the wrong way round; it is usually about one arrow off.", "",
          "## What the misses have in common", "",
          f"- **They lean toward the incoming ball.** In {int((m.vp_vs_ball < m.his_vs_ball).sum())} of {len(m)} misses "
          f"VideoPose3D faces the player more toward where the ball came from than Hafiz did (median "
          f"{m.vp_vs_ball.median():.0f} degrees from the ball's direction against his {m.his_vs_ball.median():.0f}).",
          f"- **So it calls them more closed.** In {int((m.vp_to_goal > m.his_to_goal).sum())} of {len(m)} misses the tool's "
          "facing is further from the goal line than his. Of the half-turned misses, the tool says closed on "
          f"{int(((m.his_shape == 'half') & (m.shape_vp == 'closed')).sum())} and open on "
          f"{int(((m.his_shape == 'half') & (m.shape_vp == 'open')).sum())}.",
          f"- **They are players still turning.** Over the 8 frames after the tool's moment the VideoPose3D angle moves a "
          f"median {m.turn8.median():.0f} degrees for misses and {r[r.hit_vp].turn8.median():.0f} for hits.",
          "- **The moment is early.** The tool reads the body at the reception's first frame, the first frame the ball is "
          "within reach (1.5 m, or inside the widened box). Hafiz marked his arrows \"when the player got a first touch of a "
          "ball\" (2026-12-19), the real contact. results/v11_dev.md measures how much later that is.", "",
          "## What does not explain them", ""]
    r = r.assign(shot=r.close.map({True: "close", False: "wide"}),
                 view=pd.cut(r.his_vs_cam.abs(), [-1, 45, 135, 181], labels=["facing the camera", "side-on", "back to the camera"]),
                 box=pd.cut(r.box_h, [0, 80, 100, 126, 160, 2000], labels=["under 80 px", "80-100", "100-126", "126-160", "over 160"]),
                 move=pd.cut(r.speed, [-1, 1, 3, 5, 99], labels=["under 1 m/s", "1-3", "3-5", "over 5"]),
                 lifters=pd.cut(r.vp_mb, [-1, 15, 30, 181], labels=["under 15 deg", "15-30", "over 30"]),
                 arrow=r.his_deg.astype(int).astype(str) + " deg")
    L += _breakdown(r, "shot", "Shot (player box at least 126 px = close)", ["close", "wide"])
    L += _breakdown(r, "box", "Player box height", ["under 80 px", "80-100", "100-126", "126-160", "over 160"])
    L += _breakdown(r, "view", "Hafiz's facing relative to the camera", ["facing the camera", "side-on", "back to the camera"])
    L += _breakdown(r, "lifters", "VideoPose3D vs MotionBERT-Lite disagreement (cannot flag misses)", ["under 15 deg", "15-30", "over 30"])
    L += [f"Clips and players: the {len(m)} misses come from {m.player.nunique()} players in {m['clip'].nunique()} of "
          f"{r['clip'].nunique()} clips; {int((m.player.value_counts() >= 2).sum())} players miss twice. No clip has more than "
          f"{int(m['clip'].value_counts().max())} misses. Confirmed in check 4: {_pct(r[r.confirmed].hit_vp.sum(), r.confirmed.sum())}; "
          f"new candidates: {_pct(r[~r.confirmed].hit_vp.sum(), (~r.confirmed).sum())}.", "",
          "## Smaller patterns (few receptions each)", ""]
    L += _breakdown(r, "arrow", "Hafiz's arrow (pitch frame, deg counter-clockwise from the right-hand goal)",
                    [f"{a} deg" for a in (0, 45, 90, 135, 180, -135, -90, -45)])
    L += _breakdown(r, "move", "Player speed over the half second before", ["under 1 m/s", "1-3", "3-5", "over 5"])
    L += _breakdown(r, "his_shape", "Hafiz's body shape", ["open", "half", "closed"])
    agree = (r.his_arrow_shape == r.his_shape).mean()
    L += [f"Hafiz's shape marks agree with the shape his own arrow gives against the line to the goal centre (60/120) on "
          f"{100 * agree:.0f}% of receptions, so no angle could match his shape marks every time. Check 3b works the shape "
          "out from his arrow (decided 2026-12-19).", "",
          "One reviewer, who is also the builder's client. Analysis written after scoring; it guides v1.1 and proves nothing.", ""]
    return "\n".join(L)


RULE_DELAYS = (0, 2, 4, 6, 8, 10)


def _ball_feet_profile(con, x, hi=25):
    q = con.execute("""SELECT p.frame, (b.box_x + b.box_w / 2) AS bx, (b.box_y + b.box_h / 2) AS b_y,
                              (p.box_x + p.box_w / 2) AS px, (p.box_y + p.box_h) AS p_y, p.box_h AS ph
                       FROM positions p LEFT JOIN positions b ON b.clip = p.clip AND b.frame = p.frame AND b.category = 'ball'
                       WHERE p.clip = ? AND p.track_id = ? AND p.frame BETWEEN ? AND ? ORDER BY p.frame""",
                    [x.clip, int(x.track_id), int(x.frame), int(x.frame) + hi]).df()
    return pd.Series(np.hypot(q.bx - q.px, q.b_y - q.p_y).to_numpy() / q.ph.to_numpy(), index=q.frame.to_numpy() - int(x.frame))


def _first_local_min(d: pd.Series):
    v = d.interpolate(limit_area="inside").rolling(3, center=True, min_periods=1).mean()
    a, idx = v.to_numpy(), v.index.to_numpy()
    for i in range(1, len(a) - 1):
        if np.isfinite(a[i]) and a[i] <= a[i - 1] and a[i] <= a[i + 1]:
            return int(idx[i])
    return None


def _first_within(d: pd.Series, th=0.3):
    w = d[d <= th]
    return int(w.index.min()) if len(w) else None


def dev_report(cfg, con, r: pd.DataFrame, windows: dict) -> str:
    """Check 3 as the development set: hits for each candidate reading moment, and the turning flag."""
    lo_hi = tuple(cfg["orient"]["touch_frames"])
    last = {c: int(w.frame.max()) for c, w in windows.items()}
    prof = {x.candidate_id: _ball_feet_profile(con, x) for x in r.itertuples()}
    rules = [(f"fixed delay, {d} frames ({d / 25:.2f} s)", (lambda p, d=d: d)) for d in RULE_DELAYS]
    rules += [("ball nearest the feet: first low point", _first_local_min),
              ("ball first within 0.3 box heights of the feet", _first_within),
              ("ball nearest the feet: lowest point in 1 s", lambda p: int(p.idxmin()))]
    rows = []
    for name, fn in rules:
        hits = {"vp": 0, "mb": 0, "2d": 0}
        offs, capped = [], 0
        for x in r.itertuples():
            o = fn(prof[x.candidate_id])
            o = 6 if o is None else o
            offs.append(o)
            t = int(x.frame) + o
            if t > last[x.candidate_id]:
                capped += 1
                t = last[x.candidate_id]
            w = windows[x.candidate_id]
            for m in hits:
                hits[m] += angle_diff_deg(angle_at(w.frame, w[f"facing_{m}"], t, lo_hi), x.his_deg) <= WITHIN
        rows.append((name, hits, float(np.median(offs)), capped))
    med = pd.concat(prof.values(), axis=1).median(axis=1)
    n = len(r)
    L = ["# v1.1 development: when to read the body (check 3 as the development set)", "",
         "Hafiz decided on 2026-12-19 that check 3's marks may be used to choose v1.1's reading moment, and that check 3 "
         "stays a FAIL (results/check3.md). Everything here is tuned on those 121 receptions, so the numbers are optimistic; "
         "check 3b, on the validation split and marked blind, is the test.", "",
         "## How far the ball is from the feet", "",
         "Image distance from the ball's centre to the bottom middle of the player's box, in box heights, median over the 121 "
         "receptions, by frames after the in-reach frame (the frame v1.0 reads):", "",
         "| frames after | " + " | ".join(str(k) for k in (0, 2, 4, 6, 8, 10, 15, 20)) + " |",
         "|---|" + "---:|" * 8,
         "| distance | " + " | ".join(f"{med.get(k, np.nan):.2f}" for k in (0, 2, 4, 6, 8, 10, 15, 20)) + " |", "",
         "The ball reaches the feet about 4 to 6 frames after the in-reach frame.", "",
         "## Reading moments compared", "",
         "The angle is the circular mean over orient.touch_frames around the reading frame, as in v1.0. The saved poses end "
         "12 frames after the in-reach frame, so a later reading is taken at the window's last frame (column \"capped\"); "
         "the longer window in step 3.1b removes that limit.", "",
         "| reading moment | VideoPose3D | MotionBERT-Lite | 2D | median frames after | capped |", "|---|---:|---:|---:|---:|---:|"]
    for name, h, med_o, capped in rows:
        L.append(f"| {name} | {_pct(h['vp'], n)} | {h['mb']} | {h['2d']} | {med_o:.0f} | {capped} |")
    delay = cfg["contact"]["delay_s"]
    span, th = cfg["contact"]["turning_span_frames"], cfg["contact"]["turning_deg"]
    d_fr = int(round(delay * cfg["gsr"]["fps"]))
    L += ["", f"**Proposed rule: read the body {d_fr} frames ({delay} s) after the in-reach frame** (configs/base.yaml "
          "contact.delay_s). It is the earliest of the best fixed delays (8 and 10 tie). The ball-based rules do worse: the "
          "ball's box in the labels is too rough to find the touch frame. Reading 8 frames on is about 2 to 4 frames after "
          "the ball reaches the feet, as the player takes the touch.", "",
          "Caveats: the delay is the best of nine rules on the same 121 receptions, so expect less on fresh ones; VideoPose3D "
          "sees a padded future near the window's end, which the longer window will change; one reviewer.", "",
          "## The turning flag", "",
          f"Turning = the VideoPose3D facing moved more than the threshold over the {span} frames up to the reading frame.", "",
          "| threshold | flagged | flagged within one arrow | not flagged within one arrow |", "|---|---:|---:|---:|"]
    for t_ in (15, 20, 30):
        turn = np.array([turn_deg(windows[x.candidate_id].frame, windows[x.candidate_id].facing_vp, int(x.frame) + d_fr, span, lo_hi)
                         for x in r.itertuples()])
        hit = np.array([angle_diff_deg(angle_at(windows[x.candidate_id].frame, windows[x.candidate_id].facing_vp,
                                                int(x.frame) + d_fr, lo_hi), x.his_deg) <= WITHIN for x in r.itertuples()])
        f = turn > t_
        L.append(f"| over {t_} deg | {f.sum()} ({100 * f.mean():.0f}%) | {_pct(hit[f].sum(), f.sum())} | {_pct(hit[~f].sum(), (~f).sum())} |")
    L += ["", f"**Proposed: over {th} degrees in {span} frames.** The flag is weak once the body is read later: it marks few "
          "receptions and their intervals overlap the rest. It can only say \"less certain\" in the reports; it is not used "
          "for any pass line.", ""]
    return "\n".join(L)


def main():
    cfg = load_config()
    con = connect(cfg, read_only=True)
    r, windows = build_rows(cfg, con)
    assert len(r) == 121 and int(r.hit_vp.sum()) == 81 and int(r.hit_mb.sum()) == 78 and int(r.hit_2d.sum()) == 69, \
        "does not reproduce results/check3.md"
    (REPO_ROOT / "results" / "check3_misses.md").write_text(misses_report(r))
    (REPO_ROOT / "results" / "v11_dev.md").write_text(dev_report(cfg, con, r, windows))
    con.close()
    print("wrote results/check3_misses.md and results/v11_dev.md")


if __name__ == "__main__":
    main()
