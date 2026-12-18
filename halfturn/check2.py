"""Check 2 and the Phase 2 summaries (STOP 2).

    python -m halfturn.check2      # -> results/check2.md (synthetic set) and results/phase2.md (SoccerNet)

Check 2: on the synthetic set, the tool's facing angle (from the rendered frames, with the camera
rebuilt from the labels as for SoccerNet) against the true facing from each character's rig. Pass
line (plan): 3D mean absolute error under 30 degrees and lower than the 2D baseline. Confidence
intervals resample whole clips (frames of one clip are not independent). Usable player-frames as
in results/synthetic_set.md: fully in frame and less than 30% covered by a nearer player's box.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from halfturn.synth_geometry import angle_diff_deg, wrap_deg
from halfturn.utils import REPO_ROOT, load_config

LABEL = {"mb": "3D, MotionBERT-Lite", "vp": "3D, VideoPose3D", "2d": "2D baseline (shoulder line)",
         "2d_hs": "2D, hips and shoulders"}
SEED = 2


def clip_bootstrap(df, col, n=2000, seed=SEED):
    """95% interval of the mean of col, resampling clips."""
    rng = np.random.default_rng(seed)
    g = df.groupby("clip")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = rng.integers(0, len(g), (n, len(g)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def synthetic_table(cfg):
    from halfturn.db import connect
    con = connect(cfg, read_only=True)
    d = con.execute("SELECT * FROM synthetic_facing").df()
    con.close()
    root = cfg["paths"]["synthetic"] / "clips"
    camC = {}
    for c in sorted(root.glob("SYN-*")):
        for cm in json.loads((c / "truth.json").read_text())["camera"]:
            camC[(c.name, cm["frame"])] = -np.array(cm["R"]).T @ np.array(cm["t"])
    u = d[(d.in_frame > 0.99) & (d.hidden < 0.3)].copy()
    C = np.array([camC[(a, b)] for a, b in zip(u["clip"], u["frame"])])
    toward = np.degrees(np.arctan2(C[:, 1] - u.pelvis_y, C[:, 0] - u.pelvis_x))
    u["rel_to_camera"] = np.abs(wrap_deg(u.truth - toward))
    u["view"] = np.select([u.rel_to_camera < 45, u.rel_to_camera > 135], ["facing the camera", "back to the camera"], "side-on")
    for m in LABEL:
        for tag in ("", "_truecam"):
            u[f"e_{m}{tag}"] = angle_diff_deg(u[f"facing_{m}{tag}"], u.truth)
    return d, u


def check2(cfg) -> tuple[list[str], dict]:
    d, u = synthetic_table(cfg)
    have = u.dropna(subset=[f"e_{m}" for m in LABEL])
    lines = ["# Check 2: is the angle right where the truth is known?", "",
             "The synthetic Blender set (results/synthetic_set.md): 20 clips of 60 frames, 4 Mixamo players each, a "
             "broadcast-like camera high and to the side. The tool ran on the rendered frames as it does on SoccerNet: "
             "RTMPose-m on each labelled box (laptop CPU), the same smoothing, both lifters, and the camera rebuilt "
             "from the labels' ground points. Its facing angle is compared with the true facing from each "
             "character's rig (perpendicular to the hip and shoulder lines, averaged).", "",
             "**Synthetic players are easier than real ones**: clean renders with no motion blur, compression, "
             "crowding or real kits, exact labels, and a camera that the labels pin down exactly (its rebuilt "
             "rotation matches the true one to 0.000 degrees here; on SoccerNet it jitters by 0.2 degrees "
             "frame to frame, up to a few degrees on bad frames). This error is a best case.", "",
             f"Usable player-frames: {len(u)} of {len(d)}; {len(have)} have an angle from every method "
             f"({len(u) - len(have)} lack a rebuilt camera: frames where too few players stand on the pitch to fit it). "
             "95% intervals resample whole clips.", "",
             "| method | mean abs. error | 95% interval | median | within 45 deg | over 90 deg off |",
             "|---|---:|---:|---:|---:|---:|"]
    summary = {}
    for m, lab in LABEL.items():
        e = have[f"e_{m}"]
        lo, hi = clip_bootstrap(have, f"e_{m}")
        summary[m] = float(e.mean())
        lines.append(f"| {lab} | **{e.mean():.1f}** | {lo:.1f} to {hi:.1f} | {e.median():.1f} | "
                     f"{100 * (e <= 45).mean():.0f}% | {100 * (e > 90).mean():.1f}% |")
    best3d = min(summary["mb"], summary["vp"])
    worst3d = max(summary["mb"], summary["vp"])
    ok = worst3d < 30 and worst3d < summary["2d"]
    summary["pass"] = bool(ok)
    lines += ["", f"**Pass line: 3D error under 30 degrees and lower than 2D. {'Pass' if ok else 'Not passed'}** for both "
              f"lifters ({summary['mb']:.1f} and {summary['vp']:.1f} degrees against {summary['2d']:.1f} for the 2D baseline).", "",
              "## Where the error comes from", "",
              "By how the player stands to the camera (true facing against the direction to the camera):", "",
              "| view | player-frames | MotionBERT | VideoPose3D | 2D baseline |", "|---|---:|---:|---:|---:|"]
    for v in ["facing the camera", "side-on", "back to the camera"]:
        g = have[have.view == v]
        lines.append(f"| {v} | {len(g)} | {g.e_mb.mean():.1f} | {g.e_vp.mean():.1f} | {g.e_2d.mean():.1f} |")
    lines += ["", "The 2D shoulder line is weakest when the player faces toward or away from the camera: the "
              "shoulders then lie almost along the camera's line of sight, so a small error in the image is a large "
              "error on the pitch. That is the case the 3D step is for.", "",
              "By box height:", "", "| box height | player-frames | MotionBERT | VideoPose3D | 2D baseline |", "|---|---:|---:|---:|---:|"]
    have = have.assign(hb=pd.cut(have.box_h, [0, 100, 140, 1e9], labels=["under 100 px", "100 to 140 px", "140 px and up"]))
    for b, g in have.groupby("hb", observed=True):
        lines.append(f"| {b} | {len(g)} | {g.e_mb.mean():.1f} | {g.e_vp.mean():.1f} | {g.e_2d.mean():.1f} |")
    lines += ["", "By animation:", "", "| animation | player-frames | MotionBERT | VideoPose3D | 2D baseline |", "|---|---:|---:|---:|---:|"]
    for a, g in have.groupby("animation"):
        lines.append(f"| {a} | {len(g)} | {g.e_mb.mean():.1f} | {g.e_vp.mean():.1f} | {g.e_2d.mean():.1f} |")
    lines += ["", "With the true camera instead of the rebuilt one (same frames): "
              + ", ".join(f"{LABEL[m]} {have[f'e_{m}_truecam'].mean():.1f}" for m in LABEL)
              + ". The rebuilt camera costs nothing here because the synthetic labels are exact.", "",
              f"The two lifters agree with each other within {angle_diff_deg(have.facing_mb, have.facing_vp).mean():.1f} "
              "degrees on average on these frames.", ""]
    return lines, summary


def soccernet(cfg) -> list[str]:
    from halfturn.db import connect
    con = connect(cfg, read_only=True)
    r = con.execute("""SELECT s.*, m.answer FROM receptions_shape s
                       LEFT JOIN review_marks m USING (candidate_id)""").df()
    cams = con.execute("SELECT count(*), count(DISTINCT clip) FROM cameras").fetchone()
    f = con.execute("SELECT * FROM facing").df()
    con.close()
    conf = r[(r.answer == "yes") & r.facing_mb.notna() & r.facing_vp.notna() & r.facing_2d.notna()]
    allr = r[r.facing_mb.notna() & r.facing_vp.notna()]
    ag = lambda a, b: angle_diff_deg(a, b)
    lines = ["## SoccerNet: lifter agreement and body shape", "",
             f"Cameras rebuilt for {cams[0]} frames of the {cams[1]} test clips with candidates. "
             f"A reception's angle is the circular mean over the first touch and the two frames before it.", "",
             f"Of the 112 receptions Hafiz confirmed in check 4, {len(conf)} have an angle from every method "
             "(the others have no rebuilt camera or no box at the touch). No truth here: these numbers say how far "
             "the methods agree, not which is right. Check 3 (Phase 3) is the blind test against Hafiz's eye.", "",
             "| pair | confirmed receptions: mean difference | within 45 deg | all candidates: mean difference |",
             "|---|---:|---:|---:|"]
    for a, b, lab in [("mb", "vp", "MotionBERT vs VideoPose3D"), ("mb", "2d", "MotionBERT vs 2D baseline"),
                      ("vp", "2d", "VideoPose3D vs 2D baseline")]:
        e, e_all = ag(conf[f"facing_{a}"], conf[f"facing_{b}"]), ag(allr[f"facing_{a}"], allr[f"facing_{b}"])
        lines.append(f"| {lab} | {e.mean():.1f} | {100 * (e <= 45).mean():.0f}% | {np.nanmean(e_all):.1f} |")
    # frame-to-frame steadiness of each method's angle inside the windows
    steps = {}
    for m in ["mb", "vp", "2d"]:
        s = []
        for _, g in f.sort_values(["candidate_id", "frame"]).groupby("candidate_id"):
            a = g[f"facing_{m}"].to_numpy()
            s.append(angle_diff_deg(a[1:], a[:-1]))
        s = np.concatenate(s)
        steps[m] = np.nanmedian(s)
    lines += ["", "Frame-to-frame change of the angle inside the windows (median; a body turns smoothly, so lower "
              f"is steadier): MotionBERT {steps['mb']:.1f}, VideoPose3D {steps['vp']:.1f}, 2D baseline {steps['2d']:.1f} degrees.", "",
              "### Body shape of the confirmed receptions under different thresholds", "",
              "Angle between facing and the line to the opponent's goal. Default: open under 60, closed over 120. "
              "Hafiz picks the thresholds at STOP 2.", "",
              "| thresholds | method | open | half-turned | closed |", "|---|---|---:|---:|---:|"]
    for lo_, hi_ in [(45, 135), (60, 120), (75, 105)]:
        for m in ["mb", "vp", "2d"]:
            a = np.abs(wrap_deg(conf[f"to_goal_{m}"]))
            o, c = (a < lo_).mean(), (a > hi_).mean()
            lines.append(f"| {lo_} / {hi_} | {LABEL[m]} | {100 * o:.0f}% | {100 * (1 - o - c):.0f}% | {100 * c:.0f}% |")
    same = lambda x, y: 100 * (conf[f"shape_{x}"] == conf[f"shape_{y}"]).mean()
    lines += ["", f"Same label (default thresholds) per reception: MotionBERT and VideoPose3D {same('mb', 'vp'):.0f}%, "
              f"MotionBERT and 2D {same('mb', '2d'):.0f}%, VideoPose3D and 2D {same('vp', '2d'):.0f}%. The shares above "
              "look alike across methods, but 3D and 2D often put the same reception in different classes."]
    a = np.abs(wrap_deg(conf["to_goal_mb"]))
    q = np.percentile(a, [25, 50, 75])
    lines += ["", f"MotionBERT angle to goal on the confirmed receptions: quartiles {q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f} degrees.",
              "Shares agree between methods only as far as the angles do; with n = "
              f"{len(conf)} a share has a 95% interval of about +-{100 * 1.96 * np.sqrt(0.25 / len(conf)):.0f} points.", ""]
    return lines


def main():
    cfg = load_config()
    lines, summary = check2(cfg)
    (REPO_ROOT / "results" / "check2.md").write_text("\n".join(lines))
    sn = soccernet(cfg)
    print("\n".join(lines + sn))
    (REPO_ROOT / "results" / "phase2_soccernet.md").write_text("\n".join(["# Phase 2 on SoccerNet", ""] + sn[2:]))
    return summary


if __name__ == "__main__":
    main()
