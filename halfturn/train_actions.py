"""Check 6, classifier step C3: build the features from the frozen labels, then train and choose settings.

    python -m halfturn.train_actions features   # frozen labels + pose -> <data>/lift/actions_features.npz
    python -m halfturn.train_actions select     # train on train, choose on validation (pose env), results/actions_c3.md
    python -m halfturn.train_actions verify     # saved weights on validation must give select's scores back
    python -m halfturn.train_actions test       # step C4, once: the test split, bootstrap, results/check6.md

Feature sets (configs/base.yaml check6.features), the same 41 window frames (1.0 s before the moment to 0.6 s
after) for every set:
- 2d: smoothed RTMPose keypoints minus the pelvis (mid-hips), divided by the player's box height, plus the
  keypoint score (51 channels);
- 3d: VideoPose3D root-relative 17 joints (51), the main 3D run; mb: MotionBERT-Lite the same way;
- 2d_speed and 3d_speed: the same plus the player's pitch speed from the labels (described only).
Windows Hafiz labelled "other" are left out. Gaps (a frame without a smoothed point or a lift) are filled
along time per joint, nearest value at the ends. Only train and validation rows are used here; the test rows
are written to the file but the model code does not read them before step C4.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import duckdb
import numpy as np

from halfturn.actions import config
from halfturn.label_actions import load_frozen
from halfturn.pack_actions import out_dir

CLASSES = ["pass", "shot", "challenge", "run"]
REPO = Path(__file__).resolve().parents[1]
LHIP, RHIP = 11, 12                     # COCO order (RTMPose)


def fill_time(a: np.ndarray) -> np.ndarray:
    """Fill NaNs along axis 0 per column by linear interpolation, nearest value at the ends; all-NaN -> 0."""
    a = a.reshape(a.shape[0], -1).astype(np.float64).copy()
    t = np.arange(len(a))
    for j in range(a.shape[1]):
        ok = np.isfinite(a[:, j])
        if not ok.any():
            a[:, j] = 0.0
        elif not ok.all():
            a[:, j] = np.interp(t, t[ok], a[ok, j])
    return a


def features_2d(xy: np.ndarray, score: np.ndarray, box_h: np.ndarray) -> np.ndarray:
    """xy (T,17,2) smoothed pixels (NaN = empty), score (T,17), box_h (T,) -> (T,51)."""
    pelvis = (xy[:, LHIP] + xy[:, RHIP]) / 2
    rel = (xy - pelvis[:, None, :]) / box_h[:, None, None]
    rel = fill_time(rel).reshape(len(xy), 17, 2)
    sc = np.where(np.isfinite(xy[..., 0]), np.nan_to_num(score), 0.0)
    return np.concatenate([rel, sc[..., None]], axis=2).reshape(len(xy), 51)


def speed(px: np.ndarray, py: np.ndarray, fps: float) -> np.ndarray:
    x, y = fill_time(np.stack([px, py], 1)).T
    v = np.hypot(np.gradient(x), np.gradient(y)) * fps
    return np.convolve(np.pad(v, 2, mode="edge"), np.ones(5) / 5, mode="valid")


def build_features(cfg=None) -> dict:
    cfg = cfg or config()
    labels = load_frozen(cfg)
    key = {k["id"]: k for k in json.loads((out_dir(cfg) / "key.json").read_text())}
    fps = cfg["gsr"]["fps"]
    with np.load(cfg["paths"]["data"] / "lift" / "actions_pose3d.npz", allow_pickle=True) as z:
        lift = {k: z[k] for k in ("candidate_id", "frame", "vp", "mb")}      # read each array once
    idx = {}
    for i, (c, f) in enumerate(zip(lift["candidate_id"], lift["frame"])):
        idx[(str(c), int(f))] = i
    con = duckdb.connect(str(cfg["actions"]["duckdb"]), read_only=True)
    pose = con.sql("select candidate_id, frame, joint, x_s, y_s, score from pose2d").df()
    pos = con.sql("select clip, track_id, frame, box_h, pitch_x, pitch_y from positions").df()
    con.close()
    pose = {c: g for c, g in pose.groupby("candidate_id")}
    pos = {k: g.set_index("frame") for k, g in pos.groupby(["clip", "track_id"])}
    out = {k: [] for k in ("2d", "3d", "mb", "2d_speed", "3d_speed")}
    meta = {"id": [], "y": [], "split": [], "clip": [], "game_id": [], "filled_3d": []}
    for iid in sorted(labels):
        lab = labels[iid]
        if lab not in CLASSES:
            continue
        k = key[iid]
        frames = np.arange(k["w0"], k["w1"] + 1)
        g = pose[k["candidate_id"]]
        xy = np.full((len(frames), 17, 2), np.nan)
        sc = np.zeros((len(frames), 17))
        rows = g[(g.frame >= k["w0"]) & (g.frame <= k["w1"])]
        fi, ji = rows.frame.to_numpy() - k["w0"], rows.joint.to_numpy()
        xy[fi, ji, 0], xy[fi, ji, 1], sc[fi, ji] = rows.x_s, rows.y_s, rows.score
        p = pos[(k["clip"], k["track_id"])].reindex(np.arange(k["f0"], k["f1"] + 1))
        bh = fill_time(p.box_h.loc[frames].to_numpy()[:, None])[:, 0]
        sp = speed(p.pitch_x.to_numpy(), p.pitch_y.to_numpy(), fps)[frames - k["f0"]]
        f2 = features_2d(xy, sc, bh)
        li = [idx.get((k["candidate_id"], int(f))) for f in frames]
        vp = np.stack([lift["vp"][i] if i is not None else np.full((17, 3), np.nan) for i in li])
        mb = np.stack([lift["mb"][i] if i is not None else np.full((17, 3), np.nan) for i in li])
        f3, fm = fill_time(vp), fill_time(mb)
        out["2d"].append(f2)
        out["3d"].append(f3)
        out["mb"].append(fm)
        out["2d_speed"].append(np.concatenate([f2, sp[:, None]], 1))
        out["3d_speed"].append(np.concatenate([f3, sp[:, None]], 1))
        meta["id"].append(iid)
        meta["y"].append(CLASSES.index(lab))
        meta["split"].append(k["split"])
        meta["clip"].append(k["clip"])
        meta["game_id"].append(k["game_id"])
        meta["filled_3d"].append(int(sum(i is None for i in li)))
    arr = {f"X_{k}": np.stack(v).astype(np.float32) for k, v in out.items()}
    arr.update({k: np.array(v) for k, v in meta.items()})
    return arr


def features_main():
    cfg = config()
    arr = build_features(cfg)
    path = cfg["paths"]["data"] / "lift" / "actions_features.npz"
    np.savez_compressed(path, **arr)
    for k in [k for k in arr if k.startswith("X_")]:
        assert np.isfinite(arr[k]).all(), k
    sp, y = arr["split"], arr["y"]
    print(f"wrote {path}: " + ", ".join(f"{k} {arr[k].shape}" for k in arr if k.startswith("X_")))
    for s in ("train", "validation", "test"):
        print(f"  {s}: {int((sp == s).sum())} windows, " +
              ", ".join(f"{c} {int(((sp == s) & (y == i)).sum())}" for i, c in enumerate(CLASSES)))
    print(f"  3D frames filled in the window: {int(arr['filled_3d'].sum())} of {arr['filled_3d'].size * 41}")


def select_main():
    cfg = config()
    c6 = cfg["check6"]
    work = cfg["paths"]["data"] / "actions_models"
    work.mkdir(parents=True, exist_ok=True)
    grid = work / "grid.json"
    grid.write_text(json.dumps({"grid": c6["grid"], "seeds": c6["seeds"], "models": c6["models"]}))
    m = cfg["paths"]["models"]
    cmd = [str(m / "poseenv/bin/python"), "-W", "ignore", "-m", "halfturn.actions_model", "select",
           "--features", str(cfg["paths"]["data"] / "lift" / "actions_features.npz"), "--out", str(work),
           "--grid", str(grid)]
    subprocess.run(cmd, check=True)


def run_predict(cfg, split: str) -> dict:
    work = cfg["paths"]["data"] / "actions_models"
    m = cfg["paths"]["models"]
    subprocess.run([str(m / "poseenv/bin/python"), "-W", "ignore", "-m", "halfturn.actions_model", "predict",
                    "--features", str(cfg["paths"]["data"] / "lift" / "actions_features.npz"), "--out", str(work),
                    "--split", split], check=True)
    return json.loads((work / f"preds_{split}.json").read_text())


def seed_scores(y, preds) -> list[float]:
    from halfturn.actions_model import macro_f1
    return [macro_f1(np.asarray(y), np.asarray(p))[0] for p in preds]


def verify_main():
    cfg = config()
    pr = run_predict(cfg, "validation")
    sel = json.loads((cfg["paths"]["data"] / "actions_models" / "select.json").read_text())
    worst = 0.0
    for name, c in sel["chosen"].items():
        got = seed_scores(pr["y"], pr["preds"][name])
        want = [s["val_macro_f1"] for s in c["seeds"]]
        worst = max(worst, max(abs(a - b) for a, b in zip(got, want)))
    for k, v in sel["baselines"].items():
        key = k if k != "majority" else "majority"
        worst = max(worst, abs(seed_scores(pr["y"], pr["preds"][key])[0] - v["val_macro_f1"]))
    print(f"validation from saved weights: largest difference from select.json {worst:.2e}")
    if worst > 1e-9:
        raise SystemExit("saved weights do not reproduce the validation scores")


def paired_bootstrap(y, clips, preds_a, preds_b, resamples, seed):
    """Resample clips with replacement; macro-F1 (mean of seeds) of a and b on the same resample each time."""
    from halfturn.actions_model import macro_f1
    y, clips = np.asarray(y), np.asarray(clips)
    A, B = np.asarray(preds_a), np.asarray(preds_b)
    uniq = np.unique(clips)
    rows = {c: np.where(clips == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    fa, fb = np.empty(resamples), np.empty(resamples)
    for i in range(resamples):
        idx = np.concatenate([rows[c] for c in rng.choice(uniq, len(uniq), replace=True)])
        fa[i] = np.mean([macro_f1(y[idx], p[idx])[0] for p in A])
        fb[i] = np.mean([macro_f1(y[idx], p[idx])[0] for p in B])
    return fa, fb


def judge(f3: float, f2: float, ci_low: float, majority: float, floor: float = 0.15) -> dict:
    """check6 pass line: 3D above 2D, paired 95% interval of 3D - 2D above 0, best model >= majority + floor."""
    above = f3 > f2
    interval = ci_low > 0
    floor_ok = max(f3, f2) - majority >= floor
    return {"3d_above_2d": above, "interval_above_0": interval, "floor_met": floor_ok,
            "pass": bool(above and interval and floor_ok)}


def test_main():
    from halfturn.actions_model import confusion, macro_f1
    cfg = config()
    c6 = cfg["check6"]
    work = cfg["paths"]["data"] / "actions_models"
    if (work / "preds_test.json").exists():
        raise SystemExit("the test split was already predicted (check 6 is run once); see results/check6.md")
    pr = run_predict(cfg, "test")
    y, clips, P = np.asarray(pr["y"]), pr["clip"], pr["preds"]
    names = {"2d": "2D", "3d": "3D VideoPose3D (main)", "mb": "3D MotionBERT-Lite", "2d_speed": "2D + speed",
             "3d_speed": "3D + speed"}
    sc = {k: seed_scores(y, v) for k, v in P.items()}
    per = {k: np.mean([macro_f1(y, np.asarray(p))[1] for p in v], 0) for k, v in P.items()}
    maj = sc["majority"][0]
    bs = c6["bootstrap"]
    f3s, f2s = paired_bootstrap(y, clips, P["cnn1d_3d"], P["cnn1d_2d"], bs["resamples"], bs["seed"])
    d = f3s - f2s
    lo, hi = np.percentile(d, [2.5, 97.5])
    f3, f2 = float(np.mean(sc["cnn1d_3d"])), float(np.mean(sc["cnn1d_2d"]))
    verdict = judge(f3, f2, float(lo), maj)
    gs = {}
    for a, b in (("gru_3d", "gru_2d"), ("cnn1d_mb", "cnn1d_2d")):
        fa, fb = paired_bootstrap(y, clips, P[a], P[b], bs["resamples"], bs["seed"])
        gs[(a, b)] = (float(np.mean(sc[a]) - np.mean(sc[b])), *np.percentile(fa - fb, [2.5, 97.5]))
    ci3, ci2 = np.percentile(f3s, [2.5, 97.5]), np.percentile(f2s, [2.5, 97.5])
    counts = np.bincount(y, minlength=4)
    L = ["# Check 6: does 3D pose classify actions better than 2D? (step C4, run once)", "",
         f"**Result: {'PASS' if verdict['pass'] else 'FAIL'}.** On the 3 test-split matches (games 7, 8, 11; "
         f"{len(y)} windows from {len(set(clips))} clips), the main model (1D CNN, mean of seeds 0 1 2) scores macro-F1 "
         f"**{f3:.3f} on 3D (VideoPose3D)** against **{f2:.3f} on 2D**: difference {f3 - f2:+.3f}, paired 95% interval "
         f"{lo:+.3f} to {hi:+.3f} (bootstrap over test clips, {bs['resamples']} resamples, seed {bs['seed']}).", "",
         "Pass line (configs/base.yaml check6, pre-registered before any label): " + c6["pass_line"] + ".", "",
         f"- 3D above 2D: **{'yes' if verdict['3d_above_2d'] else 'no'}** ({f3:.3f} against {f2:.3f})",
         f"- paired 95% interval of 3D minus 2D above 0: **{'yes' if verdict['interval_above_0'] else 'no'}** (lower end {lo:+.3f})",
         f"- better model at least 0.15 above the majority baseline ({maj:.3f}): **{'yes' if verdict['floor_met'] else 'no'}** "
         f"({max(f3, f2) - maj:+.3f})", "",
         f"Test windows: pass {counts[0]}, shot {counts[1]}, challenge {counts[2]}, run {counts[3]}. Settings frozen at "
         "step C3 (results/check6_settings.json); the saved weights were loaded, nothing was retrained or re-chosen. Before "
         "this run the same weights were checked to give back the validation scores exactly.", "",
         "## Test macro-F1, every model (mean of the seeds; per-class F1 beside it)", "",
         "| features | model | test macro-F1 | seeds | 95% interval | pass | shot | challenge | run |",
         "|---|---|---:|---|---|---:|---:|---:|---:|"]
    for fs in ("2d", "3d", "mb", "2d_speed", "3d_speed"):
        for m in ("cnn1d", "gru"):
            k = f"{m}_{fs}"
            ci = ""
            if k == "cnn1d_3d":
                ci = f"{ci3[0]:.3f} to {ci3[1]:.3f}"
            elif k == "cnn1d_2d":
                ci = f"{ci2[0]:.3f} to {ci2[1]:.3f}"
            L.append(f"| {names[fs]} | {m}{' (main)' if m == 'cnn1d' else ''} | **{np.mean(sc[k]):.3f}** | "
                     + ", ".join(f"{s:.3f}" for s in sc[k]) + f" | {ci} | " + " | ".join(f"{x:.2f}" for x in per[k]) + " |")
    for fs in ("2d", "3d", "mb", "2d_speed", "3d_speed"):
        k = f"logreg_{fs}"
        L.append(f"| {names[fs]} | logistic regression | {sc[k][0]:.3f} | | | " + " | ".join(f"{x:.2f}" for x in per[k]) + " |")
    L.append(f"| (none) | majority class (pass) | {maj:.3f} | | | " + " | ".join(f"{x:.2f}" for x in per["majority"]) + " |")
    L += ["", "Described only, the same paired bootstrap: "
          + "; ".join(f"{a} minus {b} {v[0]:+.3f} (interval {v[1]:+.3f} to {v[2]:+.3f})" for (a, b), v in gs.items()) + ".", "",
          "## Confusion, main model (rows: Hafiz's label; columns: prediction; summed over the 3 seeds)", ""]
    for k in ("cnn1d_2d", "cnn1d_3d"):
        cm = np.sum([confusion(y, np.asarray(p)) for p in P[k]], 0)
        L += [f"**{names[k.split('_', 1)[1]]}**", "", "| label | " + " | ".join(CLASSES) + " |", "|---|" + "---:|" * 4]
        L += [f"| {CLASSES[i]} | " + " | ".join(str(v) for v in cm[i]) + " |" for i in range(4)] + [""]
    L += ["## Caveats", "",
          "- 278 labelled windows in all (101 train, 89 validation, 88 test) from 9 matches; challenge ended at 77, 3 under the "
          "pre-registered 80 (results/action_labels.md), and shot has 28 (9 in test), so shot F1 moves a lot with one window.",
          "- One labeller (Hafiz), no agreement check; the 44% \"other\" windows are left out of training and scoring.",
          "- Pose comes from a single broadcast camera; 3D is lifted from the same 2D keypoints, so 3D can only add what the "
          "lifter's prior adds.", "",
          "Command: `python -m halfturn.train_actions test` (refuses to run a second time)."]
    out = REPO / "results" / "check6.md"
    out.write_text("\n".join(L) + "\n")
    (REPO / "results" / "check6.json").write_text(json.dumps(
        {"verdict": verdict, "f1_3d": f3, "f1_2d": f2, "diff": f3 - f2, "ci": [float(lo), float(hi)], "majority": maj,
         "scores": sc}, indent=1) + "\n")
    print("\n".join(L[:12]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["features", "select", "verify", "test"])
    a = ap.parse_args(argv)
    {"features": features_main, "select": select_main, "verify": verify_main, "test": test_main}[a.cmd]()


if __name__ == "__main__":
    main()
