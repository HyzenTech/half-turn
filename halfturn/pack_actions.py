"""Action classifier step C1: the labelling pack (docs/classifier-plan.md).

    python -m halfturn.pack_actions                    # build the pre-registered pack (resumable)
    python -m halfturn.pack_actions --first 5          # a trial: only the first 5 items in display order
    python -m halfturn.pack_actions --more run 30      # 30 more windows of one finder guess, in the same order

Rules are fixed in configs/base.yaml actions.pack before any labelling. Every shot guess is taken; pass,
challenge and run guesses are drawn round-robin over the 9 matches (each match's list in a seeded order) up
to their quota. The chosen items are shown in one seeded shuffle, classes mixed.

Per item: a close clip of the player and a wide clip of the frame, from 0.5 s before the window to 0.5 s
after it (the window is 1.0 s before the moment to 0.6 s after); the ring is thick inside the window and
thin outside it, and the minimap comes from the labels. The page gets only pack.json and items/*.json:
no guess, no candidate id, no clip name. key.json (with the guess) stays with the builder. Everything goes to
~/workspace/data/half-turn/actions_pack/ (outside git; broadcast frames, never published).
"""
from __future__ import annotations

import argparse
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from halfturn.actions import config, window_frames
from halfturn.pack3b import RING, _encoder, minimap_frames

_local = threading.local()
_POOL = ThreadPoolExecutor(8)
PAGE_ITEM_KEYS = {"id", "n_frames", "fps", "attacks", "minimap", "window"}
LABELS = ("pass", "shot", "challenge", "run", "other")


def out_dir(cfg):
    return cfg["paths"]["data"] / "actions_pack"


def _zip(cfg, split):
    from halfturn.remote_zip import open_remote_zip
    zs = getattr(_local, "z", None)
    if zs is None:
        zs = _local.z = {}
    if split not in zs:
        zs[split] = open_remote_zip(cfg["gsr"]["repo"], cfg["gsr"]["zips"][split])
    return zs[split]


def fetch_frames(cfg, split, clip, frames):
    return dict(_POOL.map(lambda f: (f, _zip(cfg, split).read(f"{clip}/img1/{f:06d}.jpg")), sorted(set(frames))))


# ---------- selection (pure, tested) ----------

def round_robin(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """df in a seeded order that takes one row from each match in turn (matches in a fixed order)."""
    games = sorted(df.game_id.unique())
    per = {}
    for k, g in enumerate(games):
        rows = df[df.game_id == g].sort_values("candidate_id")
        per[g] = list(rows.index[np.random.default_rng([seed, int(g)]).permutation(len(rows))])
    order, k = [], 0
    while any(per.values()):
        g = games[k % len(games)]
        if per[g]:
            order.append(per[g].pop(0))
        k += 1
    return df.loc[order].reset_index(drop=True)


def class_orders(cand: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    return {g: round_robin(cand[cand.guess == g], seed) for g in sorted(cand.guess.unique())}


def select(cand: pd.DataFrame, quota: dict, seed: int, extra: dict | None = None) -> pd.DataFrame:
    """The pack's items in display order: each guess's first quota (+ extra) of its round-robin order, then shuffled."""
    orders = class_orders(cand, seed)
    parts = []
    for g, q in quota.items():
        o = orders.get(g, cand.iloc[:0])
        n = len(o) if q == "all" else min(len(o), int(q) + (extra or {}).get(g, 0))
        parts.append(o.head(n))
    chosen = pd.concat(parts).sort_values("candidate_id").reset_index(drop=True)
    return chosen.iloc[np.random.default_rng(seed).permutation(len(chosen))].reset_index(drop=True)


def bounds(moment: int, cfg, n_frames: int = 750) -> tuple[int, int, int, int]:
    """(f0, f1) of the clip shown and (w0, w1) of the window, all clip frame numbers."""
    before, after = window_frames(cfg)
    pad = int(round(cfg["actions"]["pad_s"] * cfg["gsr"]["fps"]))
    w0, w1 = moment - before, moment + after
    return max(1, w0 - pad), min(n_frames, w1 + pad), w0, w1


# ---------- drawing ----------

def make_item(cfg, con, r, item_id, imgs):
    out, fps = out_dir(cfg), cfg["gsr"]["fps"]
    f0, f1, w0, w1 = int(r.f0), int(r.f1), int(r.w0), int(r.w1)
    b = con.execute("""SELECT frame, box_x, box_y, box_w, box_h FROM positions WHERE clip = ? AND track_id = ?
                       AND frame BETWEEN ? AND ? ORDER BY frame""", [r.clip, int(r.track_id), f0, f1]).df()
    b = b.drop_duplicates("frame").set_index("frame").reindex(range(f0, f1 + 1)).interpolate(limit_direction="both")
    cx = (b.box_x + b.box_w / 2).rolling(11, center=True, min_periods=1).mean().to_numpy()
    cy = (b.box_y + b.box_h / 2).rolling(11, center=True, min_periods=1).mean().to_numpy()
    W = float(np.clip(7 * np.median(b.box_h), 480, 1920))
    H = W * 9 / 16
    close, wide = _encoder(out / "clips" / f"{item_id}.mp4", fps), _encoder(out / "clips" / f"{item_id}_wide.mp4", fps)
    n = f1 - f0 + 1
    for i, f in enumerate(range(f0, f1 + 1)):
        img = Image.open(io.BytesIO(imgs[f])).convert("RGB")
        bb = b.loc[f]
        inside = w0 <= f <= w1
        tag = f"frame {i + 1} of {n}" + ("   |   WINDOW" if inside else "")
        x0 = float(np.clip(cx[i] - W / 2, 0, 1920 - W))
        y0 = float(np.clip(cy[i] - H / 2, 0, 1080 - H))
        crop = img.crop((int(x0), int(y0), int(x0 + W), int(y0 + H))).resize((640, 360))
        d = ImageDraw.Draw(crop)
        s = 640 / W
        fx, fy = (bb.box_x + bb.box_w / 2 - x0) * s, (bb.box_y + bb.box_h - y0) * s
        rw = max(bb.box_w * s * 0.8, 10)
        d.ellipse([fx - rw, fy - 5, fx + rw, fy + 5], outline=RING, width=4 if inside else 1)
        d.rectangle([0, 0, 640, 18], fill=(0, 0, 0))
        d.text((6, 3), tag, fill=RING if inside else (220, 220, 220))
        close.stdin.write(crop.tobytes())
        full = img.resize((640, 360))
        dd = ImageDraw.Draw(full)
        sx = 640 / 1920
        dd.ellipse([(bb.box_x - 12) * sx, (bb.box_y - 12) * sx, (bb.box_x + bb.box_w + 12) * sx,
                    (bb.box_y + bb.box_h + 12) * sx], outline=RING, width=3 if inside else 1)
        dd.rectangle([0, 0, 640, 18], fill=(0, 0, 0))
        dd.text((6, 3), tag, fill=RING if inside else (220, 220, 220))
        wide.stdin.write(full.tobytes())
    for p in (close, wide):
        p.stdin.close()
        p.wait()
    item = {"id": item_id, "n_frames": n, "fps": fps, "attacks": "right" if r.team == "left" else "left",
            "minimap": minimap_frames(con, r.clip, f0, f1, int(r.track_id)), "window": [w0 - f0 + 1, w1 - f0 + 1]}
    (out / "items" / f"{item_id}.json").write_text(json.dumps(item, separators=(",", ":")))


def build(first: int | None = None, more: tuple[str, int] | None = None):
    from halfturn.db import connect
    cfg = config()
    p = cfg["actions"]["pack"]
    out = out_dir(cfg)
    for d in ("clips", "items"):
        (out / d).mkdir(parents=True, exist_ok=True)
    con = connect(cfg, read_only=True)
    cand = con.execute("SELECT * FROM action_candidates ORDER BY candidate_id").df()
    nfr = dict(con.execute("SELECT clip, max(frame) FROM positions GROUP BY clip").fetchall())
    old = json.loads((out / "key.json").read_text()) if (out / "key.json").exists() else []
    extra = dict(json.loads((out / "extra.json").read_text())) if (out / "extra.json").exists() else {}
    if more:
        extra[more[0]] = extra.get(more[0], 0) + more[1]
    items = select(cand, p["quota"], p["seed"], extra)
    # ids are kept for items already built; new ones (from --more) get the next ids, in display order
    known = {k["candidate_id"]: k["id"] for k in old}
    nxt = len(old)
    ids = []
    for cid in items.candidate_id:
        if cid not in known:
            nxt += 1
            known[cid] = f"A{nxt:03d}"
        ids.append(known[cid])
    items["id"] = ids
    if old:      # display order: the old items as they were, the new ones after them
        rank = {k["id"]: i for i, k in enumerate(old)}
        items = items.assign(_r=[rank.get(i, len(old) + j) for j, i in enumerate(items.id)]).sort_values("_r").drop(columns="_r")
    items = items.reset_index(drop=True)
    b = [bounds(int(r.moment), cfg, int(nfr[r.clip])) for r in items.itertuples()]
    items["f0"], items["f1"], items["w0"], items["w1"] = zip(*b)
    todo = items.head(first) if first else items
    for (split, clip), g in todo.groupby(["split", "clip"]):
        need = g[[not ((out / "items" / f"{i}.json").exists() and (out / "clips" / f"{i}_wide.mp4").exists())
                  for i in g.id]]
        if need.empty:
            continue
        imgs = fetch_frames(cfg, split, clip, [f for r in need.itertuples() for f in range(r.f0, r.f1 + 1)])
        for r in need.itertuples():
            make_item(cfg, con, r, r.id, imgs)
        print(f"{split} {clip}: {len(need)} items ({len(imgs)} frames read)", flush=True)
    con.close()
    built = todo
    key = [{"id": r.id, "candidate_id": r.candidate_id, "clip": r.clip, "split": r.split, "game_id": int(r.game_id),
            "track_id": int(r.track_id), "moment": int(r.moment), "guess": r.guess, "f0": int(r.f0), "f1": int(r.f1),
            "w0": int(r.w0), "w1": int(r.w1)} for r in built.itertuples()]
    (out / "key.json").write_text(json.dumps(key, indent=1))
    (out / "extra.json").write_text(json.dumps(extra))
    (out / "pack.json").write_text(json.dumps({"items": [k["id"] for k in key], "labels": list(LABELS)}))
    by = pd.Series([k["guess"] for k in key]).value_counts().to_dict()
    print(f"pack: {len(key)} items in {out} (by guess, not shown on the page: {by})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--first", type=int, default=None, help="build only the first N items in display order (a trial)")
    ap.add_argument("--more", nargs=2, metavar=("GUESS", "N"), default=None, help="N more windows of one finder guess")
    a = ap.parse_args(argv)
    build(a.first, (a.more[0], int(a.more[1])) if a.more else None)


if __name__ == "__main__":
    main()
