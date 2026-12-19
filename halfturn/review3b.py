"""Check 3b (v1.1) review screen and scoring: blind, on the validation split, scored once.

    python -m halfturn.review3b serve [--port 8767]   # then open http://127.0.0.1:8767
    python -m halfturn.review3b score                 # stop the server first; -> results/check3b.md

The page sees only pack.json and items/*.json (no model output, not the tool's moment). Marks go to
private/review/check3b.json (git-ignored). Rules are in configs/base.yaml review3b, fixed before any
marking. `score` runs once: it writes private/review/check3b_scored.json, after which the server refuses
marks and `score` refuses to run again.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from halfturn.orient import body_shape
from halfturn.review import wilson
from halfturn.review3 import ARROWS, mcnemar_p
from halfturn.synth_geometry import angle_diff_deg, wrap_deg
from halfturn.utils import REPO_ROOT

PAGE = Path(__file__).with_name("review3b_page.html")
METHODS = ("vp", "mb", "2d")


def paths(cfg):
    marks = cfg["paths"]["review_marks"]
    return cfg["paths"]["data"] / "review3b", marks / "check3b.json", marks / "check3b_scored.json"


def load_marks(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def clean_mark(body: dict, n_frames: int) -> dict:
    """Only the fields the page may set, checked."""
    rec = body.get("reception") if body.get("reception") in ("yes", "no") else None
    arrow = body.get("arrow")
    arrow = int(arrow) if arrow is not None and str(arrow).lstrip("-").isdigit() and 0 <= int(arrow) < 8 else None
    touch = body.get("touch")
    touch = int(touch) if touch is not None and str(touch).isdigit() and 1 <= int(touch) <= n_frames else None
    return {"reception": rec, "touch": touch, "arrow": arrow, "cant_tell": bool(body.get("cant_tell")),
            "at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def is_done(m: dict | None) -> bool:
    """An item is finished when it is not a reception, or can't tell, or a reception with its touch and arrow."""
    if not m:
        return False
    if m.get("reception") == "no":
        return True
    if m.get("reception") != "yes":
        return False
    return bool(m.get("cant_tell")) or (m.get("arrow") is not None and m.get("touch") is not None)


class Handler(BaseHTTPRequestHandler):
    cfg: dict = {}

    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        pack, marks, scored = paths(self.cfg)
        path = self.path.split("?")[0]
        if path == "/":
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/pack":
            return self._send(200, (pack / "pack.json").read_bytes(), "application/json")
        if path == "/api/marks":
            return self._json({"marks": load_marks(marks), "scored": scored.exists()})
        m = re.fullmatch(r"/api/item/(B\d{3})", path)
        if m and (pack / "items" / f"{m.group(1)}.json").exists():
            return self._send(200, (pack / "items" / f"{m.group(1)}.json").read_bytes(), "application/json")
        m = re.fullmatch(r"/media/(B\d{3}(?:_wide)?\.mp4)", path)
        if m and (pack / "clips" / m.group(1)).exists():
            data = (pack / "clips" / m.group(1)).read_bytes()
            rng = self.headers.get("Range")
            if rng:
                a, b = re.match(r"bytes=(\d*)-(\d*)", rng).groups()
                a = int(a or 0)
                b = min(int(b) if b else len(data) - 1, len(data) - 1)
                return self._send(206, data[a:b + 1], "video/mp4", {"Accept-Ranges": "bytes",
                                                                    "Content-Range": f"bytes {a}-{b}/{len(data)}"})
            return self._send(200, data, "video/mp4", {"Accept-Ranges": "bytes"})
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        pack, marks, scored = paths(self.cfg)
        if scored.exists():
            return self._json({"ok": False, "error": "already scored: marks are frozen"}, 409)
        m = re.fullmatch(r"/api/marks/(B\d{3})", self.path)
        item = pack / "items" / f"{m.group(1)}.json" if m else None
        if not m or not item.exists():
            return self._send(404, b"not found", "text/plain")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        d = load_marks(marks)
        d[m.group(1)] = clean_mark(body, json.loads(item.read_text())["n_frames"])
        marks.parent.mkdir(parents=True, exist_ok=True)
        marks.write_text(json.dumps(d, indent=1))
        return self._json({"ok": True})


def serve(port=8767):
    from halfturn import v11
    Handler.cfg = v11.config()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Check 3b blind review: http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    srv.serve_forever()


# ---------- scoring ----------

def scored_rows(key: list[dict], marks: dict, shapes: dict, n_needed: int):
    """Walk the items in pack order; the first n_needed receptions with an arrow are scored.

    Returns (rows, counts). Raises ValueError if an item before the last scored one is unmarked."""
    rows, counts = [], {"walked": 0, "not_reception": 0, "cant_tell": 0}
    for k in key:
        if len(rows) >= n_needed:
            break
        m = marks.get(k["id"])
        if not is_done(m):
            raise ValueError(f"{k['id']} is not finished: every item before the {n_needed}th scored reception must be marked")
        counts["walked"] += 1
        if m["reception"] == "no":
            counts["not_reception"] += 1
            continue
        if m.get("cant_tell"):
            counts["cant_tell"] += 1
            continue
        s = shapes[k["candidate_id"]]
        his = ARROWS[m["arrow"]]
        row = {"id": k["id"], "candidate_id": k["candidate_id"], "his_deg": his,
               "his_touch_frame": k["f0"] + m["touch"] - 1, "in_reach_frame": k["frame"],
               "read_frame": int(s["read_frame"]), "turning": bool(s["turning"]),
               "his_shape": body_shape(wrap_deg(his - s["goal_dir_deg"])) if np.isfinite(s["goal_dir_deg"]) else None}
        for meth in METHODS:
            row[f"err_{meth}"] = float(angle_diff_deg(s[f"facing_{meth}"], his))
            row[f"shape_{meth}"] = s[f"shape_{meth}"]
        rows.append(row)
    return rows, counts


def verdict(rows: pd.DataFrame, within: float, share: float) -> tuple[bool, dict]:
    hits = {m: int((rows[f"err_{m}"] <= within).sum()) for m in METHODS}
    n = len(rows)
    return n > 0 and hits["vp"] >= share * n and hits["vp"] > hits["2d"], hits


def score(cfg=None):
    from halfturn import v11
    from halfturn.db import connect
    cfg = cfg or v11.config()
    r3b = cfg["review3b"]
    pack, mp, scored = paths(cfg)
    if scored.exists():
        raise SystemExit(f"Already scored on {json.loads(scored.read_text())['at']}: check 3b is scored once.")
    key = json.loads((pack / "key.json").read_text())
    marks = load_marks(mp)
    con = connect(cfg, read_only=True)
    sh = con.execute("SELECT * FROM receptions_shape").df().set_index("candidate_id")
    con.close()
    rows, counts = scored_rows(key, marks, sh.to_dict("index"), r3b["receptions"])
    rows = pd.DataFrame(rows)
    n, within = len(rows), r3b["within_deg"]
    ok, hits = verdict(rows, within, r3b["pass_share"])
    b = int(((rows.err_vp <= within) & (rows.err_2d > within)).sum())
    c = int(((rows.err_vp > within) & (rows.err_2d <= within)).sum())
    lab = {"vp": "3D, VideoPose3D (main)", "mb": "3D, MotionBERT-Lite", "2d": "2D baseline"}
    L = ["# Check 3b: would a coach agree? (v1.1, validation split)", "",
         "Blind review on 58 clips from 3 matches Hafiz had not reviewed. For each item he saw a close and a wide clip "
         "of the player (ringed in one colour throughout; the clip's start and end jittered, so the tool's moment was not "
         "shown) and a minimap, said whether it was a reception, stepped to the frame of the first touch and picked the "
         "chest's facing from 8 arrows, or can't tell. Body shape comes from his arrow and the goal line. Rules fixed in "
         "configs/base.yaml review3b before marking; one reviewer, who is also the builder's client; scored once.", "",
         f"Items walked in pack order: {counts['walked']} (of {len(key)} built). Not a reception: {counts['not_reception']}. "
         f"Can't tell: {counts['cant_tell']}. **Scored: {n} receptions** (pre-registered: the first {r3b['receptions']}).", "",
         f"v1.1 reads the body {cfg['contact']['delay_s']} s after the in-reach frame. A method agrees when its angle is "
         f"within {within} degrees of Hafiz's arrow (\"within one arrow\").", "",
         "| method | within one arrow | 95% interval | mean difference | same body shape as Hafiz's arrow |",
         "|---|---:|---:|---:|---:|"]
    for m in METHODS:
        lo, hi = wilson(hits[m], n)
        ws = rows.dropna(subset=["his_shape"])
        same = (ws[f"shape_{m}"] == ws.his_shape).mean() if len(ws) else float("nan")
        L.append(f"| {lab[m]} | {hits[m]} of {n} ({100 * hits[m] / n:.0f}%) | {100 * lo:.0f}% to {100 * hi:.0f}% | "
                 f"{rows[f'err_{m}'].mean():.0f} deg | {100 * same:.0f}% |")
    t = rows.turning
    dt = rows.his_touch_frame - rows.in_reach_frame
    L += ["", f"3D (VideoPose3D) right where 2D is wrong: {b}; 2D right where 3D is wrong: {c} (exact McNemar p = "
          f"{mcnemar_p(b, c):.3f}).", "",
          f"Turning flag: {int(t.sum())} flagged, within one arrow {int((rows.err_vp[t] <= within).sum())} of {int(t.sum())}; "
          f"not flagged {int((rows.err_vp[~t] <= within).sum())} of {int((~t).sum())} (described, not part of the pass).", "",
          f"Hafiz's touch frame minus the in-reach frame: median {dt.median():.0f} frames (middle half {dt.quantile(.25):.0f} "
          f"to {dt.quantile(.75):.0f}); v1.1 reads at +{int(round(cfg['contact']['delay_s'] * cfg['gsr']['fps']))} "
          f"(described, not part of the pass).", "",
          f"**Pass line (pre-registered): VideoPose3D within one arrow on at least {100 * r3b['pass_share']:.0f}% of scored "
          f"receptions, and more than 2D. {'PASS' if ok else 'Not passed'}.**", "",
          "Check 3 (v1.0, test split) stays a FAIL at 67%: results/check3.md.", ""]
    (REPO_ROOT / "results" / "check3b.md").write_text("\n".join(L))
    scored.write_text(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "scored": n, "pass": bool(ok)}))
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8767)
    sub.add_parser("score")
    a = ap.parse_args(argv)
    serve(a.port) if a.cmd == "serve" else score()


if __name__ == "__main__":
    main()
