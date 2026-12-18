"""Phase 3 review screen and scoring for checks 1 and 3 (blind; scored once).

    python -m halfturn.review3 serve [--port 8766]   # then open http://127.0.0.1:8766
    python -m halfturn.review3 score                 # stop the server first; -> results/check1.md, results/check3.md

The page sees only pack.json (no model output). Marks go to private/review/check1.json and
check3.json (git-ignored). `score` runs once: it writes private/review/scored.json, after which the
server refuses further marks and `score` refuses to run again (plan: "review sets scored once").
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from halfturn.review import wilson
from halfturn.synth_geometry import angle_diff_deg
from halfturn.utils import REPO_ROOT, load_config

PAGE = Path(__file__).with_name("review3_page.html")
ARROWS = [0, 45, 90, 135, 180, -135, -90, -45]       # pitch frame, deg CCW from +x (toward the right-hand goal)


def paths(cfg):
    pack = cfg["paths"]["data"] / "review3"
    marks = cfg["paths"]["review_marks"]
    return pack, marks / "check1.json", marks / "check3.json", marks / "scored.json"


def load_marks(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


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
        pack, m1, m3, scored = paths(self.cfg)
        path = self.path.split("?")[0]
        if path == "/":
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/pack":
            return self._send(200, (pack / "pack.json").read_bytes(), "application/json")
        if path == "/api/marks":
            return self._json({"check1": load_marks(m1), "check3": load_marks(m3), "scored": scored.exists()})
        m = re.fullmatch(r"/media/(check1|check3)/([CR]\d{3}(?:_frame)?\.(?:jpg|mp4))", path)
        if m:
            f = pack / m.group(1) / m.group(2)
            if not f.exists():
                return self._send(404, b"missing", "text/plain")
            data = f.read_bytes()
            ctype = "video/mp4" if f.suffix == ".mp4" else "image/jpeg"
            rng = self.headers.get("Range")
            if rng and f.suffix == ".mp4":
                a, b = re.match(r"bytes=(\d*)-(\d*)", rng).groups()
                a = int(a or 0)
                b = min(int(b) if b else len(data) - 1, len(data) - 1)
                return self._send(206, data[a:b + 1], ctype, {"Accept-Ranges": "bytes",
                                                             "Content-Range": f"bytes {a}-{b}/{len(data)}"})
            return self._send(200, data, ctype, {"Accept-Ranges": "bytes"})
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        pack, m1, m3, scored = paths(self.cfg)
        if scored.exists():
            return self._json({"ok": False, "error": "already scored: marks are frozen"}, 409)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        m = re.fullmatch(r"/api/marks/check1/(C\d{3})", self.path)
        if m and body.get("usable") in ("yes", "no", None):
            d = load_marks(m1)
            if body["usable"] is None:
                d.pop(m.group(1), None)
            else:
                d[m.group(1)] = {"usable": body["usable"], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            m1.parent.mkdir(parents=True, exist_ok=True)
            m1.write_text(json.dumps(d, indent=1))
            return self._json({"ok": True})
        m = re.fullmatch(r"/api/marks/check3/(R\d{3})", self.path)
        if m:
            mark = {"reception": body.get("reception") if body.get("reception") in ("yes", "no") else None,
                    "arrow": int(body["arrow"]) if body.get("arrow") is not None and 0 <= int(body["arrow"]) < 8 else None,
                    "cant_tell": bool(body.get("cant_tell")),
                    "shape": body.get("shape") if body.get("shape") in ("open", "half", "closed") else None,
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            d = load_marks(m3)
            d[m.group(1)] = mark
            m3.parent.mkdir(parents=True, exist_ok=True)
            m3.write_text(json.dumps(d, indent=1))
            return self._json({"ok": True})
        self._send(404, b"not found", "text/plain")


def serve(port=8766):
    cfg = load_config()
    Handler.cfg = cfg
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Blind review: http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    srv.serve_forever()


# ---------- scoring ----------

def check3_rows(key3, marks3, shapes):
    """One row per item Hafiz rated as a reception with an arrow: his angle and each method's error."""
    rows = []
    for k in key3:
        m = marks3.get(k["id"])
        if not m:
            continue
        is_rec = k["confirmed"] or m.get("reception") == "yes"
        if not is_rec or m.get("cant_tell") or m.get("arrow") is None:
            continue
        s = shapes[k["candidate_id"]]
        his = ARROWS[m["arrow"]]
        row = {"id": k["id"], "candidate_id": k["candidate_id"], "confirmed": k["confirmed"], "his_deg": his,
               "his_shape": m.get("shape")}
        for meth in ("vp", "mb", "2d"):
            row[f"err_{meth}"] = float(angle_diff_deg(s[f"facing_{meth}"], his))
            row[f"shape_{meth}"] = s[f"shape_{meth}"]
        rows.append(row)
    return rows


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value for b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def score(cfg=None):
    import pandas as pd
    from halfturn.db import connect
    cfg = cfg or load_config()
    pack, m1, m3, scored = paths(cfg)
    if scored.exists():
        raise SystemExit(f"Already scored on {json.loads(scored.read_text())['at']}: review sets are scored once.")
    key = json.loads((pack / "key.json").read_text())
    marks1, marks3 = load_marks(m1), load_marks(m3)
    r3 = cfg["review3"]
    within = r3["within_deg"]
    # check 1
    k1 = pd.DataFrame(key["check1"])
    k1["usable"] = k1["id"].map(lambda i: marks1.get(i, {}).get("usable"))
    done1 = k1.dropna(subset=["usable"])
    L1 = ["# Check 1: is the 2D pose usable?", "",
          f"Hafiz marked {len(done1)} of {len(k1)} shuffled player crops (one frame each from different reception "
          "candidates' windows, the 2D skeleton drawn as the tool uses it): usable or not. "
          f"Close = the player's box is at least {r3['close_box_px']} px tall (set before marking).", "",
          "| shots | marked | usable | share | 95% interval |", "|---|---:|---:|---:|---:|"]
    res1 = {}
    for lab, g in (("close", done1[done1.close]), ("wide", done1[~done1.close]), ("all", done1)):
        u = int((g.usable == "yes").sum())
        lo, hi = wilson(u, len(g))
        res1[lab] = u / len(g) if len(g) else float("nan")
        L1.append(f"| {lab} | {len(g)} | {u} | {100 * res1[lab]:.0f}% | {100 * lo:.0f}% to {100 * hi:.0f}% |")
    p1 = res1["close"] >= 0.8
    L1 += ["", f"**Pass line: at least 80% usable in close shots. {'Pass' if p1 else 'Not passed'}** "
           f"({100 * res1['close']:.0f}%). Wide shots reported as they are: {100 * res1['wide']:.0f}%.", "",
           "One reviewer, who is also the builder's client; scored once.", ""]
    # check 3
    con = connect(cfg, read_only=True)
    sh = con.execute("SELECT * FROM receptions_shape").df().set_index("candidate_id")
    con.close()
    shapes = {cid: r for cid, r in sh.to_dict("index").items()}
    rated = [k for k in key["check3"] if k["id"] in marks3]
    not_rec = sum(1 for k in rated if not k["confirmed"] and marks3[k["id"]].get("reception") == "no")
    cant = sum(1 for k in rated if marks3[k["id"]].get("cant_tell"))
    rows = pd.DataFrame(check3_rows(key["check3"], marks3, shapes))
    n = len(rows)
    L3 = ["# Check 3: would a coach agree?", "",
          "Blind review: for each reception Hafiz saw a 2-second clip around the player (first touch marked), the "
          "full frame at the touch and a minimap from the labels, then picked the player's facing from 8 arrows and "
          "open, half-turned or closed. No model output was shown. One reviewer, who is also the builder's client; "
          "scored once.", "",
          f"Items: {len(key['check3'])} ({sum(k['confirmed'] for k in key['check3'])} confirmed in check 4, the rest "
          f"candidates from unreviewed clips). Marked: {len(rated)}. Not a reception: {not_rec}. Can't tell: {cant}. "
          f"**Scored: {n} receptions.**", "",
          f"A method agrees when its angle is within {within} degrees of Hafiz's arrow (\"within one arrow\").", "",
          "| method | within one arrow | 95% interval | mean difference | same body shape as Hafiz |",
          "|---|---:|---:|---:|---:|"]
    res3 = {}
    lab = {"vp": "3D, VideoPose3D (main)", "mb": "3D, MotionBERT-Lite", "2d": "2D baseline"}
    for meth in ("vp", "mb", "2d"):
        hit = (rows[f"err_{meth}"] <= within) if n else pd.Series(dtype=bool)
        k_ = int(hit.sum())
        lo, hi = wilson(k_, n)
        res3[meth] = k_ / n if n else float("nan")
        with_shape = rows.dropna(subset=["his_shape"]) if n else rows
        same = (with_shape[f"shape_{meth}"] == with_shape.his_shape).mean() if len(with_shape) else float("nan")
        L3.append(f"| {lab[meth]} | {k_} of {n} ({100 * res3[meth]:.0f}%) | {100 * lo:.0f}% to {100 * hi:.0f}% | "
                  f"{rows[f'err_{meth}'].mean():.0f} deg | {100 * same:.0f}% |")
    if n:
        b = int(((rows.err_vp <= within) & (rows.err_2d > within)).sum())
        c = int(((rows.err_vp > within) & (rows.err_2d <= within)).sum())
        p = mcnemar_p(b, c)
    else:
        b = c = 0
        p = float("nan")
    p3 = n > 0 and res3["vp"] >= 0.75 and res3["vp"] > res3["2d"]
    L3 += ["", f"3D (VideoPose3D) right where 2D is wrong: {b}; 2D right where 3D is wrong: {c} "
           f"(exact McNemar p = {p:.3f}).", "",
           f"**Pass line: 3D within one arrow at least 75%, and beats 2D. {'Pass' if p3 else 'Not passed'}.**", ""]
    (REPO_ROOT / "results" / "check1.md").write_text("\n".join(L1))
    (REPO_ROOT / "results" / "check3.md").write_text("\n".join(L3))
    scored.write_text(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "check1_marked": len(done1),
                                  "check3_scored": n}))
    print("\n".join(L1 + L3))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8766)
    sub.add_parser("score")
    a = ap.parse_args(argv)
    serve(a.port) if a.cmd == "serve" else score()


if __name__ == "__main__":
    main()
