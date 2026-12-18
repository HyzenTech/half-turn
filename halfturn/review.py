"""Check 4 review screen (Phase 1): Hafiz confirms reception candidates on the review clips.

    python -m halfturn.review serve [--port 8765]   # then open http://127.0.0.1:8765
    python -m halfturn.review score                 # check 4 -> results/check4.md, table review_marks
                                                    # (stop the server first: DuckDB allows one writer)

The page plays each review clip's video (made on Kaggle, kept outside git) with the GSR label boxes
drawn over it. For each candidate Hafiz answers yes, no or unsure; he adds any reception the finder
missed by pausing and clicking the player; "Clip done" means he watched the whole clip, so recall can
be measured on it. Marks are saved as private/review/check4_<clip>.json (git-ignored). Local only:
the server listens on 127.0.0.1 and serves broadcast video, so it is never deployed.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from halfturn.utils import REPO_ROOT, load_config

PAGE = Path(__file__).with_name("review_page.html")
MATCH_FRAMES = 12          # an added reception within this many frames of a candidate (same player) is that candidate


def marks_path(cfg: dict, clip: str) -> Path:
    return cfg["paths"]["review_marks"] / f"check4_{clip}.json"


def video_path(cfg: dict, clip: str) -> Path:
    return cfg["paths"]["kaggle_out"] / "phase1" / "review" / f"{clip}.mp4"


def clip_payload(cfg: dict, clip: str) -> dict:
    from halfturn.db import connect
    con = connect(cfg, read_only=True)
    cands = con.execute("""SELECT candidate_id, frame, track_id, kind, role, team, jersey, ball_speed_mps
                           FROM candidates WHERE clip = ? ORDER BY frame""", [clip]).df()
    pos = con.execute("""SELECT frame, track_id, category, team, jersey, box_x, box_y, box_w, box_h
                         FROM positions WHERE clip = ? ORDER BY frame""", [clip]).df()
    con.close()
    frames: dict[int, list] = {}
    nn = lambda x: None if x is None or (isinstance(x, float) and math.isnan(x)) else x
    for r in pos.itertuples(index=False):
        if any(math.isnan(v) for v in (r.box_x, r.box_y, r.box_w, r.box_h)):
            continue
        frames.setdefault(int(r.frame), []).append(
            [int(r.track_id), r.category, nn(r.team), nn(r.jersey), round(r.box_x), round(r.box_y), round(r.box_w), round(r.box_h)])
    mp = marks_path(cfg, clip)
    marks = json.loads(mp.read_text()) if mp.exists() else {"clip": clip, "done": False, "candidates": {}, "added": []}
    return {"clip": clip, "fps": cfg["gsr"]["fps"], "candidates": json.loads(cands.to_json(orient="records")),
            "frames": frames, "marks": marks, "has_video": video_path(cfg, clip).exists()}


def clips_payload(cfg: dict) -> list[dict]:
    from halfturn.db import connect
    from halfturn.receptions import review_clips
    con = connect(cfg, read_only=True)
    counts = dict(con.execute("SELECT clip, count(*) FROM candidates GROUP BY clip").fetchall())
    con.close()
    out = []
    for c in review_clips(cfg):
        mp = marks_path(cfg, c)
        m = json.loads(mp.read_text()) if mp.exists() else {}
        out.append({"clip": c, "candidates": counts.get(c, 0), "answered": len(m.get("candidates", {})),
                    "added": len(m.get("added", [])), "done": bool(m.get("done"))})
    return out


class Handler(BaseHTTPRequestHandler):
    cfg: dict = {}

    def log_message(self, *a):      # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, allow_nan=False).encode(), "application/json")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/clips":
            return self._json(clips_payload(self.cfg))
        m = re.fullmatch(r"/api/clip/(SNGS-\d+)", path)
        if m:
            return self._json(clip_payload(self.cfg, m.group(1)))
        m = re.fullmatch(r"/video/(SNGS-\d+)\.mp4", path)
        if m:
            return self._video(video_path(self.cfg, m.group(1)))
        self._send(404, b"not found", "text/plain")

    def _video(self, p: Path):
        if not p.exists():
            return self._send(404, b"no video", "text/plain")
        size = p.stat().st_size
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m.group(1):
                start = int(m.group(1))
            if m.group(2):
                end = min(int(m.group(2)), size - 1)
        with open(p, "rb") as f:
            f.seek(start)
            body = f.read(end - start + 1)
        extra = {"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{size}"}
        self._send(206 if rng else 200, body, "video/mp4", extra)

    def do_POST(self):
        m = re.fullmatch(r"/api/marks/(SNGS-\d+)", self.path)
        if not m:
            return self._send(404, b"not found", "text/plain")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        clip = m.group(1)
        marks = {"clip": clip, "reviewer": "Hafiz", "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "done": bool(body.get("done")),
                 "candidates": {k: v for k, v in body.get("candidates", {}).items() if v in ("yes", "no", "unsure")},
                 "added": [{"frame": int(a["frame"]), "track_id": int(a["track_id"])} for a in body.get("added", [])]}
        p = marks_path(self.cfg, clip)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(marks, indent=1))
        self._json({"ok": True, "saved_at": marks["saved_at"]})


def serve(port: int = 8765):
    cfg = load_config()
    Handler.cfg = cfg
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Review screen: http://127.0.0.1:{port}  (Ctrl+C to stop; marks go to {cfg['paths']['review_marks']})", flush=True)
    srv.serve_forever()


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def score_marks(cands: list[dict], marks: dict) -> dict:
    """Recall and precision of the finder on one reviewed clip."""
    ans = marks.get("candidates", {})
    yes = [c for c in cands if ans.get(c["candidate_id"]) == "yes"]
    no = [c for c in cands if ans.get(c["candidate_id"]) == "no"]
    missed = [a for a in marks.get("added", [])
              if not any(c["track_id"] == a["track_id"] and abs(c["frame"] - a["frame"]) <= MATCH_FRAMES
                         and ans.get(c["candidate_id"]) == "yes" for c in cands)]
    return {"candidates": len(cands), "yes": len(yes), "no": len(no),
            "unsure": sum(1 for c in cands if ans.get(c["candidate_id"]) == "unsure"),
            "unanswered": sum(1 for c in cands if c["candidate_id"] not in ans), "missed": len(missed)}


def score(cfg: dict | None = None) -> dict:
    import pandas as pd
    from halfturn.db import connect
    from halfturn.receptions import review_clips
    cfg = cfg or load_config()
    clips = review_clips(cfg)          # opens and closes its own connection
    con = connect(cfg)                 # stop the review server first: DuckDB allows one writer
    rows, mark_rows = [], []
    for clip in clips:
        mp = marks_path(cfg, clip)
        if not mp.exists():
            continue
        marks = json.loads(mp.read_text())
        cands = con.execute("SELECT candidate_id, frame, track_id FROM candidates WHERE clip = ?", [clip]).df()
        s = score_marks(cands.to_dict("records"), marks)
        rows.append({"clip": clip, "done": marks.get("done", False), **s})
        for cid, v in marks.get("candidates", {}).items():
            mark_rows.append({"clip": clip, "candidate_id": cid, "frame": None, "track_id": None, "answer": v})
        for a in marks.get("added", []):
            mark_rows.append({"clip": clip, "candidate_id": None, "frame": a["frame"], "track_id": a["track_id"],
                              "answer": "added"})
    if mark_rows:
        mk = pd.DataFrame(mark_rows)
        con.execute("CREATE OR REPLACE TABLE review_marks AS SELECT * FROM mk")
    con.close()
    df = pd.DataFrame(rows)
    done = df[df.done & (df.unanswered == 0)] if not df.empty else df
    tp, fn = int(done.yes.sum()) if not done.empty else 0, int(done.missed.sum()) if not done.empty else 0
    yes_no = (int(done.yes.sum()) + int(done.no.sum())) if not done.empty else 0
    recall = tp / (tp + fn) if tp + fn else float("nan")
    lo, hi = wilson(tp, tp + fn)
    prec = tp / yes_no if yes_no else float("nan")
    summary = {"clips_reviewed": len(done), "receptions": tp + fn, "found": tp, "missed": fn,
               "recall": recall, "recall_ci95": [lo, hi], "precision": prec, "pass": recall >= 0.8}
    n_target = cfg["receptions"]["review_clips"]
    lines = ["# Check 4: does the finder find the receptions?", "",
             "Hafiz reviewed the candidates on the review clips in the local review screen and added every "
             "reception the finder missed. Only clips marked done with every candidate answered count. "
             "One reviewer (Hafiz); he saw the candidates, so this is not a blind count.", "",
             f"- Clips counted: {len(done)} of {n_target}.",
             f"- Receptions (confirmed candidates plus added ones): {tp + fn}; found by the finder: {tp}; missed: {fn}.",
             (f"- **Recall: {100 * recall:.0f}%** (95% interval {100 * lo:.0f}% to {100 * hi:.0f}%). "
              f"Pass line: at least 80%. **{'Pass' if summary['pass'] else 'Not passed'}.**")
             if tp + fn else "- **Recall: not measured yet** (no clip marked done).",
             f"- Precision (share of answered candidates that were receptions): {100 * prec:.0f}%. "
             "The analyst rejects the false ones, so this matters less.", "",
             "## Per clip", "", df.to_markdown(index=False) if not df.empty else "(no marks yet)", ""]
    (REPO_ROOT / "results" / "check4.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8765)
    sub.add_parser("score")
    args = ap.parse_args(argv)
    if args.cmd == "serve":
        serve(args.port)
    else:
        score()


if __name__ == "__main__":
    main()
