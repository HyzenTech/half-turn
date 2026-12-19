"""Action classifier: Hafiz's labelling screen for the pack (docs/classifier-plan.md, step C2).

    python -m halfturn.label_actions serve [--port 8768]   # then open http://127.0.0.1:8768
    python -m halfturn.label_actions status                # how many labelled, by label (not by guess)

The page sees only pack.json and items/*.json: no finder guess. Labels go to private/review/actions_labels.json
(git-ignored), one of pass, shot, challenge, run or other per item. Freezing the labels comes at STOP C2.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from halfturn.actions import config
from halfturn.pack_actions import LABELS, out_dir

PAGE = Path(__file__).with_name("label_actions_page.html")


def paths(cfg):
    marks = cfg["paths"]["review_marks"]
    return out_dir(cfg), marks / "actions_labels.json", marks / "actions_labels_frozen.json"


def load_labels(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def clean_label(body: dict) -> dict:
    lab = body.get("label")
    return {"label": lab if lab in LABELS else None, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}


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
        pack, labels, frozen = paths(self.cfg)
        path = self.path.split("?")[0]
        if path == "/":
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/pack":
            return self._send(200, (pack / "pack.json").read_bytes(), "application/json")
        if path == "/api/labels":
            return self._json({"labels": load_labels(labels), "frozen": frozen.exists()})
        m = re.fullmatch(r"/api/item/(A\d{3})", path)
        if m and (pack / "items" / f"{m.group(1)}.json").exists():
            return self._send(200, (pack / "items" / f"{m.group(1)}.json").read_bytes(), "application/json")
        m = re.fullmatch(r"/media/(A\d{3}(?:_wide)?\.mp4)", path)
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
        pack, labels, frozen = paths(self.cfg)
        if frozen.exists():
            return self._json({"ok": False, "error": "labels are frozen"}, 409)
        m = re.fullmatch(r"/api/labels/(A\d{3})", self.path)
        if not m or not (pack / "items" / f"{m.group(1)}.json").exists():
            return self._send(404, b"not found", "text/plain")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        d = load_labels(labels)
        d[m.group(1)] = clean_label(body)
        labels.parent.mkdir(parents=True, exist_ok=True)
        labels.write_text(json.dumps(d, indent=1))
        return self._json({"ok": True})


def serve(port=8768):
    Handler.cfg = config()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Action labelling: http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    srv.serve_forever()


def status():
    cfg = config()
    pack, labels, _ = paths(cfg)
    items = json.loads((pack / "pack.json").read_text())["items"]
    d = load_labels(labels)
    c = Counter(d[i]["label"] for i in items if d.get(i, {}).get("label"))
    print(f"labelled {sum(c.values())} of {len(items)}: " + ", ".join(f"{k} {c.get(k, 0)}" for k in LABELS))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8768)
    sub.add_parser("status")
    a = ap.parse_args(argv)
    serve(a.port) if a.cmd == "serve" else status()


if __name__ == "__main__":
    main()
