"""The local app (Phase 6): pick a match, a club and then a player or a clip; read the report; turn any skeleton.

    python -m halfturn.app            # then open http://127.0.0.1:8769

It serves the same page that `python -m halfturn.report build` writes, built from the v1.1 DuckDB when the
app starts, so the app, the report files and the static demo look and work the same. Inside a report the
"Show" picker switches between the whole club, one player and one clip, and every reception's 3D skeleton
can be turned. It listens on 127.0.0.1 only (the numbers come from SoccerNet, research use), uses Python's
own web server (nothing to install) and reads the database read-only.
"""
from __future__ import annotations

import argparse
import html
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import quote, urlparse

HOST = "127.0.0.1"
PORT = 8769
NAV = ('<nav class="appnav" style="background:#0c3b22;padding:7px 16px;font:700 14px/1.3 system-ui,sans-serif">'
       '<a href="/" style="color:#fff8d6;text-decoration:none">← Half-Turn: pick another match or club</a>'
       '</nav><style>@media print{.appnav{display:none}}</style>')


class App:
    def __init__(self):
        from halfturn.report import receptions, skeletons, v11_cfg
        self.cfg = v11_cfg()
        self.r = receptions(self.cfg)
        self.skel = skeletons(self.cfg)
        self.teams = {(int(g), c): None for g in sorted(self.r.game_id.unique()) for c in ("A", "B")}

    def data(self, game: int, club: str) -> dict:
        from halfturn.report import team_data
        if self.teams.get((game, club)) is None:
            self.teams[(game, club)] = team_data(self.r, game, club, self.skel)
        return self.teams[(game, club)]

    def report(self, game: int, club: str) -> str:
        from halfturn.report_page import render
        return with_nav(render(self.data(game, club)))

    def home(self) -> str:
        return home_page([self.data(g, c) for (g, c) in self.teams], lambda g, c: f"/report/{g}/{c}", "local app")


def home_page(teams: list[dict], link, kicker: str, note: str = "") -> str:
    """The list of match/club reports with a picker for one player or one clip (app home and demo index)."""
    from halfturn.report_page import CSS
    rows, opts = [], []
    for d in teams:
        g, c = d["game_id"], d["club"]
        players = [v for v in d["views"] if v["kind"] == "player"]
        ok = sum(not v["q1"]["low"] for v in players)
        url = link(g, c)
        rows.append(f'<tr><td><a href="{url}">Match {g}, club {c}</a></td><td>{html.escape(d["split"])}</td>'
                    f'<td>{d["clips"]}</td><td>{d["q1"]["n"]}</td><td>{len(players)} ({ok} with 8+)</td>'
                    f'<td>{d["q1"]["open"]:.0%}</td></tr>')
        opts.append(f'<optgroup label="Match {g}, club {c}"><option value="{url}">Match {g}, club {c}: whole club</option>' + "".join(
            f'<option value="{url}#{quote(v["key"], safe="")}">{"Player" if v["kind"] == "player" else "Clip"} '
            f'{html.escape(v["label"])}{" (" + str(v["q1"]["n"]) + ")" if v["kind"] == "player" else ""}</option>'
            for v in d["views"] if v["kind"] != "club") + "</optgroup>")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Half-Turn</title><link rel="icon" href="data:,">
<style>{CSS} td a {{ color:var(--ink); font-weight:800; }} .go select {{ max-width:100%; }}</style></head><body><main>
<header class="top"><div class="kicker">Half-Turn · body shape when receiving · {html.escape(kicker)}</div>
<h1>Pick a match and a club</h1>
<div class="sub">SoccerNet GSR clips (30 s each) from {len({d["game_id"] for d in teams})} matches; clubs are A and B because the labels give no names.
Club A is the team on the left of the camera in the first half.</div></header>
<div class="summary"><h2>Go straight to a player or a clip</h2>
<form class="go" onsubmit="location.href=this.go.value;return false"><select name="go" aria-label="report">{''.join(opts)}</select>
<button type="submit" style="font:inherit;font-weight:800;border:2px solid var(--ink);background:var(--you);padding:3px 12px">Open</button></form></div>
<section class="q"><h2><span class="id">All</span>Reports</h2><div class="qsum">Receptions are the finder's candidates with a 3D angle (not confirmed by an analyst).</div>
<table class="nums"><tr><th>report</th><th>split</th><th>clips</th><th>receptions</th><th>players</th><th>open</th></tr>{''.join(rows)}</table></section>
{note}</main></body></html>"""


def with_nav(page: str) -> str:
    return page.replace("<body>", "<body>" + NAV, 1)


def handler(app: App):
    class H(BaseHTTPRequestHandler):
        def send(self, body: str, code: int = 200):
            b = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                return self.send(app.home())
            m = re.fullmatch(r"/report/(\d+)/([AB])", path)
            if m and (int(m.group(1)), m.group(2)) in app.teams:
                return self.send(app.report(int(m.group(1)), m.group(2)))
            self.send('<!DOCTYPE html><meta charset="utf-8"><p>Not found. <a href="/">Back to the list</a></p>', 404)

        def log_message(self, *a):
            pass

    return H


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args(argv)
    print("loading receptions and skeletons ...", flush=True)
    app = App()
    srv = HTTPServer((HOST, a.port), handler(app))
    print(f"Half-Turn app on http://{HOST}:{a.port}/ (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
