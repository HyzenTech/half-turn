"""Static demo for the site (Phase 6): every match/club report as a self-contained page, plus an index.

    python -m halfturn.demo            # -> build/demo/ (git-ignored; copied to the portfolio site at STOP 6)

The pages are the reports the app serves, with a demo bar on top and a credit note at the foot of the index.
They show numbers, pitch arrows and 3D skeletons only: no video frames, no outside requests (fonts, scripts
and pitches are all inline). All 12 match/club reports are included, so nothing is picked by hand.
"""
from __future__ import annotations

import argparse
import hashlib

from halfturn.report import REPO, build_all, v11_cfg

OUT = REPO / "build" / "demo"
NAV = ('<nav class="demonav" style="background:#0c3b22;padding:7px 16px;font:700 14px/1.3 system-ui,sans-serif">'
       '<a href="index.html" style="color:#fff8d6;text-decoration:none">← Half-Turn demo: all reports</a>'
       '</nav><style>@media print{.demonav{display:none}}</style>')
CREDIT = ('<footer><h2>About this demo</h2><p>Half-Turn v1 measures a player\'s body shape when receiving from broadcast '
          'video: open, half-turned or closed to the goal he attacks. Each report covers one club in one match of the '
          'SoccerNet Game State Reconstruction set (30-second clips around events, not whole matches). Pick a player or a '
          'clip inside a report; every reception has a 3D skeleton you can turn.</p>'
          '<p class="note">Data: SoccerNet Game State Reconstruction, Somers et al., CVPRW 2024 (Hugging Face lists '
          'GPL-3.0; SoccerNet\'s FAQ says research use only, not commercial). Only numbers, pitch arrows and estimated '
          'skeletons are shown; the broadcast video and its frames are not. Pose: RTMPose and VideoPose3D (MMPose, Apache 2.0).</p></footer>')


def page_name(d: dict) -> str:
    return f"match{d['game_id']}_club{d['club']}.html"


def build(out=OUT) -> dict[str, str]:
    from halfturn.app import home_page
    from halfturn.report_page import render
    teams = build_all(v11_cfg())
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.html"):
        f.unlink()
    pages = {page_name(d): render(d).replace("<body>", "<body>" + NAV, 1) for d in teams}
    pages["index.html"] = home_page(teams, lambda g, c: f"match{g}_club{c}.html", "demo", CREDIT)
    for name, html in pages.items():
        (out / name).write_text(html, encoding="utf-8")
    return {n: hashlib.sha256(h.encode()).hexdigest()[:12] for n, h in sorted(pages.items())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.parse_args(argv)
    sums = build()
    size = sum((OUT / n).stat().st_size for n in sums)
    print(f"wrote {len(sums)} pages to {OUT} ({size / 1e6:.2f} MB)")
    for n, h in sums.items():
        print(f"  {n}  {h}")


if __name__ == "__main__":
    main()
