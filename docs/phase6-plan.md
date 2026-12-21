# Half-Turn Phase 6 plan: app, write-up, release

Status: started 2026-12-21. Hafiz closed STOP 4 with no changes ("The reports are good enough as they are")
and skipped Phase 5 ("Skip Phase 5 and go to Phase 6 (local app, write-up, release); own-video mode ships
later"). Steps 6.1 to 6.4 done the same day. STOP 6a answered: check 5 on the RTX 4050, own-video mode named v1.2, MIT. 6.5 (check 5: PASS, 30 s) and 6.6 (portfolio branch half-turn-draft) done. STOP 6 closed with Hafiz's "Publish it": **released 2026-12-21** at github.com/HyzenTech/half-turn and hyzentech.github.io/work/half-turn/ (story evidence pinned to 473b4f7). Own-video mode is v1.2. Nothing is pushed or made public without his yes, and every Kaggle run is asked for first.

From the plan Doc (Phase 6): a local app (pick clip and player, see the report, turn any skeleton); a static
demo for the site with 3D skeletons and pitch arrows but no video frames; a README that opens on the coach's
problem and the checks, with a v1 label and the limits as a disclaimer; site drafts on a portfolio branch.
Code licence default MIT; shipped data derived from SoccerNet keeps its own licence note. Built in
Opposition Scout's shape (its Phase 6: stdlib app, self-contained demo pages, public file list).

## Steps

| Step | What | Where | Then |
|---|---|---|---|
| 6.1 | Report gets a view picker: whole club, one player or one clip. Every view's numbers are computed in Python and embedded; the page only switches between them | laptop | commit |
| 6.2 | Local app `python -m halfturn.app` (stdlib http.server, 127.0.0.1:8769): pick match and club, report built from the DuckDB on request | laptop | commit |
| 6.3 | Static demo `python -m halfturn.demo` -> build/demo/: report pages with a credit line and a data note, no frames, no outside requests | laptop | commit |
| 6.4 | README rewritten (coach's problem, checks, run it, how it works, limits as a disclaimer, credit, licence), results/final.md, LICENSE (MIT) | laptop | commit; **STOP 6a** |
| 6.5 | Check 5 (speed), on the laptop RTX 4050 (Hafiz's pick at STOP 6a), run once | laptop | commit (bb6ac07: PASS, 30 s) |
| 6.6 | Site drafts on a local portfolio branch: work page, story page, demo; newest first | laptop | commit; **STOP 6**: public file list and site preview |

STOP 6a is added because check 5 needs a decision before it runs: the plan measures it on the RTX 4050, but
the laptop's pose env is CPU only and no SoccerNet video is on the laptop. Running it there means installing
a CUDA build of torch and fetching one 30 s clip; the other ways are a Kaggle T4 run (needs his OK) or
reporting it as not measured.
