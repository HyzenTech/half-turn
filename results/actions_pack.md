# Action classifier: the labelling pack (step C1)

Built 2026-12-19 by `python -m halfturn.pack_actions` with the rules pre-registered in configs/base.yaml
(actions.pack, seed 6) before any labelling or pose run. The pack (440 items, 266 MB of broadcast clips) is in
~/workspace/data/half-turn/actions_pack/, outside git, never published.

Every shot guess is in (95), plus 115 each of the pass, challenge and run guesses, drawn round-robin over the
9 matches. Items are shown in one shuffled order with classes mixed. **The finder's guess is only in key.json,
which the page never gets** (tests/test_actions.py checks the page and the built items).

| finder guess | train | validation | test | all |
|---|---:|---:|---:|---:|
| shot | 36 | 34 | 25 | 95 |
| challenge | 38 | 39 | 38 | 115 |
| pass | 38 | 39 | 38 | 115 |
| run | 38 | 39 | 38 | 115 |
| all | 150 | 151 | 139 | 440 |

Per match: pass, challenge and run 12 or 13 each in every match; shot 7 to 14.

Of the 95 shot guesses, 55 come only from the clip's timing (a pass guess in a shot clip's middle seconds), so
many will be labelled pass or other. The shot class's real size is known only after labelling; the plan expected
about 50 at most.

Per item: a close and a wide clip from 0.5 s before the window to 0.5 s after it (65 frames, 2.6 s); the ring is
thick and the top bar says WINDOW for the 1.6 s window. Labels: pass, shot, challenge, run, other.

    python -m halfturn.label_actions serve     # http://127.0.0.1:8768 ; labels save as you go (private/review/)
    python -m halfturn.label_actions status    # counts by label
