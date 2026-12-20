# Vendored base annotator

Verbatim copies of the MyGardenBird Stage 4 Qt annotator ("BirdClip Picker"):

| File | Source |
|---|---|
| `Stage4_annotate_qt.py` | `~/Dropbox/Conda/MyGardenBird/pipeline/Stage4_annotate_qt.py` |
| `stage4_core.py` | `~/Dropbox/Conda/MyGardenBird/pipeline/stage4_core.py` |
| `stage4_queue.py` | `~/Dropbox/Conda/MyGardenBird/pipeline/stage4_queue.py` |

Source commit: `c15d224` (last commit touching these files; repo HEAD `7fa5042` at copy time, 2026-12-19).

Licence: MIT (MyGardenBird), copied unchanged in `LICENSE-MyGardenBird`; keep it with these files.

Do not edit these files. The MyBAD variant (`../StageA_pair_annotate_qt.py`) subclasses
them, so MyBAD annotation stays reproducible however the MyGardenBird tool evolves.
To take an upstream fix, re-copy all three files and update the commit hash above.
