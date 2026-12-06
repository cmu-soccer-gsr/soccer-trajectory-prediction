# Dashboard

One page for the whole project: the broadcast video with three layers, and a tab for each analysis board.

```bash
cd dashboard
python3 -m http.server 8000
# open http://localhost:8000
```

`python -m http.server` cannot seek in video (no HTTP range requests), so the scrubber only works from the start. For seeking use a range-capable server, for example `npx http-server -p 8000`.

## Broadcast view (default)

15-second excerpts of three SoccerNet GSR validation clips: SNGS-021 (kick-off, 0 to 15 s), SNGS-047 (goal, 12 to 27 s) and SNGS-090 (shot on target, 4 to 19 s). Each layer can be turned on and off over the video.

| Layer | What it shows | Source |
|---|---|---|
| **Who** | Tracker boxes, teams, track IDs and jersey numbers, with a switch between the MMOCR baseline and the Koshkina and Elder reader. Numbers are green when they match the label, red when wrong, "?" when a labeled number was not read. Red "GK ✗" / "Ref ✗" mark role errors. | Baseline GSR tracker state (`baseline-valid-slim.pklz`), Koshkina `final_results.json` |
| **Where** | Pitch map with the camera's view. Players off camera are filled by the GRU trained on measured pipeline noise when they come back into view later (offline, uses both sides of the gap), or carried forward from where they were last seen when they do not. | `results/pipeline_eval/gru_pn/gru_pn.pt` |
| **What next** | Ball carrier, pass options with the chance each teammate receives the next pass, and pass / loss / shot probabilities. | `results/possession_model.pt`, run at 10 Hz on the clip's labeled positions |

On camera, positions are the SoccerNet pitch labels.

### Kit-colour role fix

The baseline detector calls players in a yellow kit "referee" (SNGS-047: about 6 "referees" per frame). The **+ kit-colour fix** switch applies a simple post-processing step: if a clip has more than 2 "referees" per frame, the referee tracks are split into two groups by shirt colour, and the larger group becomes players of the team with fewer detected players. On the full 30 s of SNGS-047 this turns 20 tracks back into players and cuts role errors from 5,820 to 1,317 detections. It does not change SNGS-021 or SNGS-090. It is not part of any reported GS-HOTA number.

## Tabs

| Tab | Folder | README |
|---|---|---|
| Who: jersey analysis | `jersey/` | [jersey/README.md](jersey/README.md) |
| Where: position analysis | `where/` | [where/README.md](where/README.md) |
| What next: live board | `live/` | [live/README.md](live/README.md) |
| Clip explorer | `explorer/` | [explorer/README.md](explorer/README.md) |

Each board also works on its own (serve its folder).

## Rebuilding a broadcast clip

```bash
ffmpeg -framerate 25 -i data/SNGS-047/img1/%06d.jpg -vf scale=960:540 -c:v libx264 -crf 27 -g 5 \
    -pix_fmt yuv420p -movflags +faststart -an data/SNGS-047/broadcast.mp4
python dashboard/tools/build_clip.py --clip-dir data/SNGS-047 --state baseline-valid-slim.pklz \
    --koshkina "koshkina_58/*/final_results.json"
python dashboard/tools/kit_colour.py --img-dir data/SNGS-047/img1 --who dashboard/clips/047/who.json --out kit_047.json
python dashboard/tools/role_fix.py --who dashboard/clips/047/who.json --clip dashboard/clips/047/clip.json --kit kit_047.json
```

build_clip.py works on the full 30 s clip; the site shows 15 s excerpts (cut with `trim=start_frame=...:end_frame=...` in ffmpeg and the same frame range in every JSON). Then add the clip to `CLIPS` and to the clip buttons in `index.html`. SNGS-021 keeps its files in `explorer/`, `live/`, `who.json` and `where_gru.json`.

## Video

The three broadcast excerpts (`*.mp4`, 15 s each) and the player crops in `jersey/crops.jpg` are from SoccerNet (SoccerNet-GSR validation set, Somers et al., CVPRW 2024) and are shown for research demonstration. They are tracked as exceptions in `.gitignore`.
