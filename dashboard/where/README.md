# Where Board

Where each player is, on one page: how far the GSR pipeline's pitch positions are from the labels, and how well short gaps in a track can be filled.

- **Gap-filling error as the context gets noisier**: mean test error of each imputer under i.i.d. noise (σ = 0.25 m) and the measured pipeline noise at ×0.5, ×1 and ×1.5.
- **What the pipeline's position error is made of**: calibration failures (24% of frames), the variance split on the other frames (camera shift / per track / per player) and how short the pipeline's own track gaps are.
- **One gap, filled**: four real tracks from SNGS-021 with the middle 1 s hidden, filled by linear, cubic P-spline, Kalman and the BiGRU, with clean or noisy context.
- **Error by gap length**: every method and noise condition, with 95% intervals and the track error (offset removed).
- **The pipeline, measured**: headline figures, calibration failures per clip, and error from the near to the far touchline.

Everything comes from files that are already committed:

```bash
python scripts/export_where_board.py --root . --out dashboard/where
cd dashboard/where && python -m http.server 8000
# open http://localhost:8000
```

| Input | Made by |
|---|---|
| `results/pipeline_eval/metrics_test_all.csv` | `scripts/summarize_pipeline_eval.py` |
| `results/pipeline_noise/noise.json` | `scripts/measure_pipeline_noise.py` |
| `dashboard/explorer/impute.json`, `dashboard/explorer/clip.json` | `scripts/export_explorer_data.py` |

Protocol and full tables: [docs/imputation.md](../../docs/imputation.md).
