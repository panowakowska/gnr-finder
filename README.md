# GNR Finder

Stitches SEM tile maps of a chip and finds **graphene nanoribbons (GNRs)** that grew inside hBN flakes, by comparing a map taken *after* growth with one taken *before*. A desktop viewer (Rust) shows both maps, blinks between them and lets you review each candidate line as GNR / not GNR; a small ML model learns from those decisions and ranks new candidates.

## Layout

| Path | What it is |
|---|---|
| `sem_stitcher_gui/stitch_sem.py` | Stitches one map from its tiles (default 26 x 39 tiles), placing tiles via the AA...ZZ marker lattice; writes `_gnr_finder_map/` next to the tiles (mosaic.tif, map_info.json, tile_positions.csv, tile_gains.csv ...). |
| `sem_stitcher_gui/even_brightness.py` | Flat-field / even-brightness correction of a stitched map. |
| `sem_stitcher_gui/gnr_compare.py` | Aligns the after map to the before map, detects NEW thin bright lines inside flakes, writes candidates.csv, alignment.csv, before_aligned.tif, crops. |
| `sem_stitcher_gui/gnr_ml.py` | Measures features of every candidate, trains / applies the GNR model (numpy logistic regression with sign-constrained weights). |
| `sem_stitcher_gui/gnr_manual.py` | Manually added / corrected lines. |
| `sem_stitcher_gui/gnr_model.json` | Current trained model; `model_history/` holds earlier ones and `history.csv`. |
| `sem_stitcher_gui/training_sets/` | Extra training sets (e.g. colleagues' reviews) always included in training. |
| `sem_stitcher_gui/sem_gui/` | Source of the GNR Finder program (Rust, eframe/egui). |
| `sem_stitcher_gui/*.bat`, `make_distribution.ps1` | Windows helpers: build, train, restore a model, make a zip for colleagues. |
| `sem_stitcher_gui/README.txt` | Detailed user guide and change log (`README colleagues.txt` = guide shipped to colleagues). |
| `result/compare/` | Reviewed comparison of **chip 50** (review.csv = your G / X decisions, candidates, ML features, training set). |
| `result_even_brightness/compare/` | Reviewed comparison of **Ch84** (same files, plus manual_lines.csv, pair_fixes.csv, review_backups/). |

Map images (`*.tif`, `mosaic.tif.view` caches, crops) are **not** in git: they are 1 GB+ per map. A Ch84 before/after test set lives in the project's shared files under `test-data/Ch84/` (see its README; rebuild with `assemble.sh`).

## Requirements

- Python 3.10+ with `numpy`, `scipy`, `opencv-python`, `tifffile`
- Rust (stable) to build the viewer; Windows is the main target

## Typical use

```bash
# 1. Stitch each map (once; result is saved in <tiles>/_gnr_finder_map)
python sem_stitcher_gui/stitch_sem.py <before_tiles_folder>
python sem_stitcher_gui/stitch_sem.py <after_tiles_folder>

# 2. Compare and find new lines
python sem_stitcher_gui/gnr_compare.py --before <before_tiles>/_gnr_finder_map \
    --after <after_tiles>/_gnr_finder_map --out <results>/compare
#    --reuse-alignment  re-runs only detection / rendering

# 3. Train the model on reviewed results folders, score candidates
python sem_stitcher_gui/gnr_ml.py --help
```

Build the viewer: `cd sem_stitcher_gui/sem_gui && cargo build --release` (or double-click `Build GNR Finder.bat`), then run `target/release/sem_stitch_gui.exe`. In the viewer: G = GNR, X = not GNR, U = unsure, Space / B = switch / blink before and after, W A S D move, Q / E zoom.

## Model status (9 Dec 2026)

8-fold CV on both chips (30 GNR / ~1170 not): AUC chip 50 0.97, Ch84 0.76. Paths inside `compare_info.json` point to the original Windows folders; pass `--before / --after / --out` explicitly elsewhere.
