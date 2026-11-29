# TFT Machine Learning (Set 18)

Authors: Innar Raudsepp, Trevor Mae

## Motivation
Teamfight Tactics (TFT) end-game outcomes depend on many interacting factors: board composition, active traits, item distribution, and economy/progression decisions. We want a data-driven view of which factors are associated with better final placement.

## Project goals
1. Analyze how key game-state features differ across placements 1 to 8.
2. Train and compare multi-class models to predict exact final placement from end-game board state features.

## Data source
- File: `tft_matches.json`
- Origin: Riot TFT Match API export
- Granularity used for modeling: one row = one player in one match

## Repository contents
- `tft_matches.json`: raw match data.
- `IDS2026_HW07.ipynb`: CRISP-DM steps 1-2 (project setup, business/data understanding).
- `IDS2026_HW10.ipynb`: CRISP-DM steps 3-6 (data preparation, modeling, evaluation, poster prep).
- `README.md`: project overview and reproducibility instructions.

## Method summary
1. Parse participant-level rows from the raw JSON.
2. Clean data: keep normal 8-player matches, remove duplicates, enforce numeric types.
3. Build features (for example: `avg_unit_tier`, `max_unit_tier`, `total_items`, `active_traits_count`).
4. Split data with `GroupShuffleSplit` by `match_id` to avoid leakage between train and test.
5. Compare baseline against tree-based models (Random Forest, Extra Trees, boosting variants).
6. Report metrics: accuracy, macro-F1, MAE.

## Main result snapshot
- Baseline (majority class): much weaker.
- Best tested model: RandomForest (`n_estimators=200`, `max_depth=8`, `min_samples_leaf=2`, `max_features='sqrt'`).
- Approx. test performance: accuracy 0.331, macro-F1 0.324, MAE 1.141.

## How to reproduce
1. Open `IDS2026_HW10.ipynb` in VS Code/Jupyter.
2. Select a Python kernel with required packages (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`).
3. Run all cells from top to bottom.
4. Verify that the printed metric table matches the reported model comparison.

## Limitations
- Results are patch/context dependent and may not generalize to future patches.
- Leakage-prone fields must remain excluded (for example `last_round`, `time_eliminated`, `gold_left`, `win`).