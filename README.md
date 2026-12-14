# Square One — Task 1: Chess Player Elo Rating Prediction

- **Name:** Abhigyan Soni
- **Roll Number:** 260102004

## Repository Structure
- `task1/solution.ipynb` — Complete EDA, data cleaning, feature engineering, 5-fold CV, and 3-model ensemble.
- `task1/submission.csv` — Final verified predictions (14,732 rows across 7,366 test games).
- `task1/requirements.txt` — Pinned Python package versions.

## Results Summary
- **Constant Baseline (Median Elo) MAE:** `246.90`
- **Final 3-Model Ensemble 5-Fold OOF MAE:** `152.30` (`-94.60` MAE / `38.3%` error reduction)
- **Kaggle Public Leaderboard MAE:** `148.13710`

## Approach Summary
1. **EDA & Data Cleaning:** Coalesced 1,500 duplicate `game_id` rows, stripped `?` from provisional ratings, dropped 713 corrupted sentinel Elo outliers (`-1, 0, 100, 9999`) to yield 141,921 clean training games, standardized `result` and `time_control`, recomputed `ply` and `num_moves` from `moves_uci`, and recovered missing checkmate results via ply-parity (`99.73%` verified consistency).
2. **Validation & Target Decomposition:** Exploited tight opponent rating coupling (`r = 0.9933`, `|white_elo - black_elo| <= 100`) by modeling `avg_elo` and `elo_diff` separately on a fixed 5-fold Stratified CV (`SEED = 42`).
3. **Feature Engineering (222 Final Features):**
   - Full 64-square board replay extracting material trajectories, castling, opening development, captures/checks/recaptures, piece movement ratios, spatial geometry, and 2-ply/4-ply uncompensated blunders.
   - Leak-free opening theory depth (`book_depth`), smoothed out-of-fold opening target encodings (`2–12` ply), and multi-view case-sensitive TF-IDF + Ridge sequence models (`open_san`, `phase_san`, `full_uci`, `full_san`).
   - Middlegame/Endgame Piece-Square Table (PST) evaluations, pawn structure snapshots, king safety shields, and resignation stubbornness features.
4. **Model Diversity & Ensembling:** Blended **XGBoost** (`152.69` MAE, L1 loss), **LightGBM** (`153.06` MAE, L1 loss), and **Scikit-Learn `MLPRegressor`** (`156.55` MAE) via leak-free nested 5-fold grid search (`0.51 XGBoost / 0.34 LightGBM / 0.15 MLP`), achieving **152.30 Combined OOF MAE**.
