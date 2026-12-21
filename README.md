# IITG.ai Square One — Task 1: Chess Elo Prediction

- **Candidate Name:** Rishabh Kasaudhan
- **Roll Number:** 260102246
- **GitHub:** rishabhkkp
- **Scope:** Task 1 (Chess Player Rating / Elo Prediction)

## Approach Overview

The pipeline predicts both `white_elo` and `black_elo` for 7,366 test games (14,732 total predictions) evaluated on Mean Absolute Error (MAE).

1. **Data Audit & Cleaning (`144,134` raw → `141,921` clean training games)**
   - Normalized multi-source `result` strings and `time_control` formats while preserving time increments (`has_increment`).
   - Stripped embedded move numbers from `moves_san` and deterministically computed `plies` and `num_moves = (plies + 1) // 2` from `moves_uci`.
   - Reconstructed missing checkmate outcomes (`#`) using ply parity (odd ply → White win `1-0`, even ply → Black win `0-1`).
   - Sanitized provisional ratings (stripping trailing `?` while retaining provisional flags), removed impossible Elo outliers (`< 500` or `> 3000`), and deduplicated conflicting `game_id` rows by keeping the most complete record.

2. **Key EDA Findings**
   - White and Black Elo ratings are nearly symmetric per match (`r = 0.9933`).
   - Mean White Elo rises with game length: `1268.6` (16–25 moves), `1298.0` (26–35), `1315.8` (36–50), `1326.6` (51–70), and `1327.2` (71–149).
   - Early castling within 12 White moves averages `1367.8` vs. `1245.8` (`+122.0` Elo); early Queen moves within 6 White moves average `1240.9` vs. `1321.5` (`-80.6` Elo).
   - Draws (`1/2-1/2`) average `1259.6–1264.4` Elo vs. `1301.0–1309.0` for decisive games and `1325.0–1345.6` for remaining non-checkmate `unknown` endings.

3. **Feature Engineering & Validation (71 Features)**
   - **61 chess domain features:** Separate White/Black captures, pawn captures, checks, promotions, piece-movement counts/rates, castling (kingside, queenside, early), early Queen moves, disambiguated moves, opening/middlegame/endgame phase stats, unique UCI destination squares, and center control.
   - **10 leak-free sequence features:** 5-fold out-of-fold `TfidfVectorizer` (`lowercase=False`, `token_pattern=r"\S+"`, `sublinear_tf=True`) + `Ridge(alpha=3.0)` predictions across 4 views (`full`, `open`, `wsan`, `bsan`), plus White/Black averages.
   - **Model:** 5-fold `LightGBM` (`objective="regression_l1"`, `random_state=42`, early stopping = 75, predictions clipped to `[800, 1800]`).

## Results

| Model | Validation MAE | Public Leaderboard MAE |
| :--- | :---: | :---: |
| Quick Baseline LightGBM | `221.57` | — |
| 5-Fold LightGBM + Domain & OOF Sequence Features | **`160.59`** | **`160.89871`** (Rank #17, Dec 21, 2026) |

Fold MAEs: `161.57`, `159.43`, `161.07`, `160.32`, `160.54`.

## Repository Structure

```text
task1/
├── submission.csv      # 14,732 predictions (id, elo; 0 NaN/inf; exact sample order)
├── solution.ipynb      # Complete EDA, cleaning, feature engineering, CV, and training
└── requirements.txt    # Pinned library versions
