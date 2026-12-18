# Independent player-style chess pipeline

This folder is a second, standalone implementation; it does not import or use the existing `chess_bot/` code. It downloads one player's public Chess.com games, trains a compact move-preference ranker, evaluates on the newest held-out games, and supplies a Stockfish-backed UCI wrapper plus the browser play policy.

## What training does

- Parses standard-chess PGNs, keeps only games containing the requested account, and removes exact duplicate games.
- Sorts the games chronologically and reserves the newest `N` whole games (10 by default) for final evaluation. Up to the three games immediately before the final holdout are used for validation/early stopping; neither validation nor final-holdout moves update the weights.
- For each target-player decision, extracts legal moves and 926 action features, including piece-conditioned source/destination squares. Training compares the recorded move against up to eight sampled legal alternatives with a pairwise logistic objective. This is a small reranker, not a new chess engine.
- Searches five learning-rate/L2 settings on validation games, uses early stopping, and selects the lowest validation log loss; the newest final holdout is not used for tuning.
- Trains by batched NumPy on CPU, or uses PyTorch to benchmark available CUDA/XLA devices against CPU and selects the fastest measured backend. `--max-pairs` caps memory use at 100,000 training pairs by default.
- Evaluates train and held-out move prediction (top-1/top-3, reciprocal rank and log loss), writes a numeric model plus JSON report, and includes a median target-side PGN rating as a Stockfish strength hint when available.

Move-prediction metrics are **not Elo or match-strength estimates**. The learned policy has no search/lookahead and is intended to adjust a base engine's choices, not replace one.

## Start training in Colab

For a quick run after opening this repository's `chess_imitation/Colab_Train.ipynb`, the core Colab cell is:

```python
!python chess_imitation/fetch_games.py Uchihamadara_169
!python chess_imitation/train.py --pgn data/uchihamadara_169.pgn --username Uchihamadara_169 --holdout-games 10 --validation-games 3 --device auto --max-pairs 100000
from google.colab import files
files.download('chess_imitation/model.json')
files.download('chess_imitation/evaluation.json')
```

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Evo690/train/blob/arena/04d0e538-train/chess_imitation/Colab_Train.ipynb)

1. Open the notebook and run its cells top-to-bottom. Set a GPU runtime if available; set a TPU runtime only if PyTorch/XLA is installed. Auto mode benchmarks available devices and can still choose CPU.
2. The notebook downloads public games, uses a whole-game chronological holdout, trains, evaluates, and downloads a ZIP containing `model.json` and `evaluation.json`.
3. The PGNs stay in the temporary Colab VM. If repo cloning is blocked because this repo is private, download the current branch ZIP from GitHub while signed in and upload it when prompted by the notebook.

Colab typically already has PyTorch. For a local accelerator install use `pip install -r chess_imitation/requirements-accelerator.txt`; CPU-only training needs `pip install -r chess_imitation/requirements.txt`.

## Run manually

```bash
python -m pip install -r chess_imitation/requirements.txt
python chess_imitation/fetch_games.py Uchihamadara_169
python chess_imitation/train.py \
  --pgn data/uchihamadara_169.pgn \
  --username Uchihamadara_169 \
  --holdout-games 10 \
  --validation-games 3 \
  --device auto
```

`--device` accepts `auto`, `cpu`, `cuda`, and `xla`. CPU uses NumPy and does not require PyTorch. CUDA and XLA are optional and only used when their PyTorch runtimes are available. Tune `--epochs`, `--batch-size`, `--negative-moves`, `--max-pairs`, `--seed`, or output paths with `--help`.

## Play

Install a Stockfish executable separately; it is open-source GPL software and is not bundled here. Then launch this as a UCI engine in a chess GUI:

```bash
python chess_imitation/uci_bot.py --model chess_imitation/model.json --stockfish /path/to/stockfish
```

The UCI wrapper limits Stockfish to the historical target rating where supported, asks it for several candidate moves, and reranks those candidates using the learned preferences. `ImitationWeight` controls the blend. The static GitHub Pages game uses the learned policy alone in the browser; it does not ship Stockfish WebAssembly, so it can play weaker moves than the UCI wrapper.

## GitHub workflow and data

The independent workflow `.github/workflows/chess-imitation.yml` runs manually or monthly: fetch → chronological holdout → train/evaluate → artifact upload → Pages deployment. It uploads the model and evaluation report, not raw PGNs. Enable **Settings → Pages → Build and deployment → Source: GitHub Actions** once, then run **Train Player-Style Bot and Publish Page** after this PR is merged.

Use public game data responsibly, observe Chess.com's terms, and do not use the bot as online assistance where it is prohibited.
