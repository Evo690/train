# Independent player-style chess pipeline

This folder contains the independent player-style pipeline. Its lightweight linear ranker remains available as a browser-friendly baseline; the recommended Colab path fine-tunes the open-source Maia2 move-policy network using Maia4All. It downloads public Chess.com games, selects settings on validation games, reports a separate newest-game holdout, then refits on all games. The original Stockfish-backed UCI wrapper is still a separate option.

## Lightweight browser baseline

The following describes `train.py`, retained as a browser-friendly fallback; it is not the Maia personalization route.

- Parses standard-chess PGNs, keeps only games containing the requested account, and removes exact duplicate games.
- Sorts the games chronologically and reserves the newest `N` whole games (10 by default) for final evaluation. Up to the three games immediately before the final holdout are used for validation/early stopping; neither validation nor final-holdout moves update the weights.
- For each target-player decision, extracts legal moves and 926 action features, including piece-conditioned source/destination squares. Training compares the recorded move against up to eight sampled legal alternatives with a pairwise logistic objective. This is a small reranker, not a new chess engine.
- Searches five learning-rate/L2 settings on validation games, uses early stopping, and selects the lowest validation log loss; the newest final holdout is not used for tuning.
- Trains by batched NumPy on CPU, or uses PyTorch to benchmark available CUDA/XLA devices against CPU and selects the fastest measured backend. `--max-pairs` caps memory use at 100,000 training pairs by default.
- Evaluates train and held-out move prediction (top-1/top-3, reciprocal rank and log loss), writes a numeric model plus JSON report, and includes a median target-side PGN rating as a Stockfish strength hint when available.

Move-prediction metrics are **not Elo or match-strength estimates**. The learned policy has no search/lookahead and is intended to adjust a base engine's choices, not replace one.

## Personalize Maia in Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Evo690/train/blob/arena/04d0e538-train/chess_imitation/Colab_Train.ipynb)

Open `Colab_Train.ipynb` and run the cells top-to-bottom. The default `full_policy` mode fetches the account's public PGNs and Maia4All checkpoints, then fine-tunes the whole Maia move-policy path (CNN, transformer, output projection, and player embedding) with discriminative low learning rates, frozen BatchNorm statistics, weight decay, and validation early stopping. It searches 15 full-policy configurations, spanning player-embedding learning rates 0.001/0.003/0.01, anchor weights 0/0.001/0.01/0.05, and additional policy-head/backbone rates, with up to 600 updates per trial. The actual searched values and every trial result are recorded in `evaluation.json`. It reports baseline-vs-personalized scores on newest held-out games immediately in the training cell. After scoring, it refits the final model on **all** account games. Set `SCOPE` to `policy_head`, `embedding`, or `auto` to run lighter alternatives or compare scopes.

Auto device selection benchmarks available CPU, CUDA GPU, and PyTorch/XLA TPU adaptation steps and chooses the fastest measured option. CPU/CUDA adaptation is implemented; PyTorch/XLA TPU adaptation is experimental and only attempted when XLA is already present. The notebook downloads a ZIP containing `maia_personal.pt` (final refit on all games), `maia_personal_eval.pt` (the pre-refit checkpoint used for holdout scoring), `evaluation.json`, and the Maia4All `enrichment.pt` needed for local inference. Holdout metrics apply to `maia_personal_eval.pt`, not the final all-games model. The model files contain adapted Maia policy parameters and still require Maia4All code and the enrichment checkpoint. The notebook pins Maia4All source commit `c20dd04125068394ca03f44b4132ddbe7837a5e3`. The PGN stays in the Colab VM.

If public cloning is unavailable because the repository has not yet been made public, upload a ZIP of this branch when prompted. The model checkpoints are fetched from Maia4All's public Hugging Face dataset. See [Maia4All](https://github.com/CSSLab/maia4all) and its [license](https://github.com/CSSLab/maia4all/blob/main/LICENSE).

The previous lightweight baseline can still be run separately with `python chess_imitation/train.py --help`; its browser policy is not the Maia model.

## Play the personalized Maia model

Extract the Colab ZIP. In an environment with PyTorch installed, install Maia4All at the same commit used by the notebook and its small dependencies:

```bash
git clone https://github.com/CSSLab/maia4all.git
git -C maia4all checkout c20dd04125068394ca03f44b4132ddbe7837a5e3
python -m pip install -e maia4all --no-deps
python -m pip install python-chess einops pyarrow
```

Then expose the UCI wrapper to a chess GUI:

```bash
python chess_imitation/maia_uci.py \
  --model maia_personal.pt \
  --checkpoint-dir checkpoints \
  --device auto
```

The archive contains `checkpoints/enrichment.pt`; Maia4All and PyTorch must be installed in the environment. This is Maia's human-move policy without search, so it imitates rather than maximizes playing strength. The static browser policy remains the separate lightweight baseline.

## Run the lightweight baseline manually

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
