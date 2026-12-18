# Player-style chess bot

A small supervised move model using public Chess.com games. It learns a probability distribution over **legal moves** using a softmax model with interpretable move, piece, capture, check and game-phase features. The original trainer is CPU-only; an optional batched PyTorch trainer accelerates training and benchmarks CPU/CUDA. This is imitation learning, not a promise to reproduce the player's rating, tactics, or personality. In particular it has no lookahead and can blunder badly.

## Easiest option: train in Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Evo690/train/blob/arena/04d0e538-train/chess_bot/Colab_Train.ipynb)

Open [`Colab_Train.ipynb`](Colab_Train.ipynb), choose **Runtime → Change runtime type → GPU** if a GPU is available, then run the cells from top to bottom. Edit the username/holdout/epoch settings in the notebook if needed. The fast trainer benchmarks CPU, CUDA, and an available PyTorch/XLA TPU for the actual batch shape and picks the quicker one; an accelerator is not automatically assumed to be faster for this small model. It keeps the same model format as `bot.py`, evaluates only on the reserved game split, and downloads a zip containing the model plus evaluation report to your computer. Game PGNs remain in the temporary Colab session.

The fast trainer needs PyTorch and NumPy (already present in most Colab runtimes); locally install them with `pip install -r chess_bot/requirements-fast.txt`. To force a device use `--device cpu`, `--device cuda`, or (in a configured Colab TPU runtime with `torch_xla`) `--device xla`; `--device auto` is the default. XLA support is optional and skipped when unavailable, and small batches may still run fastest on CPU.

## Train, evaluate, upload and publish with GitHub Actions

PR #1 added the canonical `chess_bot` pipeline and is merged into `main`. This branch updates its existing workflow rather than creating a second chess-training workflow.

1. Merge this PR into the repository's **default branch**. GitHub only offers manual workflow dispatch from the default branch.
2. If needed, set **Settings → Pages → Build and deployment → Source** to **GitHub Actions** once.
3. Open **Actions → Train Chess Bot and Publish Play Page → Run workflow**. Leave the account as `Uchihamadara_169` or enter another public username; the holdout fraction defaults to 20% of complete games.
4. The run evaluates on the separate holdout, uploads model/evaluation/game-split artifacts, and deploys the browser play page. After a successful run, GitHub shows the Pages URL in the workflow's `github-pages` environment. The workflow also retrains monthly.

Artifacts expire after 30 days and contain the train/holdout PGNs, so check repository visibility and data-handling requirements. A failed download or too-small dataset fails the workflow rather than publishing a misleading result. Evaluation is move matching, not a rating estimate.

## Train locally instead

Requires Python 3.9+ and an internet connection to the public Chess.com API for downloading. In the repository root:

```sh
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r chess_bot/requirements.txt
python chess_bot/bot.py download
python chess_bot/bot.py prepare
python chess_bot/bot.py train
python chess_bot/bot.py evaluate
python chess_bot/bot.py play --human white
```

The default account is `Uchihamadara_169`. To use another public account, supply the same `--username NAME` to **download**, **prepare**, and **train**. Use `--help` on each subcommand for options. If downloading is unavailable, place a standard PGN export at `chess_data/games.pgn` and start at `prepare`. Chess.com must be reachable from the machine running `download`.

Preparation discards malformed, duplicate, non-standard, empty and unrelated games, shuffles complete games with seed 42, and reserves 20% (at least one game) for `chess_data/split/holdout.pgn`. Training reads only `train.pgn`. The same exact starting position and move sequence is deduplicated before splitting; similar openings and transpositions can still occur in both sets. Rerunning prepare overwrites both split files. Keep the holdout untouched while tuning; use a separate validation split for extensive tuning. Small datasets make the metrics unreliable.

Evaluation reports top-1/top-3 held-out player-move matching, cross-entropy and a uniform-random top-1 baseline. It is **not** an Elo estimate. To assess strength, play many games against opponents with known ratings and report uncertainty. Training uses online updates, so the printed training loss is measured while weights change, not a final train-set score.

In play mode enter SAN (`Nf3`, `e4`, `O-O`) or UCI (`e2e4`), or `quit`. The bot samples moves; `--temperature` controls randomness (lower is more deterministic, higher more random), not calibrated rating. `--seed` makes sampling repeatable. Output and downloaded games live under ignored `chess_data/`; they are not committed. Public game data is obtained from Chess.com's public API; respect its usage policies and the player's privacy.

Run tests with `python -m unittest discover -s tests -v` after installation.
