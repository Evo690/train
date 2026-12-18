# Chess.com player-style adapter (Stockfish + a small learned policy)

This is a lightweight pipeline to imitate one public Chess.com account. It does not train an engine from scratch: it learns a compact move-preference reranker and uses Stockfish as the open-source chess engine in the command-line UCI bot. The newest games are kept out of training for a chronological held-out evaluation. The learned policy captures broad move/square and move-type preferences; it is not a full position-conditioned neural chess model and cannot guarantee an Elo match.

The workflow defaults to `Uchihamadara_169`. It downloads public archives when run, but no account games are checked into this repository. Only use/retain the PGNs in ways permitted by Chess.com and applicable law. Training metrics are move-prediction metrics, not a claim about the account holder's identity, consent, playing strength, or win rate. See the fair-play note below before using the bot in online games.

## Local setup

Python 3.10+ and Node.js 20+ are recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
python -m pip install -r chess_imitation/requirements.txt
```

Install Stockfish separately from its official distribution or your OS package manager, then make its executable available on `PATH` (or pass its path with `--stockfish`). Stockfish is GPL-licensed; its distribution/licensing terms apply. The Python trainer itself only needs `python-chess`.

## Download and train manually

```bash
python chess_imitation/fetch_games.py Uchihamadara_169
python chess_imitation/train.py \
  --pgn data/uchihamadara_169.pgn \
  --username Uchihamadara_169 \
  --holdout 10
```

The downloader reads Chess.com's public monthly PGN archives and saves `data/uchihamadara_169.pgn`. The training command reserves the 10 newest target-player games as whole games, trains only on earlier games, and writes `chess_imitation/model.json`. It reports train and held-out top-1/top-5 move prediction plus mean reciprocal rank. Change `--holdout` to reserve a larger untouched evaluation set; training fails instead of silently evaluating on training games if there are too few games.

## One GitHub workflow: train, evaluate, upload, publish

`.github/workflows/train-and-publish.yml` is the single workflow for the lifecycle. Run it from **Actions → Train, evaluate, and publish chess bot → Run workflow**. It accepts a username and holdout count, downloads the public games, runs tests, trains and evaluates, uploads the model/report as a 90-day Actions artifact, and publishes the static game to GitHub Pages. It also retrains monthly for the configured account. PGNs are intentionally not uploaded as artifacts.

For Pages deployment, set **Repository Settings → Pages → Build and deployment → Source** to **GitHub Actions** once. The page URL is shown on the workflow's deployment environment after a successful run. The public site includes the learned model and an evaluation summary; do not publish a person's model unless you have determined that this is appropriate.

## Play locally / via UCI

For a GUI UCI engine:

```bash
python chess_imitation/uci_bot.py --stockfish /path/to/stockfish
```

The wrapper blends Stockfish MultiPV candidates with the learned policy. `ImitationWeight` is 0 (Stockfish preference) to 100 (policy preference), default 70. It uses a median rating from target-side PGN headers when a Stockfish build supports that rating; outside the engine's supported range it uses a coarse skill-level estimate. Neither is a reliable Elo calibration. If Stockfish is missing, the UCI wrapper falls back to the learned policy, which is not recommended as a strong player.

The Pages game is static and runs locally in the visitor's browser. It uses the same compact policy features to select among legal moves; it does not run Stockfish WebAssembly. Therefore its playing strength can be much weaker than the UCI wrapper. The held-out metrics estimate whether the policy ranks recorded moves well in unseen games; they do not measure rating or match performance.

## Responsible use

This is an experiment in modeling public game moves. Be considerate when using a model of a real person's play. Do not use the bot as assistance in online games where it would violate site fair-play rules. Follow Chess.com's terms and the applicable license terms for Stockfish and the included chess.js dependency.
