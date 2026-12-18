# Player-style chess bot

A small CPU-only supervised move model using public Chess.com games. It learns a probability distribution over **legal moves** using a softmax model with interpretable move, piece, capture, check and game-phase features. It trains only on the named player's moves; no engine or GPU is needed. This is imitation learning, not a promise to reproduce the player's rating, tactics, or personality. In particular it has no lookahead and can blunder badly.

## Easiest option: train with GitHub Actions

1. Push these changes to GitHub. The workflow must be present on the repository's **default branch** before GitHub shows the manual Run workflow button (merge it there first if needed).
2. Open the repository on GitHub → **Actions** → **Train Chess Bot** → **Run workflow**. Leave the username as `Uchihamadara_169`, or enter another public Chess.com username, and click **Run workflow**. No API key is needed.
3. Open the completed run to see the held-out evaluation in its summary. Download **chess-bot-model** from its Artifacts section. It contains `model.json`, `evaluation.txt`, and the separate training and holdout PGNs. Artifacts expire after 30 days. Access to them follows the repository's Actions permissions, so consider the visibility of the public game data before running.
4. To play locally, unzip the artifact, install Python 3.9+ and `pip install -r chess_bot/requirements.txt`, then run `python chess_bot/bot.py play --model PATH/TO/model.json`. Enter moves like `e4` or `Nf3`.

The workflow downloads games from Chess.com's public API, splits them by game, trains on the training set, evaluates on the holdout, and uploads the results. A failed download or too few games fails the run rather than uploading a misleading model. GitHub-hosted runners need to be enabled for the repository. The evaluation is move matching, not a rating estimate.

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
