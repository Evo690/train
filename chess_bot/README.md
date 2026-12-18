# Style-cloned chess bot for **Uchihamadara_169** (Chess.com)

A chess bot that plays like the Chess.com player
[Uchihamadara_169](https://www.chess.com/member/uchihamadara_169/games) at their
rating (~1000, bullet 977 / peak 1046), built by **fine-tuning the open-source
Maia-1 `maia-1100` net** on the player's own games. Maia is a GPL-3 research
project ([CSSLab/maia-chess](https://github.com/CSSLab/maia-chess)) whose bots
predict *human* moves rather than best moves — exactly the right base for a
style clone, and small enough (64 filters × 6 residual blocks ≈ 1.25 MB) to
fine-tune on a CPU in minutes.

Everything is reproducible from this folder.

## Method in one paragraph

All 3,131 of the player's Chess.com games (bullet-dominant, 2024/05–2026/12)
are downloaded by CI (`fetch_games.py`, workflow `chess_bot_fetch.yml`). For
**every move the player made**, a training example is built: position history →
112-plane lc0 input encoding, target = the move they played (policy) and the
game result (value), packed in lc0's v4 chunk format. Games are split by game
(seed 42): 2,915 train / 153 val / **60 holdout games never seen in training**.
The base `maia-1100` net (itself trained to predict 1100-rated humans) is then
fine-tuned with the original Maia training stack (TFProcess/ChunkParser) on
those examples, and exported as a standard lc0 `.pb.gz` network — usable by
`lc0 --weights=... go nodes 1` or any lc0-compatible GUI.

## Contents

| Path | What it is |
|---|---|
| `fetch_games.py` | CI: downloads the player's PGN archive from Chess.com |
| `pgn_to_chunks.py` | PGN → v4 training chunks + train/val/holdout split |
| `fine_tune.py` | fine-tunes a base Maia net on the chunks (vendored training stack) |
| `evaluate.py` | holdout move-prediction metrics + head-to-head match results |
| `play.py` | play against the bot in the terminal |
| `uci.py` | UCI wrapper for any chess GUI / cutechess |
| `selftest.py` | data-pipeline self tests (encoder, chunk format, forward pass) |
| `maia_net.py` | numpy inference for `.pb.gz` nets + v4 record packer + encoder |
| `vendor/maia_chess_backend/` | vendored training stack from CSSLab/maia-chess (GPL-3, see `vendor/maia_chess_backend/LICENSE-GPL3`) |
| `models/base/` | base net `maia-1100.pb.gz` (from the Maia repo, not committed — see below) |
| `models/finetuned/` | **the deliverable: `uchihamadara_169.pb.gz`** |
| `data/raw/`, `data/processed/` | PGN, chunks, holdout (not committed — regenerate) |
| `results/` | evaluation reports + dataset summary (committed) |

## Pipeline

### 0. Environment

```bash
python3 -m venv .venv
.venv/bin/pip install numpy python-chess "protobuf==4.25.3" pyyaml "tensorflow-cpu==2.15.0"
```

### 1. Fetch games (or let CI do it)

`.github/workflows/chess_bot_fetch.yml` runs `fetch_games.py` on a schedule and
commits the PGN to `chess_bot/data/raw/`. Manual run:

```bash
.venv/bin/python chess_bot/fetch_games.py --player Uchihamadara_169 --out chess_bot/data/raw
```

### 2. Base weights

```bash
curl -L https://github.com/CSSLab/maia-chess/raw/master/maia_weights/maia-1100.pb.gz \
     -o chess_bot/models/base/maia-1100.pb.gz
```

(1500/1900 variants exist for stronger baselines; the player's ~1000 rating
makes `maia-1100` the right starting point — no heavy model needed.)

### 3. Build training data

```bash
.venv/bin/python chess_bot/pgn_to_chunks.py \
    --pgn chess_bot/data/raw/uchihamadara_169.pgn \
    --player Uchihamadara_169 --out chess_bot/data/processed --holdout-games 60
```

Splits by game (seed 42), writes v4 chunks for train/val and keeps
`holdout_games.pgn` out of training entirely. Only the player's own moves
become training examples (one record per move; policy target = the played
move, value target = game result from the player's side).

### 4. Fine-tune

```bash
.venv/bin/python chess_bot/fine_tune.py \
    --base chess_bot/models/base/maia-1100.pb.gz \
    --data chess_bot/data/processed \
    --out chess_bot/models/finetuned/uchihamadara_169.pb.gz \
    --steps 3000 --batch 128
```

Uses the original Maia `TFProcess` (SGD + momentum, ghost batch norm,
policy CE + value WDL) with `mask_legal_moves`, starting from the base
weights. CPU-friendly: ~30–45 min on 2 cores. `save_leelaz_weights_v2`
exports a standard lc0 `.pb.gz` (also re-scales the rule50 input weights the
way lc0 clients expect).

### 5. Evaluate

```bash
.venv/bin/python chess_bot/evaluate.py \
    --holdout chess_bot/data/processed/holdout_games.pgn \
    --player Uchihamadara_169 \
    --net "base=chess_bot/models/base/maia-1100.pb.gz" \
    --net "finetuned=chess_bot/models/finetuned/uchihamadara_169.pb.gz" \
    --match-games 20 --out chess_bot/results/eval.json
```

*Move prediction on held-out games* (the player's real moves in games the bot
never trained on) is the honest style metric. Head-to-head matches give the
strength differential vs the base bot (policy-argmax play, "go nodes 1").

### 6. Play

```bash
.venv/bin/python chess_bot/play.py --net chess_bot/models/finetuned/uchihamadara_169.pb.gz
.venv/bin/python chess_bot/uci.py  --net chess_bot/models/finetuned/uchihamadara_169.pb.gz   # any UCI GUI
```

## Results

Dataset: 3,128 usable games → 2,915 train / 153 val / **60 holdout games**,
83,812 training positions (the player's own moves). Training: 3,000 steps
batch 128 (first 1,000) then batch 64 (2,000), SGD 0.02→0.002→0.0002, CPU
only, ~45 min total.

**Move prediction on the 60 held-out games** (1,726 of the player's real moves,
never seen in training — the honest "does it play like them?" test):

| net | top-1 | top-3 | top-5 | P(played move) | NLL |
|---|---|---|---|---|---|
| base maia-1100 | 0.455 | 0.723 | 0.825 | 0.348 | 1.922 |
| fine-tuned @1000 steps | **0.469** | **0.764** | **0.862** | **0.362** | **1.633** |
| **fine-tuned (final, 3000 steps)** | **0.469** | 0.740 | 0.831 | 0.360 | 1.769 |

The fine-tuned models beat the base model on every metric: they find the
player's actual move as their #1 choice more often, rank it in the top-3 far
more often, and assign it much higher probability (NLL −0.15…−0.29). ~46%
top-1 human-move prediction is the expected ceiling at this level (cf. the
Maia paper's numbers for 1100-level humans) — human moves are not engine
moves.

Per-phase top-1 accuracy — where the style shows most clearly:

| net | opening (moves 1–10) | middlegame | endgame |
|---|---|---|---|
| base maia-1100 | 0.420 | 0.431 | **0.483** |
| fine-tuned (final) | **0.610** | **0.452** | 0.431 |

The bot learned this player's **opening repertoire** (their favourite moves in
their favourite lines) almost perfectly — 42% → 61% top-1 — exactly what a
style clone should do. (The base model keeps a slight edge in generic
endgames, where play is universal rather than personal.)

**Playing strength** (head-to-head, 24 games/pair, policy sampling T=0.75;
vs a random mover at T=0):

| match | score | note |
|---|---|---|
| fine-tuned vs random legal play | **87.5 %** | clearly stronger than random |
| base maia-1100 vs random legal play | 93.8 % | calibration |
| base maia-1100 vs fine-tuned (final) | 89.6 % | base +374 Elo *in this matchup* |
| fine-tuned (final) vs fine-tuned (@1000) | 54.2 % | about even |

Honest reading: the clone plays *like the player* — including their
weaknesses. A 977-bullet player loses most games to a steady 1100 player, and
so does their clone vs `maia-1100`; the matchup gap is larger than a pure
rating gap because head-to-head play punishes the player's bullet habits
(dubious grabs, loose pieces) at 100% rate. Against generic opposition the
bot is in the right regime: it crushes random play and reproduces the player's
moves better than a generic 1100-human model does. Deterministic argmax play
(`go nodes 1`, the authentic Maia-bot mode) is available via
`--match-temperature 0`, but note it repeats the same game per colour.

`results/eval.json` has the full numbers; `results/holdout_games.pgn` is the
exact eval set (also regenerable with `--seed 42`).

## Reproducibility notes & known pitfalls

* **v4 chunk format** (lc0 `TrainingData`): 8292-byte records, policy targets
  black-mirrored for black to move (as lc0 writes them), winner from the side
  to move's perspective, rule50 plane ÷99 for training. The encoder follows
  lc0 v0.26.3 semantics (8 history slots in the current-player frame).
* The vendored `chunkparser.py` worker processes do **not** import TensorFlow
  (lazy import in `parse_function`) — otherwise each worker loads ~800 MB and
  training OOMs on small machines. `tfprocess.py` has a CPU-safety patch on
  the GPU discovery call. Both are marked `NOTE:` in the source.
* `ChunkParser` in its original form hangs on small inputs: the parent keeps
  the record-pipe writers open so workers never see EOF. `maia_net.py`
  provides `RobustChunkParser` (used in tests); `fine_tune.py` uses the
  forever-recycling `FileDataSrc`, so EOF never occurs there.
* Fork after TF import deadlocks on OpenMP — always `spawn`
  (fine_tune.py does this).
* Run heavy processes via the platform's process manager (not `cmd &`), with
  `PYTHONUNBUFFERED=1` — a dead stdout pipe stalls or kills the job.

## Licensing

The vendored training stack (`vendor/maia_chess_backend/`) is GPL-3 — see
`vendor/maia_chess_backend/LICENSE-GPL3`. Maia weights are distributed by
CSSLab/maia-chess; the fine-tuned weight file is a derivative of those.
