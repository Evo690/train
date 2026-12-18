#!/usr/bin/env python3
"""Convert a player's PGN archive into lc0-v4 training chunks + held-out games.

For every move the target player made, one v4 record is written (policy target =
the played move, value target = the game result from the player's perspective).

Games are split by game (never by position, so the holdout stays honest):
  holdout : --holdout-games games kept completely out of training (for later
            evaluation), written to <out>/holdout_games.pgn
  val     : --val-frac of the remaining games, used only for training-time
            monitoring
  train   : everything else

Outputs:
  <out>/chunks/train/chunk_NNNN.gz   gzip'd concatenated v4 records
  <out>/chunks/val/chunk_NNNN.gz
  <out>/holdout_games.pgn
  <out>/dataset_summary.json

Usage:
  .venv/bin/python chess_bot/pgn_to_chunks.py \
      --pgn chess_bot/data/raw/uchihamadara_169.pgn \
      --player Uchihamadara_169 --out chess_bot/data/processed
"""

import argparse
import gzip
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chess
import chess.pgn  # noqa: E402
import maia_net  # noqa: E402


def game_result_for(game, player):
    """+1 win / 0 draw / -1 loss from the player's perspective."""
    result = game.headers.get("Result", "*")
    white = game.headers.get("White", "").lower()
    is_white = white == player.lower()
    if result == "1-0":
        return 1 if is_white else -1
    if result == "0-1":
        return -1 if is_white else 1
    if result == "1/2-1/2":
        return 0
    return None  # unfinished/unrated adjourned etc -> skip game


def iter_player_positions(game, player):
    """Yield (positions_list, move) for each move played by `player`."""
    is_white = game.headers.get("White", "").lower() == player.lower()
    board = game.board()
    positions = [board.copy(stack=False)]
    for move in game.mainline_moves():
        mover_is_player = board.turn == (chess.WHITE if is_white else chess.BLACK)
        if mover_is_player:
            yield positions, move
        board.push(move)
        positions.append(board.copy(stack=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--player", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout-games", type=int, default=60, help="games kept out of training for later evaluation")
    ap.add_argument("--val-frac", type=float, default=0.05, help="fraction of non-holdout games used for validation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk-records", type=int, default=4000, help="records per .gz chunk file")
    ap.add_argument("--min-moves", type=int, default=2, help="skip games with fewer player moves")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "chunks", "train"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "chunks", "val"), exist_ok=True)

    print(f"Parsing {args.pgn} ...")
    games = []
    with open(args.pgn, encoding="utf-8", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            headers = game.headers
            if headers.get("White", "").lower() != args.player.lower() and \
               headers.get("Black", "").lower() != args.player.lower():
                continue
            if game_result_for(game, args.player) is None:
                continue
            n_moves = sum(1 for _ in game.mainline_moves())
            if n_moves < args.min_moves:
                continue
            games.append(game)
    print(f"  {len(games)} usable games")

    rng = random.Random(args.seed)
    order = list(range(len(games)))
    rng.shuffle(order)

    n_hold = min(args.holdout_games, max(10, len(games) // 20))
    hold_idx = set(order[:n_hold])
    rest = order[n_hold:]
    n_val = max(1, int(len(rest) * args.val_frac))
    val_idx = set(rest[:n_val])
    train_idx = set(rest[n_val:])

    def bucket(i):
        if i in hold_idx:
            return "holdout"
        if i in val_idx:
            return "val"
        return "train"

    counts = {"train": 0, "val": 0, "holdout": 0}
    record_counts = {"train": 0, "val": 0}
    writers = {}
    holdout_games = []

    def get_writer(split):
        if split not in writers:
            part = record_counts[split] // args.chunk_records
            path = os.path.join(args.out, "chunks", split, f"chunk_{part:04d}.gz")
            writers[split] = (gzip.open(path, "wb"), path)
        return writers[split]

    for i, game in enumerate(games):
        split = bucket(i)
        counts[split] += 1
        if split == "holdout":
            holdout_games.append(game)
            continue

        result_us = game_result_for(game, args.player)
        for positions, move in iter_player_positions(game, args.player):
            rec = maia_net.pack_v4_record(positions, move, result_us, rule50_normalized=True)
            fh, _ = get_writer(split)
            fh.write(rec)
            record_counts[split] += 1
            # roll over to a new chunk file when full
            if record_counts[split] % args.chunk_records == 0:
                fh.close()
                del writers[split]

        if i % 250 == 0:
            print(f"  [{i}/{len(games)}] train={record_counts['train']} val={record_counts['val']}")

    for split, (fh, _) in writers.items():
        fh.close()

    hold_path = os.path.join(args.out, "holdout_games.pgn")
    with open(hold_path, "w", encoding="utf-8") as f:
        for g in holdout_games:
            exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
            f.write(g.accept(exporter))
            f.write("\n\n")

    summary = {
        "player": args.player,
        "source_pgn": os.path.abspath(args.pgn),
        "seed": args.seed,
        "games_total": len(games),
        "games_train": counts["train"],
        "games_val": counts["val"],
        "games_holdout": counts["holdout"],
        "records_train": record_counts["train"],
        "records_val": record_counts["val"],
        "chunk_records": args.chunk_records,
    }
    with open(os.path.join(args.out, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"holdout games -> {hold_path}")


if __name__ == "__main__":
    import multiprocessing
    main()
