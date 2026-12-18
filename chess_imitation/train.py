#!/usr/bin/env python3
"""Train a compact move-preference adapter on a player's own PGN games.

The adapter learns preferences between legal moves. It is intentionally a
small reranker, not a replacement for a chess engine; see README.md.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

try:
    import chess
    import chess.pgn
except ImportError as exc:
    raise SystemExit("Missing dependency. Install with: python -m pip install -r chess_imitation/requirements.txt") from exc

# Move features are cheap, interpretable and operate only on legal moves.
FEATURES = 128 + 6 + 6 + 5 + 13


def move_features(board: chess.Board, move: chess.Move) -> list[float]:
    v = [0.0] * FEATURES
    # Separate one-hot source/destination squares keep the model compact.
    v[move.from_square] = 1.0
    v[64 + move.to_square] = 1.0
    offset = 128
    piece = board.piece_at(move.from_square)
    v[offset + (piece.piece_type - 1)] = 1.0
    offset += 6
    captured = board.piece_at(move.to_square)
    if board.is_en_passant(move):
        captured = chess.Piece(chess.PAWN, not board.turn)
    if captured:
        v[offset + (captured.piece_type - 1)] = 1.0
    offset += 6
    if move.promotion:
        v[offset + (move.promotion - chess.KNIGHT)] = 1.0
    offset += 5
    # Additional move properties and simple positional heuristics.
    v[offset + 0] = float(board.is_capture(move))
    v[offset + 1] = float(board.is_castling(move))
    v[offset + 2] = float(board.gives_check(move))
    v[offset + 3] = float(piece.piece_type == chess.PAWN)
    v[offset + 4] = float(piece.piece_type == chess.KNIGHT)
    v[offset + 5] = float(piece.piece_type == chess.BISHOP)
    v[offset + 6] = float(piece.piece_type == chess.ROOK)
    v[offset + 7] = float(piece.piece_type == chess.QUEEN)
    # Normalize rank progression; orientation is normalized before extraction.
    rank_delta = chess.square_rank(move.to_square) - chess.square_rank(move.from_square)
    v[offset + 8] = rank_delta / 7.0
    file_delta = chess.square_file(move.to_square) - chess.square_file(move.from_square)
    v[offset + 9] = abs(file_delta) / 7.0
    # Central squares and development tendencies.
    fx, fy = chess.square_file(move.to_square), chess.square_rank(move.to_square)
    v[offset + 10] = 1.0 - (abs(fx - 3.5) + abs(fy - 3.5)) / 7.0
    v[offset + 11] = float(board.is_attacked_by(not board.turn, move.to_square))
    v[offset + 12] = float(board.is_attacked_by(board.turn, move.to_square))
    return v


def oriented(board: chess.Board, move: chess.Move, perspective_color: chess.Color):
    """Normalize the chosen side as White (rank-flip and color-swap Black)."""
    if perspective_color == chess.WHITE:
        return board, move
    return board.mirror(), chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square), promotion=move.promotion)


def load_games(path: Path, target: str):
    found = []
    with path.open(encoding="utf-8", errors="replace") as pgn:
        while game := chess.pgn.read_game(pgn):
            headers = game.headers
            if headers.get("Variant", "Standard").lower() not in ("standard", "chess"):
                continue
            white, black = headers.get("White", ""), headers.get("Black", "")
            if white.casefold() == target.casefold():
                color = chess.WHITE
            elif black.casefold() == target.casefold():
                color = chess.BLACK
            else:
                continue
            # Chess.com headers normally provide UTCDate/UTCTime; fallback to Date.
            date = headers.get("UTCDate", headers.get("Date", "0000.00.00"))
            clock = headers.get("UTCTime", "00:00:00")
            key = (date, clock, headers.get("URL", ""))
            found.append((key, game, color))
    found.sort(key=lambda row: row[0])
    return found


def sigmoid(x: float) -> float:
    if x >= 30:
        return 1.0
    if x <= -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def score(weights: list[float], x: list[float]) -> float:
    return sum(a * b for a, b in zip(weights, x))


def extract_positions(games):
    output = []
    for game_no, (_, game, target_color) in enumerate(games):
        board = game.board()
        for move in game.mainline_moves():
            if board.turn == target_color:
                b, chosen = oriented(board, move, target_color)
                if not b.is_legal(chosen):
                    board.push(move)
                    continue
                legal = list(b.legal_moves)
                output.append((b.copy(), chosen, legal, game_no))
            board.push(move)
    return output


def evaluate(weights, positions):
    if not positions:
        return {"positions": 0, "top1_accuracy": None, "top5_accuracy": None, "mean_reciprocal_rank": None}
    top1 = top5 = mrr = 0.0
    for board, chosen, legal, _ in positions:
        ranked = sorted(legal, key=lambda m: score(weights, move_features(board, m)), reverse=True)
        rank = ranked.index(chosen) + 1
        top1 += rank == 1
        top5 += rank <= 5
        mrr += 1.0 / rank
    n = len(positions)
    return {"positions": n, "top1_accuracy": round(top1 / n, 4), "top5_accuracy": round(top5 / n, 4), "mean_reciprocal_rank": round(mrr / n, 4)}


def train(positions, epochs: int, seed: int):
    rng = random.Random(seed)
    weights = [0.0] * FEATURES
    # Train chosen-vs-legal-alternative pairwise logistic preferences. Sample
    # up to 12 negatives per position so training cost stays small.
    examples = []
    for board, chosen, legal, _ in positions:
        negatives = [m for m in legal if m != chosen]
        if len(negatives) > 12:
            negatives = rng.sample(negatives, 12)
        chosen_x = move_features(board, chosen)
        examples.extend((chosen_x, move_features(board, other)) for other in negatives)
    if not examples:
        raise ValueError("Not enough positions to train a move preference model")
    for epoch in range(epochs):
        rng.shuffle(examples)
        # Smoothly lower the learning rate; modest L2 keeps the adapter small.
        lr = 0.035 / (1.0 + epoch / max(epochs, 1))
        for positive, negative in examples:
            delta = [a - b for a, b in zip(positive, negative)]
            p = sigmoid(score(weights, delta))
            step = lr * (1.0 - p)
            for i, value in enumerate(delta):
                if value:
                    weights[i] = weights[i] * (1.0 - lr * 0.0005) + step * value
    return weights, len(examples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgn", type=Path, required=True, help="PGN downloaded from Chess.com")
    parser.add_argument("--username", required=True, help="Exact target account name")
    parser.add_argument("--holdout", type=int, default=10, help="Keep the newest N target games out of training (default: 10)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=169)
    parser.add_argument("--output", type=Path, default=Path("chess_imitation/model.json"))
    args = parser.parse_args()
    if args.holdout < 1:
        parser.error("--holdout must be at least 1 so evaluation games remain untouched")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not args.pgn.is_file():
        parser.error(f"PGN does not exist: {args.pgn}")

    games = load_games(args.pgn, args.username)
    if len(games) <= args.holdout:
        parser.error(f"Found {len(games)} games for {args.username}; need more than --holdout {args.holdout}. Lower --holdout or download more games.")
    train_games, test_games = games[:-args.holdout], games[-args.holdout:]
    train_positions = extract_positions(train_games)
    test_positions = extract_positions(test_games)
    if len(train_positions) < 20:
        parser.error(f"Only {len(train_positions)} training decisions found; collect more games before training.")

    weights, pair_count = train(train_positions, args.epochs, args.seed)
    # Baseline measures chance of the most common move only as a context-free reference.
    train_metrics = evaluate(weights, train_positions)
    test_metrics = evaluate(weights, test_positions)
    target_ratings = []
    for _, game, color in train_games:
        try:
            value = int(game.headers.get("WhiteElo" if color else "BlackElo", ""))
            if 400 <= value <= 3500:
                target_ratings.append(value)
        except ValueError:
            pass
    model = {
        "format": "chess-imitation-linear-v1",
        "username": args.username,
        "feature_count": FEATURES,
        "weights": [round(w, 8) for w in weights],
        "training_games": len(train_games),
        "heldout_games": len(test_games),
        "training_positions": len(train_positions),
        "pairwise_examples": pair_count,
        "estimated_rating": int(statistics.median(target_ratings)) if target_ratings else None,
        "split": "newest games held out chronologically; never used to update weights",
        "metrics": {"train": train_metrics, "heldout": test_metrics},
        "training_config": {"epochs": args.epochs, "seed": args.seed, "holdout_games": args.holdout},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(f"Target games: {len(games)} | train: {len(train_games)} | untouched holdout: {len(test_games)}")
    print(f"Target moves: train {len(train_positions)} | holdout {len(test_positions)}")
    print(f"Training top-1 {train_metrics['top1_accuracy']} | heldout top-1 {test_metrics['top1_accuracy']} | heldout top-5 {test_metrics['top5_accuracy']}")
    print(f"Saved model: {args.output}")
    if test_positions and test_metrics["top1_accuracy"] is not None:
        print("Note: these are move-prediction metrics, not a calibrated Elo or a win-rate estimate.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
