#!/usr/bin/env python3
"""Train/evaluate a compact move-style reranker on a player's Chess.com PGNs.

The policy is a small linear model over legal-move features, not a chess engine.
CPU uses vectorized NumPy. If PyTorch accelerators are available, --device=auto
benchmarks CPU, CUDA, and optional XLA/TPU batches and selects the fastest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

try:
    import chess
    import chess.pgn
except ImportError as exc:
    raise SystemExit("Install dependencies with: pip install -r chess_imitation/requirements.txt") from exc

FEATURES = 926
FORMAT = "chess-imitation-ranker-v2"


def move_feature_items(board: chess.Board, move: chess.Move) -> list[tuple[int, float]]:
    """Sparse active feature indices for one legal move; both colors normalized as White."""
    source, target = move.from_square, move.to_square
    piece = board.piece_at(source)
    piece_index = piece.piece_type - 1
    items = [
        (source, 1.0), (64 + target, 1.0), (128 + piece_index, 1.0),
        (158 + piece_index * 64 + source, 1.0),
        (542 + piece_index * 64 + target, 1.0),
        (145, float(board.is_capture(move))),
        (146, float(board.is_castling(move))),
        (147, float(board.gives_check(move))),
        (148, float(piece.piece_type == chess.PAWN)),
        (149, float(piece.piece_type == chess.KNIGHT)),
        (150, float(piece.piece_type == chess.BISHOP)),
        (151, float(piece.piece_type == chess.ROOK)),
        (152, float(piece.piece_type == chess.QUEEN)),
        (153, (chess.square_rank(target) - chess.square_rank(source)) / 7.0),
        (154, abs(chess.square_file(target) - chess.square_file(source)) / 7.0),
    ]
    captured = board.piece_at(target)
    if board.is_en_passant(move):
        captured = chess.Piece(chess.PAWN, not board.turn)
    if captured:
        items.append((134 + captured.piece_type - 1, 1.0))
    if move.promotion:
        items.append((140 + move.promotion - chess.KNIGHT, 1.0))
    file_to, rank_to = chess.square_file(target), chess.square_rank(target)
    center = 1.0 - (abs(file_to - 3.5) + abs(rank_to - 3.5)) / 7.0
    if center:
        items.append((155, center))
    if board.is_attacked_by(not board.turn, target):
        items.append((156, 1.0))
    if board.is_attacked_by(board.turn, target):
        items.append((157, 1.0))
    # Skip zero-valued categorical/continuous features to keep pair generation sparse.
    return [(index, value) for index, value in items if value]


def move_features(board: chess.Board, move: chess.Move) -> list[float]:
    """Dense model vector, useful to inspect and test the feature layout."""
    vector = [0.0] * FEATURES
    for index, value in move_feature_items(board, move):
        vector[index] = value
    return vector


def score(weights: list[float], features: list[float]) -> float:
    return sum(w * x for w, x in zip(weights, features))


def score_move(weights: list[float], board: chess.Board, move: chess.Move) -> float:
    return sum(weights[index] * value for index, value in move_feature_items(board, move))


def orient(board: chess.Board, move: chess.Move, color: chess.Color):
    if color == chess.WHITE:
        return board, move
    return board.mirror(), chess.Move(
        chess.square_mirror(move.from_square),
        chess.square_mirror(move.to_square),
        promotion=move.promotion,
    )


def _target_color(game, username):
    white = game.headers.get("White", "").casefold() == username.casefold()
    black = game.headers.get("Black", "").casefold() == username.casefold()
    if white == black:
        return None
    return chess.WHITE if white else chess.BLACK


def read_games(path: Path, username: str):
    games, seen = [], set()
    with path.open(encoding="utf-8-sig", errors="replace") as src:
        while game := chess.pgn.read_game(src):
            if game.errors or game.headers.get("Variant", "Standard").casefold() not in ("standard", "chess", "normal"):
                continue
            color = _target_color(game, username)
            if color is None:
                continue
            moves = list(game.mainline_moves())
            if not moves:
                continue
            signature = game.board().fen() + " " + " ".join(move.uci() for move in moves)
            digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            date = game.headers.get("UTCDate", game.headers.get("Date", "0000.00.00"))
            clock = game.headers.get("UTCTime", "00:00:00")
            games.append(((date, clock, game.headers.get("URL", "")), game, color))
    games.sort(key=lambda item: item[0])
    if not games:
        raise ValueError(f"No valid standard games for {username} were found in {path}")
    return games


def positions(games):
    """Return FEN/played-move examples with each decision normalized as White."""
    result = []
    for _, game, color in games:
        board = game.board()
        for move in game.mainline_moves():
            if board.turn == color:
                normalized_board, normalized_move = orient(board, move, color)
                result.append((normalized_board.fen(), normalized_move.uci()))
            board.push(move)
    return result


def _legal_features(fen: str, chosen_uci: str):
    board = chess.Board(fen)
    legal = list(board.legal_moves)
    chosen = chess.Move.from_uci(chosen_uci)
    try:
        label = legal.index(chosen)
    except ValueError as exc:
        raise ValueError(f"Recorded move {chosen_uci} is not legal in {fen}") from exc
    return board, legal, label, [move_feature_items(board, move) for move in legal]


def build_pairs(examples, negatives_per_position: int, max_pairs: int, seed: int):
    import numpy as np

    rng = random.Random(seed)
    selected = list(examples)
    if max_pairs > 0 and len(selected) * negatives_per_position > max_pairs:
        selected = rng.sample(selected, max(1, max_pairs // negatives_per_position))
    pair_count = sum(min(negatives_per_position, max(0, len(list(chess.Board(fen).legal_moves)) - 1)) for fen, _ in selected)
    if pair_count == 0:
        raise ValueError("No player decisions with legal alternatives were available for training")
    pairs = np.zeros((pair_count, FEATURES), dtype=np.float32)
    row = 0
    for fen, chosen_uci in selected:
        _, legal, label, feature_rows = _legal_features(fen, chosen_uci)
        chosen_features = feature_rows[label]
        negative_indices = [i for i in range(len(legal)) if i != label]
        if len(negative_indices) > negatives_per_position:
            negative_indices = rng.sample(negative_indices, negatives_per_position)
        for other in negative_indices:
            for index, value in chosen_features:
                pairs[row, index] += value
            for index, value in feature_rows[other]:
                pairs[row, index] -= value
            row += 1
    return pairs[:row]


def evaluate(weights, examples):
    if not examples:
        return {"positions": 0, "top1_accuracy": None, "top3_accuracy": None, "mrr": None, "mean_log_loss": None}
    top1 = top3 = mrr = loss = baseline = 0.0
    for fen, chosen_uci in examples:
        board, legal, actual_index, feature_rows = _legal_features(fen, chosen_uci)
        logits = [sum(weights[index] * value for index, value in row) for row in feature_rows]
        order = sorted(range(len(legal)), key=lambda i: logits[i], reverse=True)
        rank = order.index(actual_index) + 1
        top1 += rank == 1
        top3 += rank <= 3
        mrr += 1.0 / rank
        highest = max(logits)
        log_z = highest + math.log(sum(math.exp(value - highest) for value in logits))
        loss += log_z - logits[actual_index]
        baseline += 1.0 / len(legal)
    n = len(examples)
    return {
        "positions": n,
        "top1_accuracy": round(top1 / n, 4),
        "top3_accuracy": round(top3 / n, 4),
        "mrr": round(mrr / n, 4),
        "mean_log_loss": round(loss / n, 4),
        "uniform_random_top1": round(baseline / n, 4),
    }


def _numpy_step(pairs, weights, first_moment, second_moment, step, lr, np, l2=2e-4):
    margin = pairs @ weights
    derivative = -1.0 / (1.0 + np.exp(np.clip(margin, -40, 40)))
    gradient = (pairs.T @ derivative) / len(pairs) + l2 * weights
    first_moment *= 0.9
    first_moment += 0.1 * gradient
    second_moment *= 0.999
    second_moment += 0.001 * gradient * gradient
    m_hat = first_moment / (1.0 - 0.9**step)
    v_hat = second_moment / (1.0 - 0.999**step)
    weights -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return float(np.logaddexp(0.0, -margin).mean())


def _sync(device, torch):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xla":
        import torch_xla.core.xla_model as xm
        xm.mark_step()


def _accelerators(torch):
    options = []
    if torch is None:
        return options
    if torch.cuda.is_available():
        options.append(("cuda", torch.device("cuda")))
    try:
        import torch_xla.core.xla_model as xm
        device = xm.xla_device()
        options.append((str(device), device))
    except Exception:
        pass
    return options


def _torch_step(model, optimizer, cpu_batch, device, torch, l2=2e-4):
    batch = torch.as_tensor(cpu_batch, dtype=torch.float32, device=device)
    optimizer.zero_grad(set_to_none=True)
    margins = batch @ model
    loss = torch.nn.functional.softplus(-margins).mean() + 0.5 * l2 * (model * model).sum()
    loss.backward()
    if device.type == "xla":
        import torch_xla.core.xla_model as xm
        xm.optimizer_step(optimizer)
    else:
        optimizer.step()
    return float(loss.detach().item())


def _benchmark_torch(name, device, sample, torch, rate):
    model = torch.nn.Parameter(torch.zeros(FEATURES, device=device))
    optimizer = torch.optim.Adam([model], lr=rate)
    for _ in range(3):
        _torch_step(model, optimizer, sample, device, torch)
    _sync(device, torch)
    timings = []
    for _ in range(9):
        _sync(device, torch)
        start = time.perf_counter()
        _torch_step(model, optimizer, sample, device, torch)
        _sync(device, torch)
        timings.append(time.perf_counter() - start)
    return statistics.median(timings)


def choose_backend(requested, pairs, batch_size, rate):
    import numpy as np
    try:
        import torch
    except ImportError:
        torch = None
    if requested == "cpu":
        return "numpy-cpu", None, {}
    options = _accelerators(torch)
    if requested == "cuda":
        options = [option for option in options if option[1].type == "cuda"]
        if not options:
            raise ValueError("CUDA requested but no CUDA-enabled PyTorch device is available")
        return options[0][0], options[0][1], {}
    if requested == "xla":
        options = [option for option in options if option[1].type == "xla"]
        if not options:
            raise ValueError("XLA requested but PyTorch/XLA TPU is unavailable")
        return options[0][0], options[0][1], {}

    sample = pairs[:min(batch_size, len(pairs))]
    weights = np.zeros(FEATURES, dtype=np.float32)
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    for _ in range(3):
        _numpy_step(sample, weights, m, v, 1, rate, np)
    timings = []
    for _ in range(9):
        start = time.perf_counter()
        _numpy_step(sample, weights, m, v, 1, rate, np)
        timings.append(time.perf_counter() - start)
    results = {"numpy-cpu": statistics.median(timings)}
    if torch is not None:
        for name, device in options:
            try:
                results[name] = _benchmark_torch(name, device, sample, torch, rate)
            except Exception as exc:
                print(f"Skipping {name} benchmark ({exc})")
    for name, seconds in results.items():
        print(f"Auto benchmark {name}: {seconds * 1000:.2f} ms/batch")
    fastest = min(results, key=results.get)
    if fastest == "numpy-cpu":
        return fastest, None, results
    device = next(device for name, device in options if name == fastest)
    return fastest, device, results


def train_pairs(pairs, epochs, batch_size, rate, seed, backend, device, validation_examples=None, patience=4, l2=2e-4):
    import numpy as np
    rng = np.random.default_rng(seed)
    validation_examples = validation_examples or []
    best_loss, best_weights, best_epoch, stale = math.inf, None, 0, 0

    def checkpoint(current, epoch):
        nonlocal best_loss, best_weights, best_epoch, stale
        if not validation_examples:
            return False
        loss = evaluate(current, validation_examples)["mean_log_loss"]
        if loss < best_loss - 1e-5:
            best_loss, best_weights, best_epoch, stale = loss, list(current), epoch, 0
        else:
            stale += 1
        print(f"  validation log loss {loss:.4f} (best {best_loss:.4f})")
        return stale >= patience

    weights = np.zeros(FEATURES, dtype=np.float32)
    if backend == "numpy-cpu":
        first = np.zeros_like(weights)
        second = np.zeros_like(weights)
        step = 0
        epochs_trained = 0
        for epoch in range(epochs):
            order = rng.permutation(len(pairs))
            lr = rate / (1.0 + epoch / max(epochs, 1))
            losses = []
            for start in range(0, len(order), batch_size):
                batch = pairs[order[start:start + batch_size]]
                step += 1
                losses.append(_numpy_step(batch, weights, first, second, step, lr, np, l2))
            epochs_trained = epoch + 1
            print(f"Epoch {epochs_trained}/{epochs}: pairwise loss {statistics.mean(losses):.4f}")
            if checkpoint(weights.tolist(), epochs_trained):
                break
        if best_weights is not None:
            weights = np.asarray(best_weights, dtype=np.float32)
        return weights.tolist(), epochs_trained, best_epoch or epochs_trained, best_loss if best_weights is not None else None

    import torch
    model = torch.nn.Parameter(torch.zeros(FEATURES, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam([model], lr=rate)
    epochs_trained = 0
    for epoch in range(epochs):
        order = rng.permutation(len(pairs))
        optimizer.param_groups[0]["lr"] = rate / (1.0 + epoch / max(epochs, 1))
        losses = []
        for start in range(0, len(order), batch_size):
            losses.append(_torch_step(model, optimizer, pairs[order[start:start + batch_size]], device, torch, l2))
        _sync(device, torch)
        epochs_trained = epoch + 1
        print(f"Epoch {epochs_trained}/{epochs}: pairwise loss {statistics.mean(losses):.4f}")
        if checkpoint(model.detach().cpu().tolist(), epochs_trained):
            break
    if best_weights is not None:
        with torch.no_grad():
            model.copy_(torch.tensor(best_weights, dtype=torch.float32, device=device))
    return model.detach().cpu().tolist(), epochs_trained, best_epoch or epochs_trained, best_loss if best_weights is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgn", type=Path, required=True, help="Chess.com PGN or another standard PGN")
    parser.add_argument("--username", required=True)
    parser.add_argument("--holdout-games", type=int, default=10, help="Keep newest N complete games for evaluation")
    parser.add_argument("--validation-games", type=int, default=3, help="Use the preceding N games for early stopping/tuning")
    parser.add_argument("--patience", type=int, default=4, help="Stop after this many unimproved validation epochs")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--negative-moves", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=100000, help="0 keeps all sampled pairs")
    parser.add_argument("--rate", type=float, default=0.03)
    parser.add_argument("--l2", type=float, default=2e-4)
    parser.add_argument("--tune", action=argparse.BooleanOptionalAction, default=True,
                        help="Search a small learning-rate/L2 grid on validation games")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "xla"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("chess_imitation/model.json"))
    parser.add_argument("--report", type=Path, default=Path("chess_imitation/evaluation.json"))
    args = parser.parse_args()
    if (args.holdout_games < 1 or args.validation_games < 0 or args.patience < 1 or args.epochs < 1
            or args.batch_size < 1 or args.negative_moves < 1):
        parser.error("holdout-games, epochs, batch-size, patience and negatives must be positive; validation-games may be zero")
    if (args.max_pairs < 0 or not math.isfinite(args.rate) or args.rate <= 0
            or not math.isfinite(args.l2) or args.l2 <= 0):
        parser.error("max-pairs must be nonnegative; rate and l2 must be positive")
    if not args.pgn.is_file():
        parser.error(f"PGN file not found: {args.pgn}")
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Install NumPy: pip install numpy") from exc

    all_games = read_games(args.pgn, args.username)
    if len(all_games) <= args.holdout_games:
        parser.error(f"Found {len(all_games)} games; need more than --holdout-games {args.holdout_games}")
    candidate_train_games = all_games[:-args.holdout_games]
    holdout_games = all_games[-args.holdout_games:]
    validation_count = min(args.validation_games, max(0, len(candidate_train_games) - 1))
    if validation_count:
        train_games = candidate_train_games[:-validation_count]
        validation_games = candidate_train_games[-validation_count:]
    else:
        train_games, validation_games = candidate_train_games, []
    train_examples = positions(train_games)
    validation_examples = positions(validation_games)
    holdout_examples = positions(holdout_games)
    if len(train_examples) < 10 or not holdout_examples:
        parser.error("Not enough target-player decisions to train and evaluate")
    pairs = build_pairs(train_examples, args.negative_moves, args.max_pairs, args.seed)
    backend, device, benchmark = choose_backend(args.device, pairs, args.batch_size, args.rate)
    print(f"Chronological split: {len(train_games)} train / {len(validation_games)} validation / {len(holdout_games)} held out")
    print(f"Training decisions: {len(train_examples):,}; sampled preference pairs: {len(pairs):,}")
    print(f"Selected backend: {backend}")
    configs = [(args.rate, args.l2)]
    if args.tune and validation_examples:
        proposed = [
            (args.rate / 3.0, args.l2),
            (args.rate, args.l2),
            (args.rate * 3.0, args.l2),
            (args.rate, args.l2 / 10.0),
            (args.rate, args.l2 * 10.0),
        ]
        configs = list(dict.fromkeys((float(rate), float(l2)) for rate, l2 in proposed))
    elif args.tune:
        print("No validation games available; skipping hyperparameter search and training with the configured rate/L2.")

    started = time.perf_counter()
    trials = []
    best = None
    for trial_number, (rate, l2) in enumerate(configs, 1):
        if len(configs) > 1:
            print(f"Validation trial {trial_number}/{len(configs)}: rate={rate:g}, l2={l2:g}")
        trial_weights, epochs_trained, best_epoch, best_validation_loss = train_pairs(
            pairs, args.epochs, args.batch_size, rate, args.seed, backend, device,
            validation_examples=validation_examples, patience=args.patience, l2=l2
        )
        validation_metrics_trial = evaluate(trial_weights, validation_examples) if validation_examples else None
        trial = {"rate": rate, "l2": l2, "epochs_trained": epochs_trained, "best_epoch": best_epoch,
                 "validation_loss": validation_metrics_trial["mean_log_loss"] if validation_metrics_trial else None,
                 "validation_top1": validation_metrics_trial["top1_accuracy"] if validation_metrics_trial else None}
        trials.append(trial)
        # Holdout games are deliberately not considered in hyperparameter selection.
        rank = (trial["validation_loss"], -trial["validation_top1"]) if validation_metrics_trial else (0.0, 0.0)
        if best is None or rank < best[0]:
            best = (rank, trial_weights, trial, validation_metrics_trial)
    elapsed = time.perf_counter() - started
    weights, selected_trial, validation_metrics = best[1], best[2], best[3]
    train_metrics = evaluate(weights, train_examples[:min(len(train_examples), 10000)])
    holdout_metrics = evaluate(weights, holdout_examples)
    print(f"Selected rate={selected_trial['rate']:g}, l2={selected_trial['l2']:g}; "
          f"best epoch={selected_trial['best_epoch']}")
    rating_values = []
    for _, game, color in train_games:
        try:
            rating = int(game.headers.get("WhiteElo" if color else "BlackElo", ""))
            if 400 <= rating <= 3500:
                rating_values.append(rating)
        except ValueError:
            pass
    rating = int(statistics.median(rating_values)) if rating_values else None
    model = {
        "format": FORMAT,
        "username": args.username,
        "weights": [round(float(weight), 8) for weight in weights],
        "feature_count": FEATURES,
        "training_games": len(train_games),
        "validation_games": len(validation_games),
        "heldout_games": len(holdout_games),
        "training_positions": len(train_examples),
        "pairwise_examples": int(len(pairs)),
        "estimated_rating": rating,
        "metrics": {"train": train_metrics, "validation": validation_metrics, "heldout": holdout_metrics},
        "trainer": {"backend": backend, "seconds": round(elapsed, 2), "benchmark_seconds_per_batch": benchmark,
                    "epochs_requested": args.epochs, "epochs_trained": selected_trial["epochs_trained"],
                    "best_epoch": selected_trial["best_epoch"], "best_validation_loss": selected_trial["validation_loss"],
                    "selected_rate": selected_trial["rate"], "selected_l2": selected_trial["l2"],
                    "tuning_trials": trials, "seed": args.seed, "holdout_games": args.holdout_games,
                    "validation_games": len(validation_games), "negative_moves": args.negative_moves,
                    "max_pairs": args.max_pairs},
        "split": "newest whole games held out chronologically; holdout moves never update weights",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(json.dumps({"username": args.username, "train": train_metrics,
                                       "validation": validation_metrics, "heldout": holdout_metrics,
                                       "training_games": len(train_games), "validation_games": len(validation_games),
                                       "heldout_games": len(holdout_games), "trainer": model["trainer"]},
                                       indent=2) + "\n", encoding="utf-8")
    print(f"Train top-1 {train_metrics['top1_accuracy']:.1%}; held-out top-1 {holdout_metrics['top1_accuracy']:.1%}, "
          f"top-3 {holdout_metrics['top3_accuracy']:.1%}, MRR {holdout_metrics['mrr']:.3f}")
    print(f"Saved model {args.output} and evaluation {args.report}")
    print("Move-match metrics are not Elo estimates or playing-strength guarantees.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
