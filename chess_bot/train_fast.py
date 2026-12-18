#!/usr/bin/env python3
"""Fast, batched PyTorch trainer for the canonical chess_bot model.

The learned model remains the same sparse feature-softmax policy used by
bot.py. This trainer precomputes legal-move features once, batches positions,
and benchmarks CPU vs CUDA before choosing a device when --device=auto.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import chess

try:
    from . import bot
except ImportError:  # direct execution: python chess_bot/train_fast.py
    import bot

FEATURES_PER_MOVE = 12
DEFAULT_USER = bot.DEFAULT_USER


def collect_samples(train_path: Path, username: str, seed: int, max_positions: int):
    """Reservoir-sample target decisions as FEN/played-move pairs."""
    games = bot.read_games(train_path, username)
    if not games:
        raise ValueError("No usable training games.")
    rng = random.Random(seed)
    samples = []
    seen = 0
    for game in games:
        for board, move in bot.positions(game, username):
            sample = (board.fen(), move.uci())
            seen += 1
            if max_positions <= 0 or len(samples) < max_positions:
                samples.append(sample)
            else:
                slot = rng.randrange(seen)
                if slot < max_positions:
                    samples[slot] = sample
    rng.shuffle(samples)
    if not samples:
        raise ValueError("No player decisions found in the training games.")
    return games, samples, seen


def encode_samples(samples):
    """Map the bot's categorical move features to compact integer ids."""
    vocabulary = {"__padding__": 0}
    records = []
    for fen, played_uci in samples:
        board = chess.Board(fen)
        legal = list(board.legal_moves)
        try:
            label = next(i for i, move in enumerate(legal) if move.uci() == played_uci)
        except StopIteration as exc:
            raise ValueError(f"Recorded move {played_uci} is illegal in its saved position") from exc
        encoded_moves = []
        for move in legal:
            tokens = bot.features(board, move)
            if len(tokens) != FEATURES_PER_MOVE:
                raise ValueError(f"Expected {FEATURES_PER_MOVE} features from bot.features(), got {len(tokens)}")
            ids = []
            for token in tokens:
                if token not in vocabulary:
                    vocabulary[token] = len(vocabulary)
                ids.append(vocabulary[token])
            encoded_moves.append(ids)
        records.append((encoded_moves, label))
    return records, vocabulary


def collate(records):
    """Pad variable legal-move sets to this batch (small bounded tensor)."""
    import numpy as np

    batch = len(records)
    max_moves = max(len(moves) for moves, _ in records)
    indices = np.zeros((batch, max_moves, FEATURES_PER_MOVE), dtype=np.int64)
    mask = np.zeros((batch, max_moves), dtype=np.bool_)
    labels = np.empty(batch, dtype=np.int64)
    for row, (moves, label) in enumerate(records):
        labels[row] = label
        mask[row, :len(moves)] = True
        for move_index, feature_ids in enumerate(moves):
            indices[row, move_index] = feature_ids
    return indices, mask, labels


def _sync(device, torch):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xla":
        import torch_xla.core.xla_model as xm
        xm.mark_step()


def _optimizer_step(optimizer, device):
    if device.type == "xla":
        import torch_xla.core.xla_model as xm
        xm.optimizer_step(optimizer, barrier=False)
    else:
        optimizer.step()


def _xla_device():
    try:
        import torch_xla.core.xla_model as xm
        return xm.xla_device()
    except (ImportError, RuntimeError, OSError):
        return None


def _batch_tensors(batch, device, torch):
    indices, mask, labels = batch
    return (
        torch.as_tensor(indices, dtype=torch.long, device=device),
        torch.as_tensor(mask, dtype=torch.bool, device=device),
        torch.as_tensor(labels, dtype=torch.long, device=device),
    )


def _make_embedding(vocab_size, device, torch):
    layer = torch.nn.Embedding(vocab_size, 1, device=device)
    with torch.no_grad():
        layer.weight.zero_()
    return layer


def _step(layer, optimizer, tensors, torch, device):
    indices, mask, labels = tensors
    optimizer.zero_grad(set_to_none=True)
    logits = layer(indices).squeeze(-1).sum(dim=-1)
    logits = logits.masked_fill(~mask, -1e9)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()
    _optimizer_step(optimizer, device)
    return float(loss.detach().item())


def benchmark_device(device_name, sample_batch, vocab_size, rate, torch):
    """Return a steady-state seconds/step estimate including batch transfer."""
    device = torch.device(device_name)
    layer = _make_embedding(vocab_size, device, torch)
    optimizer = torch.optim.Adam(layer.parameters(), lr=rate, weight_decay=2e-4)
    # Include CPU->accelerator copies in the measurement, since training does them.
    for _ in range(3):
        _step(layer, optimizer, _batch_tensors(sample_batch, device, torch), torch, device)
    _sync(device, torch)
    timings = []
    for _ in range(9):
        _sync(device, torch)
        start = time.perf_counter()
        tensors = _batch_tensors(sample_batch, device, torch)
        _step(layer, optimizer, tensors, torch, device)
        _sync(device, torch)
        timings.append(time.perf_counter() - start)
    return statistics.median(timings)


def choose_device(requested, sample_batch, vocab_size, rate, torch):
    if requested == "cpu":
        return torch.device("cpu"), {"cpu": None}
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("--device=cuda was requested, but CUDA is not available in this runtime.")
        return torch.device("cuda"), {"cuda": None}
    if requested == "xla":
        device = _xla_device()
        if device is None:
            raise ValueError("--device=xla was requested, but torch_xla/TPU is not available.")
        return device, {str(device): None}

    candidates = ["cpu"]
    if torch.cuda.is_available():
        candidates.append("cuda")
    xla = _xla_device()
    if xla is not None:
        candidates.append(str(xla))
    results = {}
    for candidate in candidates:
        try:
            seconds = benchmark_device(candidate, sample_batch, vocab_size, rate, torch)
        except (RuntimeError, ImportError) as exc:
            if requested != "auto":
                raise
            print(f"Skipping {candidate} benchmark: {exc}")
            continue
        results[candidate] = seconds
        print(f"Auto-benchmark {candidate}: {seconds * 1000:.2f} ms/batch")
    if not results:
        raise RuntimeError("No usable CPU, CUDA, or XLA device was found.")
    fastest = min(results, key=results.get)
    return torch.device(fastest), results


def train_model(records, vocabulary, epochs, batch_size, rate, seed, requested_device):
    try:
        import numpy  # noqa: F401 -- required by torch tensor collation
        import torch
    except ImportError as exc:
        raise SystemExit("Install PyTorch first (Colab usually includes it): pip install torch") from exc

    # Avoid large OpenMP oversubscription on small batches in Colab CPU runtimes.
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    torch.manual_seed(seed)
    rng = random.Random(seed)
    sample = collate(records[:min(len(records), batch_size)])
    device, benchmark = choose_device(requested_device, sample, len(vocabulary), rate, torch)
    print(f"Training device: {device} | positions: {len(records):,} | vocabulary: {len(vocabulary):,}")

    layer = _make_embedding(len(vocabulary), device, torch)
    optimizer = torch.optim.Adam(layer.parameters(), lr=rate, weight_decay=2e-4)
    for epoch in range(epochs):
        rng.shuffle(records)
        optimizer.param_groups[0]["lr"] = rate / (1.0 + epoch / max(epochs, 1))
        losses = []
        for start in range(0, len(records), batch_size):
            batch = collate(records[start:start + batch_size])
            tensors = _batch_tensors(batch, device, torch)
            losses.append(_step(layer, optimizer, tensors, torch, device))
        _sync(device, torch)
        print(f"Epoch {epoch + 1}/{epochs}: mean cross-entropy {statistics.mean(losses):.4f}")

    weights = {
        token: round(float(layer.weight[index, 0].detach().cpu().item()), 8)
        for token, index in vocabulary.items() if index != 0
    }
    return weights, str(device), benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("chess_data/split/train.pgn"))
    parser.add_argument("--username", default=DEFAULT_USER)
    parser.add_argument("--model", type=Path, default=Path("chess_data/model.json"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--rate", type=float, default=0.03)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-positions", type=int, default=50000, help="0 keeps every training decision")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "xla"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_positions < 0:
        parser.error("epochs and batch-size must be positive; max-positions cannot be negative")
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("rate must be a positive finite number")
    try:
        games, samples, total_positions = collect_samples(args.train, args.username, args.seed, args.max_positions)
        records, vocabulary = encode_samples(samples)
        print(f"Training decisions: {len(records):,} selected from {total_positions:,} across {len(games)} games")
        weights, device, benchmark = train_model(
            records, vocabulary, args.epochs, args.batch_size, args.rate, args.seed, args.device
        )
        model = {
            "version": 1,
            "username": args.username,
            "weights": weights,
            "training_games": len(games),
            "training_positions": len(records),
            "seed": args.seed,
            "epochs": args.epochs,
            "trainer": "batched-pytorch-softmax-v1",
            "device": device,
            "device_benchmark_seconds_per_batch": benchmark,
        }
        args.model.parent.mkdir(parents=True, exist_ok=True)
        args.model.write_text(json.dumps(model), encoding="utf-8")
        print(f"Saved {args.model}")
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
