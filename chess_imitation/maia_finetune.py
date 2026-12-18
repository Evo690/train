#!/usr/bin/env python3
"""Fine-tune Maia-2/4All on one player's public PGNs.

The default ``full_policy`` scope fine-tunes the move-policy CNN, transformer,
output projection, and 128-dimensional player embedding with discriminative
learning rates. Lighter ``policy_head`` and ``embedding`` scopes are available.
Validation selects settings before untouched holdout scoring; the final model
is then refit on all games.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

try:
    from .train import positions, read_games
except ImportError:  # direct execution from the repository root
    from train import positions, read_games


PREFIXES = (800, 2_000, 8_000, 20_000, 100_000)


def _maia_imports():
    try:
        import chess
        import torch
        import torch.nn.functional as F
        from maia4all.adapt import make_policy
        from maia4all.chess_utils import (
            board_to_tensor,
            get_all_possible_moves,
            legal_move_mask,
        )
        from maia4all.dataset import Dataset, PackedDataset, build_cache, to_torch
        from maia4all.personalization import policy_logits
    except ImportError as exc:
        raise SystemExit(
            "Install the pinned Maia4All package and dependencies first. "
            "See chess_imitation/Colab_Train.ipynb."
        ) from exc
    return (torch, F, chess, make_policy, board_to_tensor, get_all_possible_moves,
            legal_move_mask, Dataset, PackedDataset, build_cache, to_torch, policy_logits)


def chronological_split(games, validation_games: int, holdout_games: int):
    """Keep newest complete games for validation and untouched final evaluation."""
    if validation_games < 1 or holdout_games < 1:
        raise ValueError("validation_games and holdout_games must be positive")
    if len(games) <= validation_games + holdout_games:
        raise ValueError("need at least one training game plus validation and holdout games")
    cutoff = len(games) - holdout_games
    candidate_train = games[:cutoff]
    validation_count = min(validation_games, max(1, len(candidate_train) - 1))
    return candidate_train[:-validation_count], candidate_train[-validation_count:], games[cutoff:]


def _target_rating(games, username: str) -> int:
    ratings = []
    for _, game, color in games:
        key = "WhiteElo" if color else "BlackElo"
        try:
            value = int(game.headers.get(key, ""))
            if 400 <= value <= 3500:
                ratings.append(value)
        except ValueError:
            pass
    return int(statistics.median(ratings)) if ratings else 1500


def _write_dataset(root: Path, username: str, rating: int, split_examples: dict[str, list]):
    """Write the small single-player Parquet manifest expected by Maia4All."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("Install pyarrow before writing Maia's position dataset") from exc
    root.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split, examples in split_examples.items():
        filename = f"{split}.parquet"
        table = pa.table({
            "player_id": [username] * len(examples),
            "player_elo": [rating] * len(examples),
            "position_index": list(range(len(examples))),
            "fen": [fen for fen, _ in examples],
            "move": [move for _, move in examples],
        })
        pq.write_table(table, root / filename, compression="zstd")
        splits[split] = {"files": [{"player_id": username, "file": filename}]}
    manifest = {"players": [username], "player_elos": {username: rating}, "splits": splits}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _sync(device, torch, xm=None):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xla" and xm is not None:
        xm.mark_step()
        if hasattr(xm, "wait_device_ops"):
            xm.wait_device_ops()


def _optimizer_step(optimizer, device, xm=None):
    if device.type == "xla" and xm is not None:
        xm.optimizer_step(optimizer)
    else:
        optimizer.step()


def _device_candidates(torch, requested: str):
    if requested == "cpu":
        return [("cpu", torch.device("cpu"), None)]
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but no CUDA device is available")
        return [("cuda:0", torch.device("cuda:0"), None)]
    if requested == "xla":
        try:
            import torch_xla.core.xla_model as xm
            return [("xla", xm.xla_device(), xm)]
        except Exception as exc:
            raise ValueError(f"XLA requested but PyTorch/XLA is unavailable: {exc}") from exc
    if requested != "auto":
        raise ValueError(f"Unknown device: {requested}")
    devices = [("cpu", torch.device("cpu"), None)]
    if torch.cuda.is_available():
        devices.append(("cuda:0", torch.device("cuda:0"), None))
    try:
        import torch_xla.core.xla_model as xm
        devices.append(("xla", xm.xla_device(), xm))
    except Exception:  # noqa: BLE001, S110 - XLA is optional in auto mode.
        pass
    return devices


def _make_policy(dataset, checkpoints: Path, device, make_policy, prefix: int):
    return make_policy(
        "Maia4All-Strength",
        prefix,
        dataset=dataset,
        base_checkpoint=checkpoints / "maia2.pt",
        enrichment_checkpoint=checkpoints / "enrichment.pt",
        prototype_initialization=None,
        device=device,
    )


def _scoped_policy(base_policy, scope, torch, policy_logits):
    """Wrap Maia with the requested trainable policy layers and personal embedding."""
    backbone = base_policy.backbone
    embedding = base_policy.player_embedding
    backbone.requires_grad_(False)
    embedding.requires_grad_(True)
    if scope == "embedding":
        return base_policy
    if scope not in ("policy_head", "full_policy"):
        raise ValueError(f"Unknown Maia fine-tuning scope: {scope}")
    backbone.fc_1.requires_grad_(True)
    if scope == "full_policy":
        for module in (backbone.chess_cnn, backbone.to_patch_embedding,
                       backbone.transformer, backbone.last_ln):
            module.requires_grad_(True)
        backbone.pos_embedding.requires_grad_(True)

    class TrainablePolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.player_embedding = embedding
            self.scope = scope

        def train(self, mode: bool = True):
            super().train(mode)
            if self.scope == "policy_head":
                # Keep pretrained batch-norm statistics and dropout behavior frozen.
                self.backbone.eval()
            else:
                # Train policy weights with dropout, but preserve pretrained BN statistics.
                self.backbone.train(mode)
                for module in self.backbone.modules():
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                        module.eval()
            self.player_embedding.train(mode)
            return self

        def forward(self, boards, player_indices):
            personal = self.player_embedding(player_indices)
            return policy_logits(self.backbone, boards, personal, personal)

    return TrainablePolicy()


def _optimizer_groups(policy, embedding_lr, head_lr, trunk_lr):
    """Use a discriminative low learning rate for pretrained network weights."""
    groups = [{"params": [policy.player_embedding.weight], "lr": embedding_lr}]
    head, trunk = [], []
    for name, parameter in policy.backbone.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("fc_1."):
            head.append(parameter)
        else:
            trunk.append(parameter)
    if head:
        groups.append({"params": head, "lr": head_lr, "weight_decay": 0.001})
    if trunk:
        groups.append({"params": trunk, "lr": trunk_lr, "weight_decay": 0.01})
    return groups


def _copy_parameters(policy, saved, torch):
    named = dict(policy.backbone.named_parameters())
    with torch.no_grad():
        for name, value in saved.items():
            named[name].copy_(value.to(named[name].device))


def _trial_configs():
    """Return a broader, validation-only grid with conservative pretrained LRs."""
    configs = [
        {"scope": scope, "learning_rate": learning_rate,
         "head_learning_rate": head_lr, "trunk_learning_rate": trunk_lr,
         "anchor_weight": anchor}
        for scope, rates in (
            ("embedding", [(0.003, 0.0, 0.0), (0.01, 0.0, 0.0)]),
            ("policy_head", [(0.003, 1e-5, 0.0), (0.003, 3e-5, 0.0),
                             (0.01, 1e-5, 0.0), (0.01, 3e-5, 0.0)]),
        )
        for learning_rate, head_lr, trunk_lr in rates
        for anchor in (0.0, 0.01)
    ]
    # Sweep embedding adaptation rate and anchoring for full-network updates.
    configs.extend(
        {"scope": "full_policy", "learning_rate": learning_rate,
         "head_learning_rate": 1e-5, "trunk_learning_rate": 1e-6,
         "anchor_weight": anchor}
        for learning_rate in (1e-3, 3e-3, 1e-2)
        for anchor in (0.0, 0.001, 0.01, 0.05)
    )
    # Add a small second sweep over pretrained head/trunk learning rates.
    configs.extend(
        {"scope": "full_policy", "learning_rate": 3e-3,
         "head_learning_rate": head_lr, "trunk_learning_rate": trunk_lr,
         "anchor_weight": 0.01}
        for head_lr, trunk_lr in ((3e-6, 3e-7), (3e-5, 3e-6), (1e-4, 1e-5))
    )
    return configs


def _adaptation_step(policy, optimizer, batch, device, xm, F):
    optimizer.zero_grad(set_to_none=True)
    logits = policy(batch["boards"], batch["player_indices"])
    loss = F.cross_entropy(logits, batch["labels"])
    loss.backward()
    _optimizer_step(optimizer, device, xm)
    return loss


def _benchmark_device(name, device, xm, dataset, checkpoints, prefix, make_policy,
                      cache, to_torch, torch, F, policy_logits):
    """Measure full-policy adaptation after warm-up; exclude XLA compile."""
    base_policy = _make_policy(dataset, checkpoints, device, make_policy, prefix)
    policy = _scoped_policy(base_policy, "full_policy", torch, policy_logits)
    policy.train()
    batch_rows = cache.sample([dataset.players[0]], prefix=prefix, rows_per_player=64,
                              seed=91, update=0)
    batch = to_torch(batch_rows, device)
    optimizer = torch.optim.Adam(
        _optimizer_groups(policy, embedding_lr=3e-4, head_lr=1e-5, trunk_lr=1e-6),
        weight_decay=0.0,
    )

    try:
        for _ in range(2):
            _adaptation_step(policy, optimizer, batch, device, xm, F)
        _sync(device, torch, xm)
        samples = []
        for _ in range(4):
            _sync(device, torch, xm)
            start = time.perf_counter()
            loss = _adaptation_step(policy, optimizer, batch, device, xm, F)
            _sync(device, torch, xm)
            float(loss.detach().cpu())
            samples.append(time.perf_counter() - start)
        return statistics.median(samples)
    finally:
        del policy, batch, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()


def select_device(requested, dataset, checkpoints, prefix, make_policy, cache,
                  to_torch, torch, F, policy_logits):
    candidates = _device_candidates(torch, requested)
    if len(candidates) == 1:
        return candidates[0]
    results = []
    for name, device, xm in candidates:
        try:
            seconds = _benchmark_device(name, device, xm, dataset, checkpoints,
                                        prefix, make_policy, cache, to_torch, torch, F,
                                        policy_logits)
            print(f"Maia adaptation benchmark {name}: {seconds * 1000:.1f} ms / 64 positions")
            results.append((seconds, name, device, xm))
        except Exception as exc:  # noqa: BLE001 - skip accelerators that fail a real probe.
            print(f"Skipping {name} Maia benchmark: {exc}")
    if not results:
        raise RuntimeError("No available device could run Maia adaptation")
    _, name, device, xm = min(results, key=lambda result: result[0])
    print(f"Selected fastest Maia device: {name}")
    return name, device, xm


def _metric(policy, examples, move_to_index, device, torch, F, chess,
            board_to_tensor, legal_move_mask, batch_size=128):
    if not examples:
        return {"positions": 0, "top1_accuracy": None, "top3_accuracy": None,
                "mrr": None, "mean_log_loss": None}
    policy.eval()
    total_top1 = total_top3 = total_mrr = total_loss = 0.0
    player_index = torch.zeros(1, dtype=torch.long, device=device)
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            rows = examples[start:start + batch_size]
            boards, targets, masks = [], [], []
            for fen, uci in rows:
                board = chess.Board(fen)
                boards.append(board_to_tensor(board))
                targets.append(move_to_index[uci])
                masks.append(legal_move_mask(board, move_to_index))
            board_tensor = torch.stack(boards).to(device)
            target_tensor = torch.tensor(targets, dtype=torch.long, device=device)
            mask_tensor = torch.stack(masks).to(device).bool()
            indices = player_index.expand(len(rows))
            logits = policy(board_tensor, indices).masked_fill(~mask_tensor, -torch.inf)
            log_probs = F.log_softmax(logits, dim=-1)
            ranking = logits.argsort(dim=-1, descending=True)
            actual_rank = (ranking == target_tensor[:, None]).nonzero()[:, 1] + 1
            total_top1 += int((actual_rank == 1).sum().item())
            total_top3 += int((actual_rank <= 3).sum().item())
            total_mrr += float((1.0 / actual_rank.float()).sum().item())
            total_loss += float((-log_probs.gather(1, target_tensor[:, None]).sum()).item())
    count = len(examples)
    policy.train()
    return {"positions": count,
            "top1_accuracy": round(total_top1 / count, 4),
            "top3_accuracy": round(total_top3 / count, 4),
            "mrr": round(total_mrr / count, 4),
            "mean_log_loss": round(total_loss / count, 4)}


def _train_trial(policy, cache, player, train_count, validation_examples,
                 move_to_index, device, xm, args, trial_index, lr, head_lr, trunk_lr, anchor,
                 prefix, torch, F, to_torch, chess, board_to_tensor, legal_move_mask):
    policy.train()
    initial = policy.player_embedding.weight.detach().clone()
    optimizer = torch.optim.Adam(
        _optimizer_groups(policy, embedding_lr=lr, head_lr=head_lr, trunk_lr=trunk_lr),
        weight_decay=0.0,
    )
    initial_parameters = {
        name: parameter.detach().cpu().clone()
        for name, parameter in policy.backbone.named_parameters()
        if parameter.requires_grad
    }
    rows_per_step = min(args.batch_size, max(1, min(prefix, train_count)))
    best_weights = initial.clone()
    best_parameters = {name: value.clone() for name, value in initial_parameters.items()}
    best_update = 0
    best_metrics = _metric(policy, validation_examples, move_to_index, device, torch, F,
                           chess, board_to_tensor, legal_move_mask, args.eval_batch_size)
    best_rank = (best_metrics["mean_log_loss"], -best_metrics["top1_accuracy"])
    stale = 0
    validation_every = max(1, args.validate_every)
    for update in range(args.max_updates):
        rows = cache.sample([player], prefix=prefix, rows_per_player=rows_per_step,
                            seed=args.seed + trial_index * 101, update=update)
        batch = to_torch(rows, device)
        optimizer.zero_grad(set_to_none=True)
        logits = policy(batch["boards"], batch["player_indices"])
        loss = F.cross_entropy(logits, batch["labels"])
        if anchor:
            loss = loss + anchor * (policy.player_embedding.weight - initial).square().sum()
        loss.backward()
        _optimizer_step(optimizer, device, xm)
        if (update + 1) % validation_every == 0 or update + 1 == args.max_updates:
            _sync(device, torch, xm)
            metrics = _metric(policy, validation_examples, move_to_index, device,
                              torch, F, chess, board_to_tensor, legal_move_mask,
                              args.eval_batch_size)
            rank = (metrics["mean_log_loss"], -metrics["top1_accuracy"])
            print(f"  Maia trial {trial_index}/{args.trial_count} update {update + 1}/{args.max_updates}: "
                  f"validation top1={metrics['top1_accuracy']:.1%}, "
                  f"logloss={metrics['mean_log_loss']:.4f}", flush=True)
            if rank < best_rank:
                best_rank, best_metrics = rank, metrics
                best_weights = policy.player_embedding.weight.detach().clone()
                best_parameters = {
                    name: parameter.detach().cpu().clone()
                    for name, parameter in policy.backbone.named_parameters()
                    if parameter.requires_grad
                }
                best_update = update + 1
                stale = 0
            else:
                stale += 1
            if stale >= args.patience_checks:
                print("  Early stop: validation stopped improving.")
                break
    with torch.no_grad():
        policy.player_embedding.weight.copy_(best_weights)
    _copy_parameters(policy, best_parameters, torch)
    return best_weights.detach().clone(), best_metrics, best_update, best_parameters


def _fit_all_games(policy, cache, player, total_positions, prefix, updates,
                   learning_rate, head_learning_rate, trunk_learning_rate, anchor_weight, args,
                   torch, F, to_torch, device, xm):
    """Refit the final deliverable on every game after holdout scoring is complete."""
    policy.train()
    initial = policy.player_embedding.weight.detach().clone()
    optimizer = torch.optim.Adam(
        _optimizer_groups(policy, embedding_lr=learning_rate,
                          head_lr=head_learning_rate, trunk_lr=trunk_learning_rate),
        weight_decay=0.0,
    )
    rows_per_step = min(args.batch_size, max(1, min(prefix, total_positions)))
    for update in range(updates):
        rows = cache.sample([player], prefix=prefix, rows_per_player=rows_per_step,
                            seed=args.seed + 909, update=update)
        batch = to_torch(rows, device)
        optimizer.zero_grad(set_to_none=True)
        logits = policy(batch["boards"], batch["player_indices"])
        loss = F.cross_entropy(logits, batch["labels"])
        if anchor_weight:
            loss = loss + anchor_weight * (policy.player_embedding.weight - initial).square().sum()
        loss.backward()
        _optimizer_step(optimizer, device, xm)
        if (update + 1) % 10 == 0 or update + 1 == updates:
            _sync(device, torch, xm)
            print(f"All-games refit update {update + 1}/{updates}: "
                  f"loss={float(loss.detach().cpu()):.4f}", flush=True)
    return policy.player_embedding.weight.detach().clone()


def run(args):
    (torch, F, chess, make_policy, board_to_tensor, get_all_possible_moves,
     legal_move_mask, Dataset, PackedDataset, build_cache, to_torch,
     policy_logits) = _maia_imports()

    games = read_games(args.pgn, args.username)
    if len(games) <= args.holdout_games + args.validation_games:
        raise ValueError(
            f"Found {len(games)} valid games; need more than holdout ({args.holdout_games}) "
            f"plus validation ({args.validation_games})."
        )
    train_games, validation_games, heldout_games = chronological_split(
        games, args.validation_games, args.holdout_games
    )
    train_examples = positions(train_games)
    validation_examples = positions(validation_games)
    heldout_examples = positions(heldout_games)
    if len(train_examples) < 50 or not validation_examples or not heldout_examples:
        raise ValueError("Not enough target-player decisions for train/validation/holdout splits")
    rating = _target_rating(train_games, args.username)
    print(f"Chronological Maia split: {len(train_games)} train / {len(validation_games)} validation / "
          f"{len(heldout_games)} held out games; player rating hint {rating}.")
    print(f"Target-player decisions: {len(train_examples):,} train, "
          f"{len(validation_examples):,} validation, {len(heldout_examples):,} held out.")

    work_dir = args.work_dir
    dataset_root = work_dir / "personal_dataset"
    cache_root = work_dir / "personal_cache"
    _write_dataset(dataset_root, args.username, rating, {
        "train": train_examples, "validation": validation_examples, "test": heldout_examples
    })
    build_cache(dataset_root, cache_root, splits=("train",), workers=1)
    dataset = Dataset(dataset_root)
    cache = PackedDataset(cache_root)
    prefix = next((value for value in PREFIXES if value >= min(len(train_examples), PREFIXES[-1])), PREFIXES[-1])
    if len(train_examples) > PREFIXES[-1]:
        prefix = PREFIXES[-1]
    device_name, device, xm = select_device(
        args.device, dataset, args.checkpoint_dir, prefix, make_policy, cache,
        to_torch, torch, F, policy_logits
    )
    batch_size = args.batch_size
    if batch_size < 1:
        if args.scope in ("full_policy", "auto"):
            batch_size = 64 if device.type == "cuda" else 32 if device.type == "xla" else 16
        else:
            batch_size = 512 if device.type == "cuda" else 256 if device.type == "xla" else 128
    args.batch_size = batch_size
    move_list = get_all_possible_moves()
    move_to_index = {move: index for index, move in enumerate(move_list)}
    base_policy = _make_policy(dataset, args.checkpoint_dir, device, make_policy, prefix)
    initial_weights = base_policy.player_embedding.weight.detach().clone()
    initial_backbone_state = {
        name: value.detach().cpu().clone()
        for name, value in base_policy.backbone.state_dict().items()
    }
    baseline_validation = _metric(base_policy, validation_examples, move_to_index, device,
                                  torch, F, chess, board_to_tensor, legal_move_mask,
                                  args.eval_batch_size)
    # The default full-policy grid has 15 candidates: three embedding LRs,
    # four anchor strengths, plus three backbone head/trunk LR variants.
    configs = _trial_configs()
    if args.scope != "auto":
        configs = [config for config in configs if config["scope"] == args.scope]
    if not configs:
        raise ValueError(f"No trial configurations for scope {args.scope}")
    args.trial_count = len(configs)
    print(f"Hyperparameter search: {len(configs)} {args.scope} trials; "
          f"max {args.max_updates} updates/trial, validation every {args.validate_every} updates, "
          f"early-stop patience {args.patience_checks} checks.", flush=True)
    best_trial = None
    trials = []
    started = time.perf_counter()
    for trial_number, config in enumerate(configs, start=1):
        base_policy.backbone.load_state_dict(initial_backbone_state, strict=True)
        with torch.no_grad():
            base_policy.player_embedding.weight.copy_(initial_weights)
        trial_policy = _scoped_policy(base_policy, config["scope"], torch, policy_logits)
        tuned_weights, validation_metrics, selected_updates, tuned_parameters = _train_trial(
            trial_policy, cache, args.username, len(train_examples), validation_examples,
            move_to_index, device, xm, args, trial_number,
            config["learning_rate"], config["head_learning_rate"],
            config["trunk_learning_rate"], config["anchor_weight"], prefix,
            torch, F, to_torch, chess, board_to_tensor, legal_move_mask
        )
        trial = {**config, "selected_updates": selected_updates,
                 "validation": validation_metrics}
        trials.append(trial)
        rank = (validation_metrics["mean_log_loss"], -validation_metrics["top1_accuracy"])
        if best_trial is None or rank < best_trial[0]:
            best_trial = (rank, tuned_weights, tuned_parameters, trial)
    tuning_elapsed = time.perf_counter() - started
    best_weights, best_parameters, chosen = best_trial[1], best_trial[2], best_trial[3]
    base_policy.backbone.load_state_dict(initial_backbone_state, strict=True)
    with torch.no_grad():
        base_policy.player_embedding.weight.copy_(best_weights)
    evaluation_policy = _scoped_policy(base_policy, chosen["scope"], torch, policy_logits)
    _copy_parameters(evaluation_policy, best_parameters, torch)
    # First score the validation-selected model on the untouched holdout.
    heldout_baseline = _metric(
        _make_policy(dataset, args.checkpoint_dir, device, make_policy, prefix),
        heldout_examples, move_to_index, device, torch, F, chess,
        board_to_tensor, legal_move_mask, args.eval_batch_size
    )
    heldout_adapted = _metric(evaluation_policy, heldout_examples, move_to_index, device,
                              torch, F, chess, board_to_tensor, legal_move_mask,
                              args.eval_batch_size)
    validation_adapted = chosen["validation"]
    evaluation_weights = best_weights.detach().cpu().clone()
    evaluation_parameters = {name: value.detach().cpu().clone()
                             for name, value in best_parameters.items()}

    # Once model selection and holdout reporting are complete, refit the final
    # deliverable on every account game. Holdout metrics above remain an honest
    # estimate for the selected pre-refit adapter, not for this all-data artifact.
    all_examples = train_examples + validation_examples + heldout_examples
    all_dataset_root = work_dir / "all_games_dataset"
    all_cache_root = work_dir / "all_games_cache"
    _write_dataset(all_dataset_root, args.username, rating, {"train": all_examples})
    build_cache(all_dataset_root, all_cache_root, splits=("train",), workers=1)
    all_dataset = Dataset(all_dataset_root)
    all_cache = PackedDataset(all_cache_root)
    all_prefix = max(1, len(all_examples))
    final_base_policy = _make_policy(all_dataset, args.checkpoint_dir, device,
                                     make_policy, all_prefix)
    final_policy = _scoped_policy(final_base_policy, chosen["scope"], torch, policy_logits)
    final_updates = max(1, chosen["selected_updates"])
    final_started = time.perf_counter()
    final_weights = _fit_all_games(
        final_policy, all_cache, args.username, len(all_examples), all_prefix,
        final_updates, chosen["learning_rate"], chosen["head_learning_rate"],
        chosen["trunk_learning_rate"], chosen["anchor_weight"], args,
        torch, F, to_torch, device, xm
    )
    final_refit_elapsed = time.perf_counter() - final_started
    elapsed = tuning_elapsed + final_refit_elapsed

    trainable_parameter_count = 128 + sum(
        parameter.numel() for parameter in evaluation_policy.backbone.parameters()
        if parameter.requires_grad
    )
    report = {
        "model": "Maia4All-Strength personalized Maia2 with selective full-policy fine-tuning",
        "username": args.username,
        "rating_hint": rating,
        "device": device_name,
        "training_games": len(train_games),
        "validation_games": len(validation_games),
        "heldout_games": len(heldout_games),
        "training_positions": len(train_examples),
        "validation_positions": len(validation_examples),
        "heldout_positions": len(heldout_examples),
        "validation_baseline": baseline_validation,
        "validation_personalized": validation_adapted,
        "heldout_baseline": heldout_baseline,
        "heldout_personalized": heldout_adapted,
        "evaluation_model": "best validation-selected adapter before all-games refit",
        "selected_hyperparameters": {"scope": chosen["scope"],
                                     "embedding_learning_rate": chosen["learning_rate"],
                                     "policy_head_learning_rate": chosen["head_learning_rate"],
                                     "trunk_learning_rate": chosen["trunk_learning_rate"],
                                     "anchor_weight": chosen["anchor_weight"],
                                     "selected_updates": chosen["selected_updates"]},
        "validation_trials": trials,
        "hyperparameter_search": {
            "candidate_count": len(configs),
            "embedding_learning_rates": sorted({c["learning_rate"] for c in configs}),
            "policy_head_learning_rates": sorted({c["head_learning_rate"] for c in configs}),
            "trunk_learning_rates": sorted({c["trunk_learning_rate"] for c in configs}),
            "anchor_weights": sorted({c["anchor_weight"] for c in configs}),
        },
        "max_updates_per_trial": args.max_updates,
        "batch_size": args.batch_size,
        "elapsed_seconds": round(elapsed, 2),
        "all_games_refit": {
            "games": len(games),
            "positions_available": len(all_examples),
            "updates": final_updates,
            "seconds": round(final_refit_elapsed, 2),
            "artifact_uses_holdout_games": True,
        },
        "holdout_policy": "newest whole games scored before final refit; never used for tuning",
        "trainable_scope": chosen["scope"],
        "trainable_parameters": trainable_parameter_count,
        "notes": "Full-policy mode updates the move CNN, transformer, final move head, and player embedding; "
                 "the unused auxiliary heads and Elo table remain frozen, and BN running statistics are fixed. "
                 "Held-out metrics apply to the evaluation adapter, not the final all-games refit.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_out = args.output_dir / "maia_personal.pt"
    evaluation_model_out = args.output_dir / "maia_personal_eval.pt"
    report_out = args.output_dir / "evaluation.json"

    def save_adapter(path, embedding, policy_parameters, fit_scope):
        parameter_state = {
            name: value.detach().cpu() for name, value in policy_parameters.items()
        }
        torch.save({
            "format": "maia4all-personal-model-v3",
            "method": "Maia4All-Strength",
            "username": args.username,
            "rating_hint": rating,
            "player_embedding": embedding.detach().cpu(),
            "policy_parameters": parameter_state,
            "base_checkpoint": "maia2.pt",
            "enrichment_checkpoint": "enrichment.pt",
            "selected_hyperparameters": report["selected_hyperparameters"],
            "fit_scope": fit_scope,
        }, path)

    final_parameters = {
        name: parameter.detach()
        for name, parameter in final_policy.backbone.named_parameters()
        if parameter.requires_grad
    }
    save_adapter(model_out, final_weights, final_parameters,
                 "all account games after holdout evaluation")
    save_adapter(evaluation_model_out, evaluation_weights, evaluation_parameters,
                 "training games only; validation selected; holdout untouched")
    report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Validation Maia top-1: baseline {baseline_validation['top1_accuracy']:.1%}; "
          f"personalized {validation_adapted['top1_accuracy']:.1%}")
    print(f"Held-out Maia top-1: baseline {heldout_baseline['top1_accuracy']:.1%}; "
          f"personalized {heldout_adapted['top1_accuracy']:.1%}")
    print(f"Final artifact refit on all {len(games)} games "
          f"({len(all_examples):,} target moves) after holdout scoring.")
    print(f"Saved {model_out}, {evaluation_model_out}, and {report_out}; "
          f"total tuning/refit time {elapsed / 60:.1f} min.")
    print("Held-out metrics are not an evaluation of the final all-games artifact, since it now includes those games.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgn", type=Path, required=True)
    parser.add_argument("--username", default="Uchihamadara_169")
    parser.add_argument("--checkpoint-dir", type=Path, required=True,
                        help="Directory containing official Maia4All maia2.pt and enrichment.pt")
    parser.add_argument("--work-dir", type=Path, default=Path("chess_imitation/maia_work"))
    parser.add_argument("--output-dir", type=Path, default=Path("chess_imitation/maia_output"))
    parser.add_argument("--holdout-games", type=int, default=10)
    parser.add_argument("--validation-games", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "xla"), default="auto")
    parser.add_argument("--scope", choices=("full_policy", "policy_head", "embedding", "auto"),
                        default="full_policy",
                        help="Default full_policy tunes the move-policy network with low LRs; auto compares scopes")
    parser.add_argument("--batch-size", type=int, default=0,
                        help="0 picks a conservative device-specific batch size")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--max-updates", type=int, default=600)
    parser.add_argument("--validate-every", type=int, default=10)
    parser.add_argument("--patience-checks", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.holdout_games < 1 or args.validation_games < 1:
        parser.error("holdout-games and validation-games must both be at least one")
    if args.max_updates < 1 or args.validate_every < 1 or args.patience_checks < 1:
        parser.error("max-updates, validate-every, and patience-checks must be positive")
    if args.batch_size < 0 or args.eval_batch_size < 1:
        parser.error("batch-size must be nonnegative and eval-batch-size positive")
    if not args.pgn.is_file():
        parser.error(f"PGN file not found: {args.pgn}")
    if not (args.checkpoint_dir / "maia2.pt").is_file() or not (args.checkpoint_dir / "enrichment.pt").is_file():
        parser.error("checkpoint-dir must contain maia2.pt and enrichment.pt from Maia4All")
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Maia personalization failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
