#!/usr/bin/env python3
"""Fine-tune a base Maia net on one player's games, using the Maia-chess
training stack (TFProcess / ChunkParser from CSSLab/maia-chess, vendored).

Flow:
  1. build lc0-v4 datasets from `pgn_to_chunks.py`
  2. load base weights (maia-1100.pb.gz) into the TF model
     (replace_weights_v2 also un-scales the rule50 input weights)
  3. SGD fine-tune on the player's moves (policy = the move they played,
     value = the game result)
  4. export the result as a standard lc0 .pb.gz network (works with `lc0`
     exactly like the stock Maia models, `go nodes 1`)

Usage:
  .venv/bin/python chess_bot/fine_tune.py \
      --base chess_bot/models/base/maia-1100.pb.gz \
      --data chess_bot/data/processed \
      --out chess_bot/models/finetuned/uchihamadara_169.pb.gz
"""

import argparse
import glob
import gzip
import multiprocessing
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))


class FileDataSrc:
    """Yield gzipped chunk files forever (recycles when exhausted)."""

    def __init__(self, chunks):
        self.chunks = []
        self.done = list(chunks)

    def next(self):
        if not self.chunks:
            self.chunks, self.done = self.done, self.chunks
            random.shuffle(self.chunks)
        if not self.chunks:
            return None
        while self.chunks:
            filename = self.chunks.pop()
            try:
                with gzip.open(filename, "rb") as chunk_file:
                    self.done.append(filename)
                    return chunk_file.read()
            except Exception as e:
                print(f"failed to read chunk {filename}: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base .pb.gz (e.g. models/base/maia-1100.pb.gz)")
    ap.add_argument("--data", required=True, help="processed data dir (contains chunks/train, chunks/val)")
    ap.add_argument("--out", required=True, help="output .pb.gz path")
    ap.add_argument("--name", default="finetune")
    ap.add_argument("--collection", default="player")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=256, help="multiple of 64 (ghost batch norm)")
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--shuffle-size", type=int, default=20000)
    ap.add_argument("--test-batches", type=int, default=10, help="val batches per evaluation")
    ap.add_argument("--test-steps", type=int, default=500)
    ap.add_argument("--checkpoint-steps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=1, help="chunk reader workers")
    ap.add_argument("--resume", action="store_true", help="resume from latest TF checkpoint in the run dir")
    args = ap.parse_args()

    if args.batch % 64 != 0:
        raise SystemExit("--batch must be a multiple of 64")

    # Fork after TF/OpenMP init deadlocks; spawn is what train_maia.py uses too.
    try:
        multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass

    import tensorflow as tf  # noqa: F401  (import before vendor modules)
    from maia_chess_backend.maia.chunkparser import ChunkParser
    from maia_chess_backend.maia.net import Net
    from maia_chess_backend.maia.tfprocess import TFProcess

    train_chunks = sorted(glob.glob(os.path.join(args.data, "chunks", "train", "*.gz")))
    val_chunks = sorted(glob.glob(os.path.join(args.data, "chunks", "val", "*.gz")))
    if not train_chunks or not val_chunks:
        raise SystemExit(f"no chunks under {args.data} - run pgn_to_chunks.py first")
    print(f"train chunks: {len(train_chunks)}  val chunks: {len(val_chunks)}")

    ChunkParser.BATCH_SIZE = args.batch

    train_parser = ChunkParser(
        FileDataSrc(train_chunks), shuffle_size=args.shuffle_size,
        sample=1, batch_size=args.batch, workers=args.workers,
    )
    train_dataset = tf.data.Dataset.from_generator(
        train_parser.parse,
        output_types=(tf.string, tf.string, tf.string, tf.string),
    ).map(ChunkParser.parse_function).prefetch(2)

    test_parser = ChunkParser(
        FileDataSrc(val_chunks), shuffle_size=1024,
        sample=1, batch_size=args.batch, workers=args.workers,
    )
    test_dataset = tf.data.Dataset.from_generator(
        test_parser.parse,
        output_types=(tf.string, tf.string, tf.string, tf.string),
    ).map(ChunkParser.parse_function).prefetch(2)

    cfg = {
        "gpu": 0,
        "model": {
            "filters": 64, "residual_blocks": 6, "se_ratio": 8,
            "policy": "convolution", "value": "wdl",
        },
        "training": {
            "precision": "single",
            "batch_size": args.batch,
            "total_steps": args.steps,
            "test_steps": args.test_steps,
            "train_avg_report_steps": 50,
            "checkpoint_steps": args.checkpoint_steps,
            "shuffle_size": args.shuffle_size,
            "lr_values": [args.lr, args.lr / 10, args.lr / 100],
            "lr_boundaries": [int(args.steps * 0.4), int(args.steps * 0.8)],
            "policy_loss_weight": 1.0,
            "value_loss_weight": 1.0,
            "mask_legal_moves": True,
            "q_ratio": 0,
        },
    }

    tfp = TFProcess(cfg, args.name, args.collection)
    # Keep checkpoints out of the repo root.
    tfp.root_dir = os.path.abspath(os.path.join(os.path.dirname(args.out), "..", "work", "checkpoints", args.name))
    os.makedirs(tfp.root_dir, exist_ok=True)
    tfp.init_v2(train_dataset, test_dataset)

    if args.resume:
        print("resuming from latest checkpoint")
        tfp.restore_v2()
    else:
        print(f"loading base weights from {args.base}")
        net = Net()
        net.parse_proto(args.base)
        weights = net.get_weights()
        tfp.replace_weights_v2(weights)  # handles rule50 input rescaling internally

    print(f"fine-tuning for {args.steps} steps (batch {args.batch})")
    tfp.process_loop_v2(args.batch, args.test_batches, batch_splits=1)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tfp.save_leelaz_weights_v2(args.out)
    size = os.path.getsize(args.out) / 1024**2
    print(f"wrote fine-tuned net -> {args.out} ({size:.2f} MB)")

    train_parser.shutdown()
    test_parser.shutdown()


if __name__ == "__main__":
    main()
