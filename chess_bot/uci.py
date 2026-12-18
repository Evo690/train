#!/usr/bin/env python3
"""UCI wrapper for style-cloned .pb.gz nets.

Makes the bot usable in any UCI GUI (Arena, Banksia, cutechess, lichess-bot's
engine config, ...):

  .venv/bin/python chess_bot/uci.py --net chess_bot/models/finetuned/uchihamadara_169.pb.gz

Play style is the raw policy argmax ("go nodes 1" in lc0 terms), exactly like
the official Maia bots on Lichess.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chess  # noqa: E402
import maia_net  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    net = maia_net.MaiaNet.load_pb(args.net)

    board = chess.Board()
    positions = [board.copy(stack=False)]

    while True:
        line = sys.stdin.readline()
        if not line:
            break
        cmd = line.strip()
        if cmd == "uci":
            print("id name Uchihamadara_169-style-bot")
            print("id author style-clone pipeline (Maia fine-tune)")
            print("option name Temperature type spin default 0 min 0 max 100")
            print("uciok")
        elif cmd == "isready":
            print("readyok")
        elif cmd == "ucinewgame":
            board = chess.Board()
            positions = [board.copy(stack=False)]
        elif cmd.startswith("position"):
            parts = cmd.split()
            if "startpos" in parts:
                board = chess.Board()
                moves = parts[parts.index("moves") + 1:] if "moves" in parts else []
            else:
                fen_parts = parts[1:parts.index("moves")] if "moves" in parts else parts[1:]
                board = chess.Board(" ".join(fen_parts))
                moves = parts[parts.index("moves") + 1:] if "moves" in parts else []
            positions = [board.copy(stack=False)]
            for u in moves:
                board.push(chess.Move.from_uci(u))
                positions.append(board.copy(stack=False))
        elif cmd.startswith("go"):
            mv = maia_net.best_move(positions, net, temperature=args.temperature)
            print(f"bestmove {mv.uci()}")
        elif cmd == "quit":
            break
        sys.stdout.flush()


if __name__ == "__main__":
    main()
