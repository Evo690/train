#!/usr/bin/env python3
"""Play against the style-cloned bot in the terminal.

  .venv/bin/python chess_bot/play.py --net chess_bot/models/finetuned/uchihamadara_169.pb.gz
  .venv/bin/python chess_bot/play.py --net ... --black     (bot plays white)
  .venv/bin/python chess_bot/play.py --net ... --selfplay  (watch it play itself)

Enter moves in UCI (e2e4) or long algebraic (e4, Nf3, O-O).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chess  # noqa: E402
import maia_net  # noqa: E402


def parse_human_move(board, text):
    text = text.strip()
    for candidate in (text, text.replace("0", "O")):
        try:
            mv = chess.Move.from_uci(candidate)
            if mv in board.legal_moves:
                return mv
        except ValueError:
            pass
    try:
        return board.parse_san(text)
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", required=True, help=".pb.gz network")
    ap.add_argument("--white", action="store_true", help="you play white (bot plays black)")
    ap.add_argument("--selfplay", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    net = maia_net.MaiaNet.load_pb(args.net)
    board = chess.Board()
    positions = [board.copy(stack=False)]
    human_white = not args.black

    print(f"Loaded {args.net}")
    print("You are playing", "WHITE" if human_white else "BLACK", "(enter moves like e2e4 or Nf3, 'quit' to exit)\n")

    while not board.is_game_over():
        print(board.unicode(invert_color=True), "\n")
        bot_turn = (board.turn == chess.BLACK) if human_white else (board.turn == chess.WHITE)
        if args.selfplay:
            bot_turn = True
        if bot_turn:
            mv = maia_net.best_move(positions, net, temperature=args.temperature)
            print(f"bot plays: {mv.uci()} ({board.san(mv)})\n")
        else:
            text = input("your move> ").strip()
            if text.lower() in ("quit", "exit", "resign"):
                print("you resigned - bot wins")
                return
            mv = parse_human_move(board, text)
            if mv is None:
                print("illegal or unparsable move, try again")
                continue
        board.push(mv)
        positions.append(board.copy(stack=False))

    print(board.unicode(invert_color=True))
    print("result:", board.result())


if __name__ == "__main__":
    main()
