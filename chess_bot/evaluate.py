#!/usr/bin/env python3
"""Evaluate style-cloned nets on held-out games + head-to-head matches.

Part A - move prediction on the holdout games (the games kept out of training):
  top-1/3/5 accuracy on the player's actual moves, mean probability of the
  played move, negative log-likelihood, and how often each net agrees with
  the human move when the others don't.

Part B (optional, --match-games): the nets play each other, move chosen by
  policy argmax (the "go nodes 1" style of the original Maia bots), alternating
  colours.  Reports score + Elo estimate.

Usage:
  .venv/bin/python chess_bot/evaluate.py \
      --holdout chess_bot/data/processed/holdout_games.pgn \
      --player Uchihamadara_169 \
      --net "base=chess_bot/models/base/maia-1100.pb.gz" \
      --net "finetuned=chess_bot/models/finetuned/uchihamadara_169.pb.gz" \
      --match-games 40 --out chess_bot/results/eval.json
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import chess  # noqa: E402
import chess.pgn  # noqa: E402
import maia_net  # noqa: E402


def elo_diff(score, games):
    """Elo difference from a match score in [0,1] (draws = 0.5)."""
    s = max(min(score, 0.999), 0.001)
    return -400.0 * math.log10(1.0 / s - 1.0)


def load_holdout(path, player):
    games = []
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            games.append(game)
    return games


def eval_move_prediction(games, player, nets):
    stats = {name: {"top1": 0, "top3": 0, "top5": 0, "prob_sum": 0.0,
                    "nll": 0.0, "n": 0} for name in nets}
    agree = {name: 0 for name in nets}
    both = 0
    per_phase = {name: {} for name in nets}  # phase -> [top1, n]

    for game in games:
        w = game.headers.get("White", "").lower()
        b = game.headers.get("Black", "").lower()
        if player.lower() not in (w, b):
            continue
        result = game.headers.get("Result", "*")
        is_white = w == player.lower()
        board = game.board()
        positions = [board.copy(stack=False)]
        move_no = 0
        for move in game.mainline_moves():
            mover_is_player = board.turn == (chess.WHITE if is_white else chess.BLACK)
            if mover_is_player:
                phase = "opening" if move_no < 10 else ("middlegame" if move_no < 30 else "endgame")
                planes = maia_net.encode_position(positions).reshape(1, 112, 8, 8)
                played_idx = maia_net.move_to_index(move, board)
                human_top = {}
                for name, net in nets.items():
                    pol, _ = net.forward(planes)
                    probs = maia_net.policy_probabilities(pol[0], board)
                    ranked = sorted(probs, key=probs.get, reverse=True)
                    uci_ranked = [m.uci() for m in ranked]
                    played_uci = move.uci()
                    st = stats[name]
                    st["n"] += 1
                    if played_uci in uci_ranked[:1]:
                        st["top1"] += 1
                        agree[name] += 1
                    if played_uci in uci_ranked[:3]:
                        st["top3"] += 1
                    if played_uci in uci_ranked[:5]:
                        st["top5"] += 1
                    p = probs[move]
                    st["prob_sum"] += p
                    st["nll"] += -math.log(max(p, 1e-9))
                    ph = per_phase[name].setdefault(phase, [0, 0])
                    ph[1] += 1
                    if played_uci in uci_ranked[:1]:
                        ph[0] += 1
                    human_top[name] = uci_ranked[0] if uci_ranked else None
                if len(set(human_top.values())) == 1:
                    both += 1
            board.push(move)
            positions.append(board.copy(stack=False))
            move_no += 1

    out = {}
    for name, st in stats.items():
        n = max(1, st["n"])
        out[name] = {
            "positions": st["n"],
            "top1_accuracy": round(st["top1"] / n, 4),
            "top3_accuracy": round(st["top3"] / n, 4),
            "top5_accuracy": round(st["top5"] / n, 4),
            "mean_prob_of_played_move": round(st["prob_sum"] / n, 4),
            "nll": round(st["nll"] / n, 4),
            "per_phase_top1": {k: round(v[0] / max(1, v[1]), 4) for k, v in per_phase[name].items()},
        }
    return out, {"same_top1_between_nets": both}


def play_game(white, black, max_plies=300, temperature=0.0):
    board = chess.Board()
    positions = [board.copy(stack=False)]
    plies = 0
    while not board.is_game_over() and plies < max_plies:
        net = white if board.turn == chess.WHITE else black
        mv = maia_net.best_move(positions, net, temperature=temperature)
        board.push(mv)
        positions.append(board.copy(stack=False))
        plies += 1
    if board.is_checkmate():
        return 0.0 if board.turn == chess.WHITE else 1.0  # score for white
    return 0.5  # draw / adjudicated


def match(nets, games_per_pair, temperature=0.0):
    names = list(nets)
    results = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            score_a = 0.0
            for g in range(games_per_pair):
                if g % 2 == 0:
                    s = play_game(nets[a], nets[b], temperature=temperature)      # a as white
                else:
                    s = 1.0 - play_game(nets[b], nets[a], temperature=temperature)  # b as white
                score_a += s
                print(f"  {a} vs {b}: game {g + 1}/{games_per_pair} score_a={score_a:.1f}", flush=True)
            s = score_a / games_per_pair
            results[f"{a}_vs_{b}"] = {
                "games": games_per_pair,
                "score_first": round(s, 3),
                "elo_diff_first": round(elo_diff(s, games_per_pair), 1),
                "temperature": temperature,
                "note": ("deterministic argmax play repeats the same game per colour"
                         if temperature == 0 else f"policy sampling T={temperature}"),
            }
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--player", required=True)
    ap.add_argument("--net", action="append", required=True,
                    help="label=path/to/net.pb.gz (repeatable)")
    ap.add_argument("--match-games", type=int, default=0)
    ap.add_argument("--match-temperature", type=float, default=0.75,
                    help="sampling temperature for match play (0 = deterministic argmax; stats need > 0)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    nets = {}
    for spec in args.net:
        label, path = spec.split("=", 1)
        print(f"loading {label} <- {path}")
        nets[label] = maia_net.MaiaNet.load_pb(path)

    games = load_holdout(args.holdout, args.player)
    print(f"holdout: {len(games)} games")

    pred, extra = eval_move_prediction(games, args.player, nets)
    report = {"player": args.player, "holdout_games": len(games),
              "move_prediction": pred, "net_agreement": extra}

    print("\n=== Move prediction on held-out games ===")
    header = f"{'net':<12} {'top1':>7} {'top3':>7} {'top5':>7} {'P(played)':>10} {'nll':>7}"
    print(header)
    for name, st in pred.items():
        print(f"{name:<12} {st['top1_accuracy']:>7.3f} {st['top3_accuracy']:>7.3f} "
              f"{st['top5_accuracy']:>7.3f} {st['mean_prob_of_played_move']:>10.3f} {st['nll']:>7.3f}")
    for name, st in pred.items():
        print(f"  {name} per-phase top1: {st['per_phase_top1']}")

    if args.match_games > 0:
        print(f"\n=== Head-to-head ({args.match_games} games per pair, temperature {args.match_temperature}) ===")
        report["matches"] = match(nets, args.match_games, temperature=args.match_temperature)
        for k, v in report["matches"].items():
            print(f"  {k}: score={v['score_first']} elo_diff={v['elo_diff_first']}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nreport -> {args.out}")


if __name__ == "__main__":
    main()
