#!/usr/bin/env python3
"""UCI-compatible wrapper: Stockfish strength control + learned move reranking."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

try:
    import chess
    import chess.engine
except ImportError as exc:
    raise SystemExit("Missing dependency. Install with: python -m pip install -r chess_imitation/requirements.txt") from exc

try:
    from .train import FEATURES, move_features, orient, score
except ImportError:  # direct execution: python chess_imitation/uci_bot.py
    from train import FEATURES, move_features, orient, score


class ImitationUCI:
    def __init__(self, model_path: Path, engine_path: str | None):
        model = json.loads(model_path.read_text(encoding="utf-8")) if model_path.is_file() else None
        self.weights = model.get("weights") if model and model.get("format") == "chess-imitation-ranker-v2" else None
        if self.weights is not None and len(self.weights) != FEATURES:
            raise ValueError("Model has an incompatible feature vector")
        self.rating = model.get("estimated_rating") if model else None
        self.board = chess.Board()
        self.engine_path = engine_path or shutil.which("stockfish")
        self.engine = None
        self.skill = max(0, min(20, round((self.rating - 700) / 100))) if self.rating else 5
        self.imitate = 70
        self.multipv = 8
        self.skill_override = False

    def open_engine(self):
        if self.engine is None and self.engine_path:
            self.engine = chess.engine.SimpleEngine.popen_uci(self.engine_path)
            self.engine.configure({"Threads": 1}) if "Threads" in self.engine.options else None
            self.configure_strength()

    def configure_strength(self):
        if self.engine is None:
            return
        opts = self.engine.options
        elo_configured = False
        if not self.skill_override and "UCI_LimitStrength" in opts and "UCI_Elo" in opts and self.rating:
            elo_opt = opts["UCI_Elo"]
            if int(elo_opt.min) <= int(self.rating) <= int(elo_opt.max):
                self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": int(self.rating)})
                elo_configured = True
        if not elo_configured and "Skill Level" in opts:
            options = {"Skill Level": max(0, min(20, self.skill))}
            if self.skill_override and "UCI_LimitStrength" in opts:
                options["UCI_LimitStrength"] = False
            self.engine.configure(options)
        elif not elo_configured and "UCI_LimitStrength" in opts and "UCI_Elo" in opts and self.rating:
            elo_opt = opts["UCI_Elo"]
            elo = max(int(elo_opt.min), min(int(elo_opt.max), int(self.rating)))
            self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
        if "MultiPV" in opts:
            maximum = int(opts["MultiPV"].max)
            self.engine.configure({"MultiPV": max(1, min(self.multipv, maximum))})

    def set_position(self, command: str):
        parts = command.split()
        try:
            start = parts.index("position") + 1
            if parts[start] == "startpos":
                board = chess.Board()
                index = start + 1
            elif parts[start] == "fen":
                fen_start = start + 1
                moves_index = parts.index("moves", fen_start) if "moves" in parts[fen_start:] else len(parts)
                board = chess.Board(" ".join(parts[fen_start:moves_index]))
                index = moves_index
            else:
                raise ValueError("position must use startpos or fen")
            if index < len(parts) and parts[index] == "moves":
                for uci in parts[index + 1:]:
                    board.push_uci(uci)
            self.board = board
        except (ValueError, IndexError) as exc:
            print(f"info string invalid position: {exc}", flush=True)

    def choose(self, command: str) -> chess.Move | None:
        legal = list(self.board.legal_moves)
        if not legal:
            return None
        if self.weights is None:
            # No learned adapter yet: preserve legal play and rely on Stockfish.
            policy = {move: 0.0 for move in legal}
        else:
            # Training positions were all normalized so the target player moves
            # from White's perspective. Mirror Black-to-move positions likewise.
            policy = {}
            for move in legal:
                policy_board, policy_move = orient(self.board, move, self.board.turn)
                policy[move] = score(self.weights, move_features(policy_board, policy_move))

        try:
            self.open_engine()
        except (OSError, chess.engine.EngineError) as exc:
            print(f"info string could not start Stockfish; using policy only: {exc}", flush=True)
            self.engine_path = None
            self.engine = None
        if self.engine is None:
            return max(legal, key=lambda move: policy[move])

        fields = command.split()
        limit = chess.engine.Limit(time=0.2)
        if "movetime" in fields:
            try:
                limit = chess.engine.Limit(time=max(0.03, int(fields[fields.index("movetime") + 1]) / 1000.0))
            except (ValueError, IndexError):
                pass
        else:
            clock_name = "wtime" if self.board.turn == chess.WHITE else "btime"
            inc_name = "winc" if self.board.turn == chess.WHITE else "binc"
            try:
                remaining = max(50, int(fields[fields.index(clock_name) + 1])) / 1000.0
                increment = int(fields[fields.index(inc_name) + 1]) / 1000.0 if inc_name in fields else 0.0
                limit = chess.engine.Limit(time=max(0.03, min(2.0, remaining / 35.0 + increment * 0.7)))
            except (ValueError, IndexError):
                pass
        try:
            infos = self.engine.analyse(self.board, limit, multipv=max(1, self.multipv))
        except chess.engine.EngineError as exc:
            print(f"info string Stockfish analysis failed: {exc}", flush=True)
            return max(legal, key=lambda move: policy[move])
        if isinstance(infos, dict):
            infos = [infos]
        engine_moves = []
        for info in infos:
            pv = info.get("pv")
            if pv and pv[0] in policy and pv[0] not in engine_moves:
                engine_moves.append(pv[0])
        if not engine_moves:
            return max(legal, key=lambda move: policy[move])

        policy_order = {m: rank for rank, m in enumerate(sorted(engine_moves, key=lambda m: policy[m], reverse=True))}
        engine_order = {m: rank for rank, m in enumerate(engine_moves)}
        denom = max(1, len(engine_moves) - 1)
        imitation_weight = self.imitate / 100.0
        # Rank fusion is deliberately transparent and tunable: lower values favor
        # Stockfish, higher values favor moves resembling the target's history.
        def combined(move):
            e = 1.0 - engine_order[move] / denom
            p = 1.0 - policy_order[move] / denom
            return (1.0 - imitation_weight) * e + imitation_weight * p
        return max(engine_moves, key=combined)

    def run(self):
        print("id name Chess.com Imitation (Stockfish + learned adapter)")
        print("id author Arena")
        print("option name ImitationWeight type spin default 70 min 0 max 100")
        print("option name SkillLevel type spin default 5 min 0 max 20")
        print("option name MultiPV type spin default 8 min 1 max 32")
        print("uciok", flush=True)
        for raw in sys.stdin:
            command = raw.strip()
            if command == "isready":
                print("readyok", flush=True)
            elif command == "ucinewgame":
                self.board = chess.Board()
            elif command.startswith("position "):
                self.set_position(command)
            elif command.startswith("setoption name "):
                bits = command.split()
                try:
                    name_index = bits.index("name") + 1
                    value_index = bits.index("value")
                    name = " ".join(bits[name_index:value_index])
                    value = int(bits[value_index + 1])
                    if name == "ImitationWeight":
                        self.imitate = max(0, min(100, value))
                    elif name == "SkillLevel":
                        self.skill = max(0, min(20, value))
                        self.skill_override = True
                        if self.engine:
                            self.configure_strength()
                    elif name == "MultiPV":
                        self.multipv = max(1, min(32, value))
                        if self.engine:
                            self.configure_strength()
                except (ValueError, IndexError):
                    pass
            elif command.startswith("go"):
                try:
                    move = self.choose(command)
                    print(f"bestmove {move.uci() if move else '0000'}", flush=True)
                except Exception as exc:
                    print(f"info string move selection failed: {exc}", flush=True)
                    fallback = next(iter(self.board.legal_moves), None)
                    print(f"bestmove {fallback.uci() if fallback else '0000'}", flush=True)
            elif command == "quit":
                break
            elif command == "stop":
                # Search is time-bounded; stop is accepted for UCI clients.
                continue
        if self.engine:
            self.engine.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("chess_imitation/model.json"))
    parser.add_argument("--stockfish", default=os.environ.get("STOCKFISH", ""), help="Stockfish executable path (or set STOCKFISH)")
    args = parser.parse_args()
    ImitationUCI(args.model, args.stockfish or None).run()


if __name__ == "__main__":
    main()
