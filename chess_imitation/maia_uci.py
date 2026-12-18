#!/usr/bin/env python3
"""UCI adapter for a Maia4All personalized model artifact."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import chess
    import chess.engine  # ensure python-chess UCI-related constants are present
    import torch
    from maia4all.checkpoints import load_enrichment
    from maia4all.chess_utils import board_to_tensor, get_all_possible_moves
    from maia4all.personalization import PersonalizedPolicy
except ImportError as exc:
    raise SystemExit(
        "Install python-chess, PyTorch, and the Maia4All source package first; "
        "see chess_imitation/Colab_Train.ipynb."
    ) from exc


def _device(name: str):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0"), None
        try:
            import torch_xla.core.xla_model as xm
            return xm.xla_device(), xm
        except Exception:  # noqa: BLE001 - XLA is an optional accelerator.
            return torch.device("cpu"), None
    if name == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        return torch.device("cuda:0"), None
    if name == "xla":
        import torch_xla.core.xla_model as xm
        return xm.xla_device(), xm
    return torch.device("cpu"), None


class MaiaPersonalUCI:
    def __init__(self, model_path: Path, checkpoint_dir: Path, device_name: str):
        device, self.xm = _device(device_name)
        payload = torch.load(model_path, map_location="cpu", weights_only=True)
        if payload.get("format") not in {
            "maia4all-personal-embedding-v1",
            "maia4all-personal-model-v2",
            "maia4all-personal-model-v3",
        }:
            raise ValueError("Unsupported Maia personalization artifact")
        embedding = payload.get("player_embedding")
        if not torch.is_tensor(embedding) or embedding.shape != (1, 128):
            raise ValueError("Personal model must contain one 128-dimensional embedding")
        enriched = load_enrichment(checkpoint_dir / "enrichment.pt", device)
        parameter_state = payload.get("policy_parameters")
        if parameter_state is not None:
            if not isinstance(parameter_state, dict):
                raise ValueError("policy_parameters must be a named tensor dictionary")
            named = dict(enriched.backbone.named_parameters())
            with torch.no_grad():
                for name, value in parameter_state.items():
                    if name not in named or not torch.is_tensor(value):
                        raise ValueError(f"Invalid personalized policy parameter: {name}")
                    if named[name].shape != value.shape:
                        raise ValueError(f"Shape mismatch for personalized parameter {name}")
                    named[name].copy_(value.to(device))
        head_state = payload.get("policy_head")
        if head_state is not None:
            if not isinstance(head_state, dict):
                raise ValueError("policy_head must be a state dictionary or null")
            enriched.backbone.fc_1.load_state_dict(head_state, strict=True)
        self.policy = PersonalizedPolicy(enriched.backbone, embedding.to(device))
        self.policy.eval()
        self.device = device
        self.player = payload.get("username", "personalized player")
        self.move_to_index = {move: index for index, move in enumerate(get_all_possible_moves())}
        self.board = chess.Board()

    def set_position(self, command: str):
        parts = command.split()
        start = parts.index("position") + 1
        if parts[start] == "startpos":
            board = chess.Board()
            index = start + 1
        elif parts[start] == "fen":
            fen_start = start + 1
            try:
                index = parts.index("moves", fen_start)
            except ValueError:
                index = len(parts)
            board = chess.Board(" ".join(parts[fen_start:index]))
        else:
            raise ValueError("position must use startpos or fen")
        if index < len(parts) and parts[index] == "moves":
            for move in parts[index + 1:]:
                board.push_uci(move)
        self.board = board

    @staticmethod
    def _mirror_move(move):
        return chess.Move(chess.square_mirror(move.from_square),
                          chess.square_mirror(move.to_square),
                          promotion=move.promotion)

    def choose(self):
        legal = list(self.board.legal_moves)
        if not legal:
            return None
        if self.board.turn == chess.WHITE:
            model_board = self.board
            model_moves = legal
            to_original = {model_move: original for model_move, original in zip(model_moves, legal)}
        else:
            model_board = self.board.mirror()
            model_moves = [self._mirror_move(move) for move in legal]
            to_original = {model_move: original for model_move, original in zip(model_moves, legal)}
        indices = [self.move_to_index[move.uci()] for move in model_moves]
        board_tensor = board_to_tensor(model_board).unsqueeze(0).to(self.device)
        player_index = torch.zeros(1, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            logits = self.policy(board_tensor, player_index)[0]
            if self.xm is not None:
                self.xm.mark_step()
            candidate_scores = logits[torch.tensor(indices, dtype=torch.long, device=self.device)]
            best_index = int(candidate_scores.argmax().item())
        return to_original[model_moves[best_index]]

    def run(self):
        print("id name Maia4All Personalized Human Move Model")
        print(f"id author {self.player}")
        print("uciok", flush=True)
        for raw in sys.stdin:
            command = raw.strip()
            if command == "isready":
                print("readyok", flush=True)
            elif command == "ucinewgame":
                self.board = chess.Board()
            elif command.startswith("position "):
                try:
                    self.set_position(command)
                except (ValueError, IndexError) as exc:
                    print(f"info string invalid position: {exc}", flush=True)
            elif command.startswith("go"):
                try:
                    move = self.choose()
                    print(f"bestmove {move.uci() if move else '0000'}", flush=True)
                except Exception as exc:  # noqa: BLE001 - keep the UCI process alive after a bad move.
                    print(f"info string Maia move selection failed: {exc}", flush=True)
                    fallback = next(iter(self.board.legal_moves), None)
                    print(f"bestmove {fallback.uci() if fallback else '0000'}", flush=True)
            elif command == "quit":
                break
            elif command == "stop":
                continue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="maia_personal.pt downloaded from Colab")
    parser.add_argument("--checkpoint-dir", type=Path, required=True,
                        help="Directory containing Maia4All enrichment.pt")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "xla"), default="auto")
    args = parser.parse_args()
    MaiaPersonalUCI(args.model, args.checkpoint_dir, args.device).run()


if __name__ == "__main__":
    main()
