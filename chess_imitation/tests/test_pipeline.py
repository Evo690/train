import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
import chess.pgn
import numpy as np

from chess_imitation import train


def make_game(date, moves, white="Uchihamadara_169", black="Opponent"):
    game = chess.pgn.Game()
    game.headers["White"] = white
    game.headers["Black"] = black
    game.headers["UTCDate"] = date
    board = game.board()
    node = game
    for uci in moves.split():
        move = chess.Move.from_uci(uci)
        node = node.add_variation(move)
        board.push(move)
    return game


class IndependentPipelineTests(unittest.TestCase):
    def test_feature_layout_and_black_normalization(self):
        board = chess.Board()
        e4 = chess.Move.from_uci("e2e4")
        features = train.move_features(board, e4)
        self.assertEqual(len(features), train.FEATURES)
        self.assertEqual(features[12], 1.0)
        self.assertEqual(features[64 + 28], 1.0)
        self.assertEqual(features[148], 1.0)
        self.assertEqual(features[158 + 12], 1.0)
        self.assertEqual(features[542 + 28], 1.0)

        board.push_uci("e2e4")
        black_move = chess.Move.from_uci("e7e5")
        normalized_board, normalized_move = train.orient(board, black_move, chess.BLACK)
        self.assertEqual(normalized_board.turn, chess.WHITE)
        self.assertEqual(normalized_move.uci(), "e2e4")
        self.assertTrue(normalized_board.is_legal(normalized_move))

    def test_deduplicates_and_sorts_games_before_holdout(self):
        first = make_game("2025.01.01", "e2e4 e7e5 g1f3 b8c6")
        newest = make_game("2025.01.03", "d2d4 d7d5 c2c4 e7e6")
        unrelated = make_game("2025.01.04", "e2e4 e7e5", white="SomeoneElse")
        with tempfile.TemporaryDirectory() as tmp:
            pgn = Path(tmp) / "games.pgn"
            with pgn.open("w", encoding="utf-8") as output:
                for game in (newest, first, first, unrelated):
                    print(game, file=output, end="\n\n")
            loaded = train.read_games(pgn, "Uchihamadara_169")
        self.assertEqual(len(loaded), 2)
        self.assertEqual([row[0][0] for row in loaded], ["2025.01.01", "2025.01.03"])
        self.assertEqual(loaded[-1][1].headers["UTCDate"], "2025.01.03")

    def test_pairwise_batches_train_and_evaluate(self):
        board = chess.Board()
        examples = [(board.fen(), "e2e4"), (board.fen(), "d2d4")]
        pairs = train.build_pairs(examples, negatives_per_position=3, max_pairs=0, seed=2)
        self.assertEqual(pairs.shape, (6, train.FEATURES))
        weights, epochs_trained, best_epoch, validation_loss = train.train_pairs(
            pairs, epochs=2, batch_size=3, rate=0.02, seed=7, backend="numpy-cpu", device=None
        )
        self.assertEqual(len(weights), train.FEATURES)
        self.assertEqual((epochs_trained, best_epoch, validation_loss), (2, 2, None))
        metrics = train.evaluate(weights, examples)
        self.assertEqual(metrics["positions"], 2)
        self.assertGreaterEqual(metrics["top1_accuracy"], 0)
        self.assertLessEqual(metrics["top1_accuracy"], 1)

    def test_cli_writes_separate_chronological_holdout_report(self):
        import random
        from unittest.mock import patch

        def random_game(date, seed):
            game = chess.pgn.Game()
            game.headers["White"] = "Uchihamadara_169"
            game.headers["Black"] = "Opponent"
            game.headers["UTCDate"] = date
            board = game.board()
            node = game
            rng = random.Random(seed)
            for _ in range(32):
                if board.is_game_over():
                    break
                move = rng.choice(list(board.legal_moves))
                node = node.add_variation(move)
                board.push(move)
            return game

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pgn = root / "games.pgn"
            with pgn.open("w", encoding="utf-8") as output:
                for date, seed in (("2025.01.01", 1), ("2025.01.02", 2), ("2025.01.03", 3)):
                    print(random_game(date, seed), file=output, end="\n\n")
            model_path, report_path = root / "model.json", root / "report.json"
            argv = ["train.py", "--pgn", str(pgn), "--username", "Uchihamadara_169",
                    "--holdout-games", "1", "--epochs", "1", "--batch-size", "8",
                    "--negative-moves", "2", "--max-pairs", "40", "--device", "cpu",
                    "--output", str(model_path), "--report", str(report_path)]
            with patch("sys.argv", argv):
                self.assertEqual(train.main(), 0)
            model = __import__("json").loads(model_path.read_text())
            report = __import__("json").loads(report_path.read_text())
        self.assertEqual(model["format"], train.FORMAT)
        self.assertEqual(model["heldout_games"], 1)
        self.assertEqual(len(model["trainer"]["tuning_trials"]), 5)
        self.assertEqual(report["heldout_games"], 1)
        self.assertEqual(report["heldout"]["positions"], model["metrics"]["heldout"]["positions"])


if __name__ == "__main__":
    unittest.main()
