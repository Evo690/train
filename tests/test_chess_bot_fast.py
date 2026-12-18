import importlib.util
import tempfile
import unittest
from pathlib import Path

import chess
import chess.pgn

from chess_bot import train_fast


class FastTrainerTests(unittest.TestCase):
    def test_encode_samples_matches_all_legal_moves(self):
        board = chess.Board()
        records, vocabulary = train_fast.encode_samples([(board.fen(), "e2e4")])
        moves, label = records[0]
        self.assertEqual(len(moves), 20)
        self.assertEqual(len(moves[label]), train_fast.FEATURES_PER_MOVE)
        self.assertEqual(len(vocabulary), len(set(vocabulary)))
        self.assertIn("bias", vocabulary)
        self.assertEqual(list(board.legal_moves)[label].uci(), "e2e4")

    def test_reservoir_sample_keeps_only_target_decisions(self):
        game = chess.pgn.Game()
        game.headers["White"] = "Uchihamadara_169"
        game.headers["Black"] = "Opponent"
        board = game.board()
        node = game
        for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"):
            move = chess.Move.from_uci(uci)
            node = node.add_variation(move)
            board.push(move)
        with tempfile.TemporaryDirectory() as directory:
            pgn = Path(directory) / "train.pgn"
            with pgn.open("w", encoding="utf-8") as handle:
                print(game, file=handle)
            games, samples, total = train_fast.collect_samples(pgn, "Uchihamadara_169", 5, 2)
        self.assertEqual(len(games), 1)
        self.assertEqual(total, 3)
        self.assertEqual(len(samples), 2)
        for fen, uci in samples:
            self.assertTrue(chess.Board(fen).is_legal(chess.Move.from_uci(uci)))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional outside Colab")
    def test_single_batch_training_path(self):
        records, vocab = train_fast.encode_samples([(chess.Board().fen(), "e2e4")])
        weights, device, _ = train_fast.train_model(records, vocab, 1, 4, 0.01, 1, "cpu")
        self.assertEqual(device, "cpu")
        self.assertTrue(weights)


if __name__ == "__main__":
    unittest.main()
