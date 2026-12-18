import unittest

import chess

from train import FEATURES, evaluate, move_features, oriented, train


class PipelineTests(unittest.TestCase):
    def test_feature_width_and_basic_move_signal(self):
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        features = move_features(board, move)
        self.assertEqual(len(features), FEATURES)
        self.assertEqual(features[chess.E2], 1.0)
        self.assertEqual(features[64 + chess.E4], 1.0)

    def test_black_positions_mirror_to_white_perspective(self):
        board = chess.Board()
        board.push_uci("e2e4")
        move = chess.Move.from_uci("e7e5")
        normalized_board, normalized_move = oriented(board, move, chess.BLACK)
        self.assertEqual(normalized_board.turn, chess.WHITE)
        self.assertEqual(normalized_move.uci(), "e2e4")
        self.assertTrue(normalized_board.is_legal(normalized_move))

    def test_pairwise_training_and_legal_move_metrics(self):
        board = chess.Board()
        legal = list(board.legal_moves)
        positions = [(board, legal[0], legal, 0), (board, legal[1], legal, 1)]
        weights, pair_count = train(positions, epochs=2, seed=1)
        self.assertEqual(len(weights), FEATURES)
        self.assertGreater(pair_count, 0)
        result = evaluate(weights, positions)
        self.assertEqual(result["positions"], 2)
        self.assertGreaterEqual(result["top1_accuracy"], 0.0)
        self.assertLessEqual(result["top1_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
