import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
import chess.pgn

spec = importlib.util.spec_from_file_location('bot', Path(__file__).resolve().parents[1] / 'chess_bot' / 'bot.py')
bot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bot)


def game(moves, white='Uchihamadara_169', black='Opponent'):
    g = chess.pgn.Game()
    g.headers['White'], g.headers['Black'] = white, black
    board = g.board()
    node = g
    for san in moves.split():
        move = board.parse_san(san)
        node = node.add_variation(move)
        board.push(move)
    return g


class ChessBotTests(unittest.TestCase):
    def test_only_player_moves_and_normalization(self):
        g = game('e4 e5 Nf3 Nc6', white='Other', black='UCHIHAMADARA_169')
        positions = list((b.fen(), m.uci()) for b, m in bot.positions(g, 'uchihamadara_169'))
        self.assertEqual([move for _, move in positions], ['e7e5', 'b8c6'])
        board = chess.Board()
        moves, probs = bot.distribution(board, {})
        self.assertEqual(len(moves), 20)
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertAlmostEqual(probs[0], 0.05)
        with self.assertRaises(ValueError):
            bot.distribution(board, {}, 0)

    def test_end_to_end_split_train_evaluate_play(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'games.pgn'
            games = [game('e4 e5 Nf3 Nc6'), game('d4 d5 c4 e6'),
                     game('c4 e5 Nc3 Nf6', white='Other', black='Uchihamadara_169'),
                     game('e4 c5 Nf3 d6'), game('e4 e5 Nf3 Nc6')]
            bot.save_games(source, games)
            split = root / 'split'
            model = root / 'model.json'
            with contextlib.redirect_stdout(io.StringIO()) as output:
                args = bot.parser().parse_args(['prepare', '--pgn', str(source), '--output', str(split), '--holdout', '0.25'])
                args.func(args)
                train = bot.read_games(split / 'train.pgn', bot.DEFAULT_USER)
                holdout = bot.read_games(split / 'holdout.pgn', bot.DEFAULT_USER)
                self.assertEqual((len(train), len(holdout)), (3, 1))
                self.assertFalse({str(g.mainline_moves()) for g in train} & {str(g.mainline_moves()) for g in holdout})
                args = bot.parser().parse_args(['train', '--train', str(split / 'train.pgn'), '--model', str(model), '--epochs', '2'])
                args.func(args)
                args = bot.parser().parse_args(['evaluate', '--pgn', str(split / 'holdout.pgn'), '--model', str(model)])
                args.func(args)
                with patch('builtins.input', side_effect=['quit']):
                    args = bot.parser().parse_args(['play', '--model', str(model), '--human', 'black'])
                    args.func(args)
            self.assertIn('Top-1 accuracy', output.getvalue())
            self.assertIn('model plays', output.getvalue())
            self.assertTrue(json.loads(model.read_text())['weights'])

    def test_downloader_and_url_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'games.pgn'
            responses = [{'archives': ['https://api.chess.com/pub/player/uchihamadara_169/games/2025/01']},
                         {'games': [{'pgn': str(game('e4 e5'))}]}]
            with patch.object(bot, 'fetch_json', side_effect=responses), patch.object(bot.time, 'sleep'):
                bot.download(bot.DEFAULT_USER, out)
            self.assertEqual(len(bot.read_games(out, bot.DEFAULT_USER)), 1)
            with patch.object(bot, 'fetch_json', return_value={'archives': ['https://evil.example/2025/01']}):
                with self.assertRaises(ValueError):
                    bot.download(bot.DEFAULT_USER, out)
            with self.assertRaises(ValueError):
                bot.download('../foo', out)

    def test_insufficient_games(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'one.pgn'
            bot.save_games(source, [game('e4 e5')])
            args = bot.parser().parse_args(['prepare', '--pgn', str(source)])
            with self.assertRaisesRegex(ValueError, 'at least two'):
                args.func(args)


if __name__ == '__main__':
    unittest.main()
