import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from chess_imitation.maia_finetune import _write_dataset, chronological_split


class MaiaPersonalizationSplitTests(unittest.TestCase):
    def test_latest_complete_games_are_validation_and_holdout(self):
        games = list(range(10))
        train, validation, holdout = chronological_split(games, validation_games=2, holdout_games=3)
        self.assertEqual(train, [0, 1, 2, 3, 4])
        self.assertEqual(validation, [5, 6])
        self.assertEqual(holdout, [7, 8, 9])
        self.assertFalse(set(holdout) & set(train))
        self.assertFalse(set(holdout) & set(validation))

    def test_refuses_to_consume_validation_or_holdout_for_training(self):
        with self.assertRaisesRegex(ValueError, "at least one training game"):
            chronological_split([0, 1, 2], validation_games=2, holdout_games=1)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "optional Maia dependency pyarrow not installed")
    def test_writes_single_player_maia_dataset_for_each_split(self):
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            _write_dataset(root, "player", 1500, {
                "train": [("fen-train", "e2e4")],
                "validation": [("fen-val", "d2d4")],
                "test": [("fen-test", "c2c4")],
            })
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual(manifest["players"], ["player"])
            self.assertEqual(manifest["player_elos"]["player"], 1500)
            self.assertEqual(set(manifest["splits"]), {"train", "validation", "test"})
            table = pq.read_table(root / "train.parquet")
            self.assertEqual(table.column("fen").to_pylist(), ["fen-train"])
            self.assertEqual(table.column("move").to_pylist(), ["e2e4"])


if __name__ == "__main__":
    unittest.main()
