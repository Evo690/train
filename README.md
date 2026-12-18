# Player-style chess bot

This PR adds an **independent** player-style pipeline under [`chess_imitation/`](chess_imitation/README.md), alongside the existing `chess_bot/` implementation. It retains a compact move-ranker for the browser and adds a Maia4All-based Colab workflow that personalizes an open-source Maia2 model on a player's games.

For a one-click Colab start, open [`chess_imitation/Colab_Train.ipynb`](chess_imitation/Colab_Train.ipynb). It benchmarks Maia embedding-adaptation steps on available CPU, CUDA GPU, and optional PyTorch/XLA TPU devices, then selects the fastest measured option.
