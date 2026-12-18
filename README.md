# Player-style chess bot

This PR adds an **independent** player-style pipeline under [`chess_imitation/`](chess_imitation/README.md), alongside the existing `chess_bot/` implementation. The new pipeline uses a compact learned move reranker, offers Stockfish-backed UCI play, trains/evaluates in one GitHub workflow, and publishes a browser play page.

For a one-click Colab start, open [`chess_imitation/Colab_Train.ipynb`](chess_imitation/Colab_Train.ipynb). The trainer benchmarks NumPy CPU against available CUDA/XLA accelerators and picks the fastest backend.
