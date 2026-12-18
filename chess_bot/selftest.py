#!/usr/bin/env python3
"""Round-trip self-test: our encoder + chunk writer vs the Maia repo's own
chunkparser, plus sanity predictions of the base maia-1100 net.

Run:  .venv/bin/python chess_bot/selftest.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chess  # noqa: E402
import maia_net  # noqa: E402


def make_game(moves_uci):
    board = chess.Board()
    positions = [board.copy(stack=False)]
    played = []
    for u in moves_uci:
        m = chess.Move.from_uci(u)
        assert m in board.legal_moves, f"{u} illegal in {board.fen()}"
        played.append(m)
        board.push(m)
        positions.append(board.copy(stack=False))
    return positions, played


def test_chunk_roundtrip():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
    from maia_net import RobustChunkParser
    from maia_chess_backend.maia.chunkparser import ChunkDataSrc

    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1"]
    positions, played = make_game(moves)
    # Train the "player" = white, so records at white's turns, result = white won.
    records = []
    for i, m in enumerate(played):
        if positions[i].turn == chess.WHITE:
            records.append(maia_net.pack_v4_record(positions[: i + 1], m, +1))

    parser = RobustChunkParser(ChunkDataSrc(records[::-1]), shuffle_size=1, workers=1, batch_size=len(records))
    batch = next(parser.parse())
    parser.shutdown()

    planes = np.frombuffer(batch[0], dtype=np.float32).reshape(len(records), 112, 64)
    probs = np.frombuffer(batch[1], dtype=np.int32).reshape(len(records), 1858)
    winner = np.frombuffer(batch[2], dtype=np.float32).reshape(len(records), 3)

    for k, (i, m) in enumerate([(i, m) for i, m in enumerate(played) if positions[i].turn == chess.WHITE]):
        expect = maia_net.encode_flat(positions[: i + 1], rule50_normalized=True)
        assert np.allclose(planes[k], expect, atol=1e-6), f"plane mismatch at record {k}"
        # probs come back as int32 view of the float32 -1/0/1 values
        p = probs[k].view(np.float32) if probs.dtype == np.int32 else probs[k]
        assert np.isclose(p[maia_net.move_to_index(m, positions[i])], 1.0), "played move not one-hot"
        assert (p >= -1).all() and len(set(p.tolist())) <= 3
        assert winner[k][0] == 1.0 and winner[k][2] == 0.0, f"bad winner encoding {winner[k]}"
    print(f"chunk round-trip OK ({len(records)} records x 112x64 planes vs ChunkParser)")


def test_history_and_repeat():
    # No repetition yet: 1.e4 e5 -> repetition planes all zero.
    moves = ["e2e4", "e7e5"]
    positions, _ = make_game(moves)
    enc = maia_net.encode_position(positions)
    assert enc[12].sum() == 0 and enc[25].sum() == 0, "spurious repetition flag"
    # True repetition: 1.Nf3 Nf6 2.Ng1 Ng8 puts the startpos on the board again.
    moves = ["g1f3", "g8f6", "f3g1", "f6g8"]
    positions, _ = make_game(moves)
    enc = maia_net.encode_position(positions)
    assert enc[12].all(), "current position (startpos again) should be flagged as a repeat"
    # And after 3.Nf3 Nf6 the position after 1...Nf6 recurs as the current one.
    moves = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6"]
    positions, _ = make_game(moves)
    enc = maia_net.encode_position(positions)
    assert enc[12].all(), "repetition plane not set for repeated position"
    print("history/repetition planes OK")


def test_black_frame():
    positions, played = make_game(["e2e4"])  # black to move
    enc = maia_net.encode_position(positions)
    # Black's pawns all sit on rank 7 -> mirrored frame places them on rank 2.
    ours_p = enc[0]
    assert ours_p.reshape(64)[chess.E2] and ours_p.reshape(64)[chess.D2], "black pawns not mirrored to rank 2"
    assert not ours_p.reshape(64)[chess.E4], "black e-pawn has not moved yet"
    # White's e4 pawn shows up in "their" pawns, mirrored to e5.
    assert enc[6].reshape(64)[chess.E5], "white e4-pawn should mirror to e5"
    assert enc[108].all(), "us_black plane not set"
    # Black's ...e5 is stored at the policy index of white's e2e4.
    mv = chess.Move.from_uci("e7e5")
    assert maia_net.move_to_index(mv, positions[-1]) == maia_net.move_to_index(chess.Move.from_uci("e2e4"), chess.Board())
    print("black-to-move framing OK")


def test_base_net():
    pb = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "base", "maia-1100.pb.gz")
    net = maia_net.MaiaNet.load_pb(pb)
    board = chess.Board()
    pol, wdl = net.forward(maia_net.encode_position([board]).reshape(1, 112, 8, 8))
    probs = maia_net.policy_probabilities(pol[0], board)
    top = sorted(probs, key=probs.get, reverse=True)[:5]
    top_uci = [m.uci() for m in top]
    print(f"startpos top-5: {top_uci}  ({[round(probs[m], 3) for m in top]})")
    assert any(m.uci() in ("e2e4", "d2d4", "g1f3", "c2c4", "e2e3", "b1c3") for m in top[:3]), "opening predictions look wrong"

    # Mate in 1: the 1100 model often misses tactics (it mimics ~1100 players -
    # maia-1500/1900 do find a1a8#, verified manually).  Use a hanging-queen
    # capture as the sanity check instead: d4xe5 must at least be in the top-5.
    board = chess.Board("rnb1kbnr/pppp1ppp/8/4q3/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 1")
    positions = [board]
    pol, _ = net.forward(maia_net.encode_position(positions).reshape(1, 112, 8, 8))
    probs = maia_net.policy_probabilities(pol[0], board)
    top5 = [m.uci() for m in sorted(probs, key=probs.get, reverse=True)[:5]]
    print(f"hanging-queen test: top-5 = {top5} (expect d4e5 present)")
    assert "d4e5" in top5, "base net did not notice a free queen"
    print("base maia-1100 forward OK")


if __name__ == "__main__":
    import multiprocessing
    try:
        multiprocessing.set_start_method("spawn")  # fork deadlocks after TF/OpenMP init
    except RuntimeError:
        pass
    test_chunk_roundtrip()
    test_history_and_repeat()
    test_black_frame()
    test_base_net()
    print("\nALL SELF-TESTS PASSED")
