#!/usr/bin/env python3
"""Maia-1 network: LC0-format position encoder + numpy forward pass + .pb.gz loader.

This module lets us evaluate and play with Maia-1 style networks (and fine-tuned
variants) without needing TensorFlow or the lc0 binary at inference time.

Format facts (verified against the CSSLab/maia-chess + LeelaChessZero sources):
  * Input: INPUT_CLASSICAL_112_PLANE, 112 planes of 8x8:
      - slots 0..7  : game history (current position first), 13 planes each:
          0-5  "our" pieces (side to move): P,N,B,R,Q,K
          6-11 "their" pieces
          12   repetition (all ones if this position already occurred)
        All history slots are shown in the *current* side-to-move frame, i.e.
        odd slots are rank-mirrored and colour-swapped.  Slots past the start
        of the game stay all-zero (FillEmptyHistory::FEN_ONLY).
      - 104: we-can-castle-queenside (all ones/zeros)
      - 105: we-can-castle-kingside
      - 106: they-can-castle-queenside
      - 107: they-can-castle-kingside
      - 108: side to move is black
      - 109: rule50 counter  (lc0 clients feed the raw value; the training
             pipeline normalises to /99 and the saved .pb.gz compensates by
             dividing the first-layer rule50 weights by 99)
      - 110: zeros (used to be movecount)
      - 111: ones
    Square order inside each plane: a1, b1, ..., h1, a2, ..., h8
    (same numbering as python-chess squares).
  * Policy: 1858 LC0 move indices (python `policy_index`), one-hot the played
    move in training chunks, -1 for illegal moves.  Black moves are stored with
    ranks mirrored ("e7e5" -> index of "e2e4").
  * Architecture: conv3x3(112->64)+BN+ReLU, 6x residual(SE) blocks,
    policy head conv3x3(64->64)+BN+ReLU, conv3x3(64->80)+bias, fixed policy map
    (5120->1858), value head conv1x1(64->32)+BN+ReLU, FC 2048->128->3 (WDL).
  * BN: out = (x - mean) / sqrt(var + 1e-5) * gamma + beta
    (lc0 `network_legacy.cc`; .pb field "bn_stddivs" stores the variance).
  * SE: out = sigmoid(gamma) * x + beta  (tfprocess ApplySqueezeExcitation).

Weights are read from the LC0 "LINEAR16" .pb.gz format via the vendored
maia-chess `net.py` parser (GPL-3.0, see vendor/).
"""

import gzip
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
from maia_chess_backend.maia.net import Net  # noqa: E402
from maia_chess_backend.maia.policy_index import policy_index  # noqa: E402

try:
    from maia_chess_backend.maia.lc0_az_policy_map import make_map
except Exception:  # pragma: no cover - make_map is slow; built lazily below
    make_map = None

import chess  # noqa: E402

NUM_PLANES = 112
NUM_HIST = 8
PLANES_PER_HIST = 13
AUX_BASE = NUM_HIST * PLANES_PER_HIST  # 104
BN_EPSILON = 1e-5

# ---------------------------------------------------------------- policy map

MOVE_TO_INDEX = {m: i for i, m in enumerate(policy_index)}
_RANK_MIRROR = str.maketrans("12345678", "87654321")

_AZ_MAP = None


def az_policy_map():
    """Fixed (5120, 1858) matrix used by the convolutional policy head."""
    global _AZ_MAP
    if _AZ_MAP is None:
        from maia_chess_backend.maia.lc0_az_policy_map import make_map as _mm
        _AZ_MAP = _mm("matrix")
    return _AZ_MAP


def move_to_index(move: chess.Move, board: chess.Board) -> int:
    """LC0 policy index of `move` as played by the side to move on `board`."""
    uci = move.uci()
    if board.turn == chess.BLACK:
        uci = uci.translate(_RANK_MIRROR)
    if uci in MOVE_TO_INDEX:
        return MOVE_TO_INDEX[uci]
    # Knight promotions share the plain-move index ("N is encoded as normal move").
    if uci.endswith("n"):
        uci = uci[:-1]
        return MOVE_TO_INDEX[uci]
    raise ValueError(f"move {move.uci()} has no policy index ({uci})")


def index_to_uci(idx: int) -> str:
    """White-frame UCI string for a policy index (mirror ranks for black)."""
    return policy_index[idx]


# ---------------------------------------------------------------- encoder

def _position_key(board: chess.Board) -> tuple:
    """Repetition identity: placement + turn + castling + ep square."""
    return (
        board.board_fen(),
        board.turn,
        board.castling_xfen(),
        chess.square_name(board.ep_square) if board.ep_square is not None else "-",
    )


def _piece_planes(board: chess.Board, us: chess.Color):
    """Return (our_6, their_6) bool planes in the `us` colour frame (no mirroring)."""
    them = not us
    ours = np.zeros((6, 8, 8), dtype=bool)
    theirs = np.zeros((6, 8, 8), dtype=bool)
    order = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
    for sq, piece in board.piece_map().items():
        r, f = divmod(sq, 8)  # sq = f + 8*r, a1 = 0  ->  r = rank-1
        planes = ours if piece.color == us else theirs
        planes[order.index(piece.piece_type), r, f] = True
    return ours, theirs


def _mirror_rank(planes):
    """Rank-mirror (rank r -> rank 9-r): flip the rank axis of an (C, 8, 8) array."""
    return planes[:, ::-1, :]


def encode_position(positions, rule50_normalized=False, out=None):
    """Encode a game position history to the (112, 8, 8) float32 input planes.

    positions: list of chess.Board, chronological (positions[-1] is the current
    position, i.e. the one where the move is about to be played).
    rule50_normalized: True -> plane 109 = halfmove_clock / 99 (training-stack
    convention); False -> raw value (lc0 client convention).
    """
    if out is None:
        out = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    else:
        out.fill(0)

    cur = positions[-1]
    us = cur.turn
    # Every history slot is shown in the *current* side-to-move's frame
    # (lc0 stores boards with "us" = side to move always moving up the board,
    # so when black is to move the whole input is rank-mirrored & colour-swapped).
    mirror_all = us == chess.BLACK

    # History slots (current position first).
    keys = [_position_key(b) for b in positions]
    n = len(positions)
    for i in range(min(NUM_HIST, n)):
        b = positions[n - 1 - i]
        k = keys[n - 1 - i]
        prior = keys[: n - 1 - i].count(k)  # occurrences strictly before this one
        ours, theirs = _piece_planes(b, us)
        if mirror_all:
            ours, theirs = _mirror_rank(ours), _mirror_rank(theirs)
        base = i * PLANES_PER_HIST
        out[base : base + 6] = ours
        out[base + 6 : base + 12] = theirs
        if prior >= 1:
            out[base + 12].fill(1.0)

    # Auxiliary planes (current position).
    flags = [
        cur.has_queenside_castling_rights(us),
        cur.has_kingside_castling_rights(us),
        cur.has_queenside_castling_rights(not us),
        cur.has_kingside_castling_rights(not us),
        us == chess.BLACK,
    ]
    for i, flag in enumerate(flags):
        out[AUX_BASE + i].fill(1.0 if flag else 0.0)
    rule50 = float(min(cur.halfmove_clock, 255))
    out[AUX_BASE + 5].fill(rule50 / 99.0 if rule50_normalized else rule50)
    # AUX_BASE + 6 stays zeros (old movecount plane)
    out[AUX_BASE + 7].fill(1.0)
    return out


def encode_flat(positions, rule50_normalized=False):
    """(112, 64) flattened view, matching the TF training pipeline layout."""
    return encode_position(positions, rule50_normalized).reshape(NUM_PLANES, 64)


# ---------------------------------------------------------------- chunk I/O

import struct  # noqa: E402

V4_VERSION = b"\x04\x00\x00\x00"
V4_STRUCT = struct.Struct("4s7432s832sBBBBBBBbffff")


def pack_v4_record(positions, move, result_us, rule50_normalized=True):
    """Build one lc0-v4 training record (8292 bytes) for the move `move`
    (played by the side to move at positions[-1]).

    result_us: +1 win / 0 draw / -1 loss from the side-to-move's perspective.
    Policy target: 1 on the played move, 0 on other legal moves, -1 illegal.
    """
    import numpy as _np

    planes = encode_position(positions, rule50_normalized=rule50_normalized)
    bitplanes = planes[:104].reshape(104, 8, 8) > 0
    packed = _np.packbits(bitplanes, axis=2, bitorder="big").tobytes()  # 832 B

    probs = _np.full(1858, -1.0, dtype=_np.float32)
    board = positions[-1]
    for lm in board.legal_moves:
        probs[move_to_index(lm, board)] = 0.0
    probs[move_to_index(move, board)] = 1.0

    cur = positions[-1]
    us_ooo = 1 if cur.has_queenside_castling_rights(cur.turn) else 0
    us_oo = 1 if cur.has_kingside_castling_rights(cur.turn) else 0
    them_ooo = 1 if cur.has_queenside_castling_rights(not cur.turn) else 0
    them_oo = 1 if cur.has_kingside_castling_rights(not cur.turn) else 0
    stm = 1 if cur.turn == chess.BLACK else 0
    rule50 = min(cur.halfmove_clock, 255)
    move_count = 0
    winner = int(result_us)
    q = float(result_us)  # no engine eval available: use the game result
    return V4_STRUCT.pack(
        V4_VERSION, probs.tobytes(), packed,
        us_ooo, us_oo, them_ooo, them_oo, stm, rule50, move_count, winner,
        0.0, q, 0.0, 0.0,
    )


# ---------------------------------------------------------------- numpy net

def _conv2d(x, w, b=None):
    """x: (N,C,H,W); w: (O,C,KH,KW) with KH=KW in {1,3}; 'same' padding. -> (N,O,H,W)"""
    n, c, h, wd = x.shape
    o, _, kh, kw = w.shape
    if kh == 1 and kw == 1:
        y = np.einsum("nchw,oc->nohw", x, w[:, :, 0, 0])
    else:
        xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        cols = np.empty((n, c, kh, kw, h, wd), dtype=x.dtype)
        for i in range(kh):
            for j in range(kw):
                cols[:, :, i, j] = xp[:, :, i : i + h, j : j + wd]
        cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * h * wd, c * kh * kw)
        flat = cols @ w.reshape(o, -1).T
        y = flat.reshape(n, h, wd, o).transpose(0, 3, 1, 2)
    if b is not None:
        y = y + b.reshape(1, -1, 1, 1)
    return y


def _bn(x, gamma, beta, mean, var):
    return (x - mean.reshape(1, -1, 1, 1)) * (gamma / np.sqrt(var + BN_EPSILON)).reshape(1, -1, 1, 1) + beta.reshape(1, -1, 1, 1)


class MaiaNet:
    """Numpy forward pass for Maia-1 style LC0 networks."""

    def __init__(self, w):
        self.w = w

    @classmethod
    def load_pb(cls, path, rule50_training_scale=False):
        """Load an LC0 .pb.gz network.

        rule50_training_scale: the saved .pb divides first-layer rule50-input
        weights by 99 (clients feed the raw counter).  Set True to undo that
        when inputs use the /99-normalised convention of the training stack.
        """
        net = Net()
        net.parse_proto(path)
        d = lambda layer: _denorm_layer(layer)

        w = {}
        inp = net.pb.weights
        w["in_w"] = d(inp.input.weights).reshape(64, 112, 3, 3)
        w["in_gamma"] = d(inp.input.bn_gammas)
        w["in_beta"] = d(inp.input.bn_betas)
        w["in_mean"] = d(inp.input.bn_means)
        w["in_var"] = d(inp.input.bn_stddivs)
        if rule50_training_scale:
            w["in_w"] = w["in_w"].copy()
            w["in_w"][:, 109] *= 99.0

        w["res"] = []
        for res in inp.residual:
            w["res"].append({
                "c1_w": d(res.conv1.weights).reshape(64, 64, 3, 3),
                "c1_gamma": d(res.conv1.bn_gammas),
                "c1_beta": d(res.conv1.bn_betas),
                "c1_mean": d(res.conv1.bn_means),
                "c1_var": d(res.conv1.bn_stddivs),
                "c2_w": d(res.conv2.weights).reshape(64, 64, 3, 3),
                "c2_gamma": d(res.conv2.bn_gammas),
                "c2_beta": d(res.conv2.bn_betas),
                "c2_mean": d(res.conv2.bn_means),
                "c2_var": d(res.conv2.bn_stddivs),
                "se_w1": d(res.se.w1).reshape(8, 64),
                "se_b1": d(res.se.b1),
                "se_w2": d(res.se.w2).reshape(128, 8),
                "se_b2": d(res.se.b2),
            })

        # Policy head (POLICY_CONVOLUTION): conv_block + plain conv 3x3->80 + map.
        w["pol1_w"] = d(inp.policy1.weights).reshape(64, 64, 3, 3)
        w["pol1_gamma"] = d(inp.policy1.bn_gammas)
        w["pol1_beta"] = d(inp.policy1.bn_betas)
        w["pol1_mean"] = d(inp.policy1.bn_means)
        w["pol1_var"] = d(inp.policy1.bn_stddivs)
        w["pol2_w"] = d(inp.policy.weights).reshape(80, 64, 3, 3)
        w["pol2_b"] = d(inp.policy.biases)

        # Value head (VALUE_WDL): conv_block 1x1->32 + FC 2048->128->3.
        w["val_w"] = d(inp.value.weights).reshape(32, 64, 1, 1)
        w["val_gamma"] = d(inp.value.bn_gammas)
        w["val_beta"] = d(inp.value.bn_betas)
        w["val_mean"] = d(inp.value.bn_means)
        w["val_var"] = d(inp.value.bn_stddivs)
        w["ip1_w"] = d(inp.ip1_val_w).reshape(128, 2048)
        w["ip1_b"] = d(inp.ip1_val_b)
        w["ip2_w"] = d(inp.ip2_val_w).reshape(3, 128)
        w["ip2_b"] = d(inp.ip2_val_b)

        return cls(w)

    def forward(self, planes, batch_size=256):
        """planes: (N, 112, 8, 8) or (N, 112, 64) float32.
        Returns (policy_logits (N,1858), wdl_logits (N,3))."""
        x = np.asarray(planes, dtype=np.float32)
        if x.ndim == 3:
            x = x.reshape(-1, 112, 8, 8)
        outs_p, outs_v = [], []
        for i in range(0, len(x), batch_size):
            p, v = self._forward_batch(x[i : i + batch_size])
            outs_p.append(p)
            outs_v.append(v)
        return np.concatenate(outs_p), np.concatenate(outs_v)

    def _forward_batch(self, x):
        w = self.w
        y = _bn(_conv2d(x, w["in_w"]), w["in_gamma"], w["in_beta"], w["in_mean"], w["in_var"])
        y = np.maximum(y, 0)
        for r in w["res"]:
            y = self._residual(y, r)
        # Policy head.
        h = _bn(_conv2d(y, w["pol1_w"]), w["pol1_gamma"], w["pol1_beta"], w["pol1_mean"], w["pol1_var"])
        h = np.maximum(h, 0)
        h = _conv2d(h, w["pol2_w"], w["pol2_b"])          # (N,80,8,8)
        n = h.shape[0]
        pol = h.reshape(n, 5120) @ az_policy_map()        # -> (N,1858)
        # Value head.
        v = _bn(_conv2d(y, w["val_w"]), w["val_gamma"], w["val_beta"], w["val_mean"], w["val_var"])
        v = np.maximum(v, 0).reshape(n, 2048)
        v = np.maximum(v @ w["ip1_w"].T + w["ip1_b"], 0)
        v = v @ w["ip2_w"].T + w["ip2_b"]
        return pol.astype(np.float32), v.astype(np.float32)

    @staticmethod
    def _residual(x, r):
        h = _bn(_conv2d(x, r["c1_w"]), r["c1_gamma"], r["c1_beta"], r["c1_mean"], r["c1_var"])
        h = np.maximum(h, 0)
        h = _bn(_conv2d(h, r["c2_w"]), r["c2_gamma"], r["c2_beta"], r["c2_mean"], r["c2_var"])
        # Squeeze-excitation: out = sigmoid(g1) * h + g2
        pooled = h.mean(axis=(2, 3))                       # (N,64)
        s = np.maximum(pooled @ r["se_w1"].T + r["se_b1"], 0)
        s = s @ r["se_w2"].T + r["se_b2"]                  # (N,128)
        g1, g2 = s[:, :64], s[:, 64:]
        h = (1.0 / (1.0 + np.exp(-g1))).reshape(-1, 64, 1, 1) * h + g2.reshape(-1, 64, 1, 1)
        return np.maximum(x + h, 0)


def _denorm_layer(layer):
    params = np.frombuffer(layer.params, np.uint16).astype(np.float32)
    params /= 0xFFFF
    return params * (layer.max_val - layer.min_val) + layer.min_val


class RobustChunkParser:
    """ChunkParser wrapper that closes the parent's copies of the worker pipe
    write-ends after spawning.

    The upstream parser keeps them open, which prevents EOF from ever reaching
    the parent when the data source is exhausted (fine for their infinite
    training loops, fatal for finite fine-tuning/eval datasets).
    """

    def __init__(self, *args, **kwargs):
        from maia_chess_backend.maia.chunkparser import ChunkParser
        self._p = ChunkParser(*args, **kwargs)
        for w in self._p.writers:
            try:
                w.close()
            except Exception:
                pass

    def parse(self):
        return self._p.parse()

    def shutdown(self):
        self._p.shutdown()

    @property
    def inner(self):
        return self._p


# ---------------------------------------------------------------- play helpers

def policy_probabilities(policy_logits, board):
    """Softmax over the legal moves of `board`. -> {chess.Move: prob}"""
    logits = policy_logits - policy_logits.max()
    legal = list(board.legal_moves)
    idxs = np.array([move_to_index(m, board) for m in legal])
    e = np.exp(logits[idxs])
    p = e / e.sum()
    return dict(zip(legal, p.tolist()))


def best_move(positions, net, temperature=0.0):
    """Choose a move for the side to move at positions[-1]."""
    board = positions[-1]
    planes = encode_position(positions).reshape(1, 112, 8, 8)
    pol, _ = net.forward(planes)
    probs = policy_probabilities(pol[0], board)
    if temperature > 0:
        keys = list(probs.keys())
        p = np.array([probs[k] for k in keys], dtype=np.float64) ** (1.0 / temperature)
        p /= p.sum()
        return keys[int(np.random.choice(len(keys), p=p))]
    return max(probs, key=probs.get)
