const TYPE_INDEX = { p: 1, n: 2, b: 3, r: 4, q: 5, k: 6 };
const FILES = 'abcdefgh';

function squareIndex(square, color) {
  const file = FILES.indexOf(square[0]);
  let rank = Number(square[1]) - 1;
  if (color === 'b') rank = 7 - rank;
  return rank * 8 + file;
}

// Feature order matches chess_imitation/train.py and the UCI reranker.
export function moveFeatures(game, move) {
  const color = game.turn();
  const from = squareIndex(move.from, color);
  const to = squareIndex(move.to, color);
  const features = Array(926).fill(0);
  features[from] = 1;
  features[64 + to] = 1;
  const pieceIndex = TYPE_INDEX[move.piece] - 1;
  features[128 + pieceIndex] = 1;
  features[158 + pieceIndex * 64 + from] = 1;
  features[542 + pieceIndex * 64 + to] = 1;
  if (move.captured) features[134 + TYPE_INDEX[move.captured] - 1] = 1;
  if (move.promotion) features[140 + TYPE_INDEX[move.promotion] - 2] = 1;
  const probe = new game.constructor(game.fen());
  probe.move(move.san);
  const offset = 145;
  features[offset] = Number(move.isCapture());
  features[offset + 1] = Number(move.isKingsideCastle() || move.isQueensideCastle());
  features[offset + 2] = Number(probe.isCheck());
  features[offset + 3] = Number(move.piece === 'p');
  features[offset + 4] = Number(move.piece === 'n');
  features[offset + 5] = Number(move.piece === 'b');
  features[offset + 6] = Number(move.piece === 'r');
  features[offset + 7] = Number(move.piece === 'q');
  const fromRank = Number(move.from[1]) - 1;
  const toRank = Number(move.to[1]) - 1;
  const orientedFromRank = color === 'b' ? 7 - fromRank : fromRank;
  const orientedToRank = color === 'b' ? 7 - toRank : toRank;
  const fileDelta = FILES.indexOf(move.to[0]) - FILES.indexOf(move.from[0]);
  features[offset + 8] = (orientedToRank - orientedFromRank) / 7;
  features[offset + 9] = Math.abs(fileDelta) / 7;
  const toFile = FILES.indexOf(move.to[0]);
  features[offset + 10] = 1 - (Math.abs(toFile - 3.5) + Math.abs(orientedToRank - 3.5)) / 7;
  const opponent = color === 'w' ? 'b' : 'w';
  features[offset + 11] = Number(game.isAttacked(move.to, opponent));
  features[offset + 12] = Number(game.isAttacked(move.to, color));
  return features;
}

export function scoreMove(weights, game, move) {
  const features = moveFeatures(game, move);
  let value = 0;
  for (let i = 0; i < features.length; i++) value += weights[i] * features[i];
  return value;
}

export function chooseMove(weights, game, moves, temperature = 1.0) {
  if (!moves.length) return null;
  const scores = moves.map(move => scoreMove(weights, game, move) / temperature);
  const peak = Math.max(...scores);
  const probabilities = scores.map(score => Math.exp(score - peak));
  const total = probabilities.reduce((sum, value) => sum + value, 0);
  let sample = Math.random() * total;
  for (let i = 0; i < moves.length; i++) {
    sample -= probabilities[i];
    if (sample <= 0) return moves[i];
  }
  return moves[moves.length - 1];
}
