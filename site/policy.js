const PIECE_TYPE = { p: 1, n: 2, b: 3, r: 4, q: 5, k: 6 };
const FILES = 'abcdefgh';

function squareIndex(square, color) {
  const file = FILES.indexOf(square[0]);
  let rank = Number(square[1]) - 1;
  if (color === 'b') rank = 7 - rank;
  return rank * 8 + file;
}

// Mirrors chess_bot.bot.features(), preserving model compatibility.
export function moveFeatures(game, move) {
  const piece = PIECE_TYPE[move.piece];
  const origin = squareIndex(move.from, game.turn());
  const target = squareIndex(move.to, game.turn());
  const boardPieces = game.board().flat().filter(Boolean).length;
  const phase = game.moveNumber() <= 10 ? 'opening' : (boardPieces > 12 ? 'middle' : 'end');
  const capture = move.isCapture();
  const captured = move.isEnPassant() ? 1 : PIECE_TYPE[move.captured];
  const probe = new game.constructor(game.fen());
  probe.move(move.san);
  const promotion = move.promotion ? PIECE_TYPE[move.promotion] : 'None';
  const inCheck = game.isCheck() ? 'True' : 'False';
  return [
    'bias',
    `piece:${piece}`,
    `from:${piece}:${origin}`,
    `to:${piece}:${target}`,
    `move:${piece}:${origin}:${target}`,
    `phase-piece:${phase}:${piece}`,
    `phase-to:${phase}:${piece}:${target}`,
    capture ? `capture:${piece}:${captured}` : 'quiet',
    `check:${probe.isCheck() ? 'True' : 'False'}`,
    `castle:${move.isKingsideCastle() || move.isQueensideCastle() ? 'True' : 'False'}`,
    `promotion:${promotion}`,
    `in-check:${inCheck}:${piece}`,
  ];
}

export function scoreMove(weights, game, move) {
  return moveFeatures(game, move).reduce((score, token) => score + (weights[token] || 0), 0);
}

export function chooseMove(weights, game, moves, temperature = 1) {
  if (!moves.length) return null;
  const scores = moves.map(move => scoreMove(weights, game, move) / temperature);
  const highest = Math.max(...scores);
  const probabilities = scores.map(score => Math.exp(score - highest));
  const total = probabilities.reduce((sum, value) => sum + value, 0);
  let draw = Math.random() * total;
  for (let i = 0; i < moves.length; i++) {
    draw -= probabilities[i];
    if (draw <= 0) return moves[i];
  }
  return moves[moves.length - 1];
}
