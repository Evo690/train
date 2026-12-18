import assert from 'node:assert/strict';
import test from 'node:test';
import { Chess } from 'chess.js';
import { chooseMove, moveFeatures, scoreMove } from './policy.js';

test('browser feature width and square normalization match the trainer', () => {
  const game = new Chess();
  const move = game.moves({ verbose: true }).find(item => item.from === 'e2' && item.to === 'e4');
  const features = moveFeatures(game, move);
  assert.equal(features.length, 926);
  assert.equal(features[12], 1);
  assert.equal(features[64 + 28], 1);
  assert.equal(features[128], 1);
  assert.equal(features[158 + 12], 1); // pawn leaving e2
  assert.equal(features[542 + 28], 1); // pawn arriving on e4
  assert.equal(features[148], 1);
  assert.equal(features[153], 2 / 7);
});

test('Black decisions mirror to the same learned perspective', () => {
  const game = new Chess();
  game.move('e4');
  const move = game.moves({ verbose: true }).find(item => item.from === 'e7' && item.to === 'e5');
  const features = moveFeatures(game, move);
  assert.equal(features[12], 1);
  assert.equal(features[64 + 28], 1);
  assert.equal(features[153], 2 / 7);
});

test('captures, promotions and sampled policy moves remain legal', () => {
  const game = new Chess();
  game.move('e4');
  game.move('d5');
  const capture = game.moves({ verbose: true }).find(item => item.from === 'e4' && item.to === 'd5');
  const captureFeatures = moveFeatures(game, capture);
  assert.equal(captureFeatures[134], 1);
  assert.equal(captureFeatures[145], 1);

  const board = new Chess('7k/P7/8/8/8/8/8/7K w - - 0 1');
  const promotion = board.moves({ verbose: true }).find(item => item.from === 'a7' && item.to === 'a8' && item.promotion === 'q');
  assert.ok(promotion);
  assert.equal(moveFeatures(board, promotion)[143], 1);
  assert.equal(scoreMove(Array(926).fill(0), board, promotion), 0);
  const selected = chooseMove(Array(926).fill(0), board, board.moves({ verbose: true }));
  assert.ok(board.moves({ verbose: true }).some(move => move.san === selected.san));
});
