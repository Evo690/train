import assert from 'node:assert/strict';
import test from 'node:test';
import { Chess } from 'chess.js';
import { moveFeatures, scoreMove } from './policy.js';

test('features use the trainer layout for White moves', () => {
  const game = new Chess();
  const move = game.moves({ verbose: true }).find(item => item.from === 'e2' && item.to === 'e4');
  const features = moveFeatures(game, move);
  assert.equal(features.length, 158);
  assert.equal(features[12], 1); // e2 source
  assert.equal(features[64 + 28], 1); // e4 destination
  assert.equal(features[128], 1); // pawn type
  assert.equal(features[148], 1); // pawn move
  assert.equal(features[153], 2 / 7); // oriented rank advance
});

test('Black moves are rank-flipped into the same perspective as training', () => {
  const game = new Chess();
  game.move('e4');
  const move = game.moves({ verbose: true }).find(item => item.from === 'e7' && item.to === 'e5');
  const features = moveFeatures(game, move);
  assert.equal(features[12], 1); // e7 maps to e2
  assert.equal(features[64 + 28], 1); // e5 maps to e4
  assert.equal(features[153], 2 / 7);
});

test('captures and promotions populate the model feature slots', () => {
  const game = new Chess();
  game.move('e4');
  game.move('d5');
  const capture = game.moves({ verbose: true }).find(item => item.from === 'e4' && item.to === 'd5');
  const captureFeatures = moveFeatures(game, capture);
  assert.equal(captureFeatures[134], 1); // captured pawn
  assert.equal(captureFeatures[145], 1); // capture flag

  const promotionBoard = new Chess('7k/P7/8/8/8/8/8/7K w - - 0 1');
  const promotion = promotionBoard.moves({ verbose: true }).find(item => item.from === 'a7' && item.to === 'a8' && item.promotion === 'q');
  assert.ok(promotion);
  assert.equal(moveFeatures(promotionBoard, promotion)[143], 1); // queen promotion
  assert.equal(scoreMove(Array(158).fill(0), promotionBoard, promotion), 0);
});
