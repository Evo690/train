import assert from 'node:assert/strict';
import test from 'node:test';
import { Chess } from 'chess.js';
import { chooseMove, moveFeatures, scoreMove } from './policy.js';

test('browser features match the Python token model for White', () => {
  const game = new Chess();
  const move = game.moves({ verbose: true }).find(item => item.from === 'e2' && item.to === 'e4');
  const features = moveFeatures(game, move);
  assert.deepEqual(features, [
    'bias', 'piece:1', 'from:1:12', 'to:1:28', 'move:1:12:28',
    'phase-piece:opening:1', 'phase-to:opening:1:28', 'quiet',
    'check:False', 'castle:False', 'promotion:None', 'in-check:False:1',
  ]);
});

test('Black moves are rank-flipped into the trained perspective', () => {
  const game = new Chess();
  game.move('e4');
  const move = game.moves({ verbose: true }).find(item => item.from === 'e7' && item.to === 'e5');
  const features = moveFeatures(game, move);
  assert.ok(features.includes('from:1:12'));
  assert.ok(features.includes('to:1:28'));
  assert.ok(features.includes('move:1:12:28'));
});

test('captures, promotions and probability selection stay legal', () => {
  const game = new Chess();
  game.move('e4');
  game.move('d5');
  const capture = game.moves({ verbose: true }).find(item => item.from === 'e4' && item.to === 'd5');
  assert.ok(moveFeatures(game, capture).includes('capture:1:1'));

  const promotionBoard = new Chess('7k/P7/8/8/8/8/8/7K w - - 0 1');
  const promotion = promotionBoard.moves({ verbose: true }).find(item => item.from === 'a7' && item.to === 'a8' && item.promotion === 'q');
  assert.ok(promotion);
  assert.ok(moveFeatures(promotionBoard, promotion).includes('promotion:5'));
  assert.equal(scoreMove({}, promotionBoard, promotion), 0);
  const selected = chooseMove({}, promotionBoard, promotionBoard.moves({ verbose: true }));
  assert.ok(promotionBoard.moves({ verbose: true }).some(move => move.san === selected.san));
});
