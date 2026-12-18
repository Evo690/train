import { Chess } from './chess.js';
import { chooseMove } from './policy.js';

const PIECES = {
  w: { k: '♔', q: '♕', r: '♖', b: '♗', n: '♘', p: '♙' },
  b: { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟' },
};
const SQUARES = 'abcdefgh';
const els = {
  board: document.querySelector('#board'),
  status: document.querySelector('#status'),
  botName: document.querySelector('#bot-name'),
  botDetail: document.querySelector('#bot-detail'),
  humanDetail: document.querySelector('#human-detail'),
  botTurn: document.querySelector('#bot-turn'),
  humanTurn: document.querySelector('#human-turn'),
  moveList: document.querySelector('#move-list'),
  moveCount: document.querySelector('#move-count'),
  modelStatus: document.querySelector('#model-status'),
  color: document.querySelector('#human-color'),
};
let game = new Chess();
let model = null;
let humanColor = 'w';
let selected = null;
let possible = [];
let lastMove = null;
let waiting = false;
let generation = 0;

function orientationSquares() {
  const list = [];
  for (let row = 0; row < 8; row++) {
    const rank = humanColor === 'w' ? 7 - row : row;
    for (let col = 0; col < 8; col++) {
      const file = humanColor === 'w' ? col : 7 - col;
      list.push(`${SQUARES[file]}${rank + 1}`);
    }
  }
  return list;
}

function renderBoard() {
  const legalMoves = selected ? game.moves({ square: selected, verbose: true }) : [];
  const legalTargets = new Map();
  for (const move of legalMoves) {
    const existing = legalTargets.get(move.to);
    legalTargets.set(move.to, Boolean(existing || move.captured));
  }
  const previous = game.history({ verbose: true }).at(-1);
  lastMove = previous ? [previous.from, previous.to] : null;
  els.board.replaceChildren();
  orientationSquares().forEach((square, index) => {
    const file = SQUARES.indexOf(square[0]);
    const rank = Number(square[1]);
    const piece = game.get(square);
    const cell = document.createElement('button');
    cell.type = 'button';
    cell.className = `square ${((file + rank) % 2) ? 'dark' : 'light'}`;
    cell.dataset.square = square;
    cell.setAttribute('role', 'gridcell');
    cell.setAttribute('aria-label', `${square}${piece ? ` ${piece.color === 'w' ? 'white' : 'black'} ${piece.type}` : ''}`);
    if (selected === square) cell.classList.add('selected');
    if (lastMove?.includes(square)) cell.classList.add('last');
    if (legalTargets.has(square)) cell.classList.add(legalTargets.get(square) ? 'capture' : 'legal');
    if (piece?.type === 'k' && piece.color === game.turn() && game.isCheck()) cell.classList.add('check');
    if (piece) {
      const span = document.createElement('span');
      span.className = `piece ${piece.color === 'w' ? 'white' : 'black'}`;
      span.textContent = PIECES[piece.color][piece.type];
      cell.append(span);
    }
    if (index % 8 === 0) {
      const label = document.createElement('span');
      label.className = 'coord rank';
      label.textContent = String(rank);
      cell.append(label);
    }
    if (Math.floor(index / 8) === 7) {
      const label = document.createElement('span');
      label.className = 'coord file';
      label.textContent = SQUARES[file];
      cell.append(label);
    }
    cell.addEventListener('click', () => onSquare(square));
    els.board.append(cell);
  });
  renderStatus();
  renderMoves();
}

function renderStatus() {
  const userTurn = game.turn() === humanColor;
  els.humanTurn.classList.toggle('active', userTurn && !game.isGameOver());
  els.botTurn.classList.toggle('active', !userTurn && !game.isGameOver());
  if (game.isCheckmate()) {
    els.status.textContent = game.turn() === humanColor ? 'Checkmate — the bot wins.' : 'Checkmate — you win!';
  } else if (game.isDraw()) {
    els.status.textContent = 'Draw — well played.';
  } else if (waiting) {
    els.status.textContent = 'The style bot is choosing a move…';
  } else if (game.isCheck()) {
    els.status.textContent = userTurn ? 'You are in check — find a safe move.' : 'The bot is in check.';
  } else {
    els.status.textContent = userTurn ? 'Your move.' : 'Bot to move.';
  }
}

function renderMoves() {
  const history = game.history();
  els.moveList.replaceChildren();
  for (let i = 0; i < history.length; i += 2) {
    const row = document.createElement('li');
    const number = document.createElement('span');
    const white = document.createElement('span');
    const black = document.createElement('span');
    number.className = 'move-no';
    number.textContent = `${Math.floor(i / 2) + 1}.`;
    white.textContent = history[i] || '';
    black.textContent = history[i + 1] || '';
    row.append(number, white, black);
    els.moveList.append(row);
  }
  els.moveCount.textContent = `${history.length} ${history.length === 1 ? 'ply' : 'plies'}`;
  els.moveList.scrollTop = els.moveList.scrollHeight;
}

function onSquare(square) {
  if (waiting || game.isGameOver() || game.turn() !== humanColor) return;
  if (selected && selected !== square) {
    const candidates = game.moves({ square: selected, verbose: true }).filter(move => move.to === square);
    if (candidates.length) {
      const move = candidates.find(item => item.promotion === 'q') || candidates[0];
      game.move(move.san);
      selected = null;
      renderBoard();
      maybeBotMove();
      return;
    }
  }
  const piece = game.get(square);
  if (piece && piece.color === humanColor) {
    selected = square;
    renderBoard();
  } else {
    selected = null;
    renderBoard();
  }
}

function doBotMove(token) {
  if (token !== generation || game.isGameOver() || game.turn() === humanColor) return;
  const moves = game.moves({ verbose: true });
  if (!moves.length) return;
  let chosen;
  if (model?.weights) {
    chosen = chooseMove(model.weights, game, moves, 1.0);
  } else {
    chosen = moves[Math.floor(Math.random() * moves.length)];
  }
  game.move(chosen.san);
  waiting = false;
  renderBoard();
}

function maybeBotMove() {
  if (game.isGameOver() || game.turn() === humanColor) return;
  waiting = true;
  renderBoard();
  const token = generation;
  window.setTimeout(() => doBotMove(token), 420);
}

function newGame() {
  generation++;
  waiting = false;
  humanColor = els.color.value;
  game = new Chess();
  selected = null;
  els.humanDetail.textContent = humanColor === 'w' ? 'White' : 'Black';
  renderBoard();
  maybeBotMove();
}

function undoTurn() {
  generation++;
  waiting = false;
  game.undo();
  if (game.turn() !== humanColor) game.undo();
  selected = null;
  renderBoard();
  maybeBotMove();
}

async function loadModel() {
  try {
    const response = await fetch('./model.json', { cache: 'no-store' });
    if (!response.ok) throw new Error(`Model file returned ${response.status}`);
    const candidate = await response.json();
    if (candidate.format !== 'chess-imitation-ranker-v2' || !Array.isArray(candidate.weights) || candidate.weights.length !== 926) {
      throw new Error('Model format did not match this page');
    }
    model = candidate;
    const name = candidate.username || 'trained player';
    els.botName.textContent = `${name} style`;
    const rating = candidate.estimated_rating ? ` · historical rating ~${candidate.estimated_rating}` : '';
    els.botDetail.textContent = `${candidate.training_games} training games${rating}`;
    try {
      const evaluationResponse = await fetch('./evaluation.json', { cache: 'no-store' });
      if (evaluationResponse.ok) {
        const evaluation = await evaluationResponse.json();
        const top1 = evaluation.heldout?.top1_accuracy;
        const result = Number.isFinite(top1) ? ` · held-out top-1 ${(top1 * 100).toFixed(1)}%` : '';
        els.modelStatus.textContent = `${evaluation.heldout_games || 'Held-out'} evaluation games${result}`;
      } else {
        els.modelStatus.textContent = 'Model loaded';
      }
    } catch {
      els.modelStatus.textContent = 'Model loaded';
    }
  } catch (error) {
    model = null;
    els.botName.textContent = 'Style bot (demo)';
    els.botDetail.textContent = 'Model unavailable';
    els.modelStatus.textContent = error.message;
    els.status.textContent = 'The trained model is not published yet. Run the repository training workflow first.';
  }
  renderBoard();
}

document.querySelector('#new-game').addEventListener('click', newGame);
document.querySelector('#undo').addEventListener('click', undoTurn);
els.color.addEventListener('change', newGame);
renderBoard();
loadModel();
