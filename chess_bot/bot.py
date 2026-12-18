#!/usr/bin/env python3
"""Small, player-specific chess move model. See chess_bot/README.md."""
import argparse
import hashlib
import json
import math
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import chess
import chess.pgn

DEFAULT_USER = 'Uchihamadara_169'
HEADERS = {'User-Agent': 'PlayerChessResearch/1.0 (personal game analysis; Python urllib)'}


def fetch_json(url):
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def download(username, destination):
    # The username comes from the CLI; restrict it before inserting it into a URL.
    if not username or any(not (c.isascii() and (c.isalnum() or c in '_-')) for c in username):
        raise ValueError('Invalid Chess.com username')
    base = f'https://api.chess.com/pub/player/{username.lower()}/games/archives'
    archives = fetch_json(base)['archives']
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open('w', encoding='utf-8') as out:
        for url in archives:
            # Only follow Chess.com archive URLs, never arbitrary server-provided URLs.
            prefix = f'https://api.chess.com/pub/player/{username.lower()}/games/'
            if not url.startswith(prefix) or not all(x.isdigit() for x in url[len(prefix):].split('/')):
                raise ValueError(f'Unexpected archive URL: {url}')
            games = fetch_json(url).get('games', [])
            for game in games:
                if game.get('pgn'):
                    out.write(game['pgn'].strip() + '\n\n')
                    count += 1
            time.sleep(0.1)
    print(f'Downloaded {count} games to {destination}')


def read_games(path, username):
    games, seen = [], set()
    skipped = 0
    with open(path, encoding='utf-8-sig') as src:
        while True:
            game = chess.pgn.read_game(src)
            if game is None:
                break
            if game.errors:
                skipped += 1
                continue
            white = game.headers.get('White', '').casefold() == username.casefold()
            black = game.headers.get('Black', '').casefold() == username.casefold()
            if white == black or game.headers.get('Variant', 'Standard').lower() not in ('standard', 'chess', 'normal'):
                skipped += 1
                continue
            player_color = chess.WHITE if white else chess.BLACK
            board = game.board()
            moves = list(game.mainline_moves())
            if not moves or not any((board.turn if i % 2 == 0 else not board.turn) == player_color for i in range(len(moves))):
                skipped += 1
                continue
            # Identical games (including their starting position) are never split across sets.
            signature = game.board().fen() + ' ' + ' '.join(m.uci() for m in game.mainline_moves())
            digest = hashlib.sha256(signature.encode()).hexdigest()
            if digest in seen:
                skipped += 1
                continue
            seen.add(digest)
            games.append(game)
    print(f'Loaded {len(games)} unique games; skipped {skipped} invalid, duplicate or unrelated games.')
    return games


def save_games(path, games):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as out:
        for game in games:
            print(game, file=out, end='\n\n')


def prepare(args):
    games = read_games(args.pgn, args.username)
    if len(games) < 2:
        raise ValueError('Need at least two unique valid games to create a holdout.')
    if not 0 < args.holdout < 1:
        raise ValueError('Holdout fraction must be between 0 and 1 (exclusive).')
    random.Random(args.seed).shuffle(games)
    n = min(len(games) - 1, max(1, round(len(games) * args.holdout)))
    directory = Path(args.output)
    save_games(directory / 'train.pgn', games[n:])
    save_games(directory / 'holdout.pgn', games[:n])
    print(f'Split by game: {len(games)-n} training, {n} holdout (seed {args.seed}).')


def positions(game, username):
    board = game.board()
    player_color = chess.WHITE if game.headers.get('White', '').casefold() == username.casefold() else chess.BLACK
    for move in game.mainline_moves():
        if board.turn == player_color:
            yield board, move
        board.push(move)


def features(board, move):
    """Categorical, color-normalized move features, avoiding any future information."""
    piece = board.piece_type_at(move.from_square)
    # Mirror black's ranks so the same attacking patterns share weights.
    origin = move.from_square if board.turn == chess.WHITE else chess.square_mirror(move.from_square)
    target = move.to_square if board.turn == chess.WHITE else chess.square_mirror(move.to_square)
    capture = board.is_capture(move)
    captured = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
    phase = 'opening' if board.fullmove_number <= 10 else ('middle' if len(board.piece_map()) > 12 else 'end')
    fs = ['bias', f'piece:{piece}', f'from:{piece}:{origin}', f'to:{piece}:{target}',
          f'move:{piece}:{origin}:{target}', f'phase-piece:{phase}:{piece}',
          f'phase-to:{phase}:{piece}:{target}', f'capture:{piece}:{captured}' if capture else 'quiet',
          f'check:{board.gives_check(move)}', f'castle:{board.is_castling(move)}',
          f'promotion:{move.promotion}', f'in-check:{board.is_check()}:{piece}']
    return fs


def distribution(board, weights, temperature=1.0):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be positive')
    moves = list(board.legal_moves)
    if not moves:
        return [], []
    scores = [sum(weights.get(f, 0.0) for f in features(board, m)) / temperature for m in moves]
    highest = max(scores)
    exps = [math.exp(s - highest) for s in scores]
    total = sum(exps)
    return moves, [x / total for x in exps]


def train(args):
    games = read_games(args.train, args.username)
    if not games:
        raise ValueError('No usable training games.')
    if args.epochs < 1 or not math.isfinite(args.rate) or args.rate <= 0:
        raise ValueError('Epochs and learning rate must be positive.')
    rng = random.Random(args.seed)
    weights = defaultdict(float)
    for epoch in range(args.epochs):
        rng.shuffle(games)
        loss, count = 0.0, 0
        for game in games:
            for board, actual in positions(game, args.username):
                moves, probs = distribution(board, weights)
                actual_index = moves.index(actual)
                loss -= math.log(max(probs[actual_index], 1e-300))
                # Softmax cross-entropy gradient over all legal moves.
                gradient = Counter(features(board, actual))
                for move, prob in zip(moves, probs):
                    for feature in features(board, move):
                        gradient[feature] -= prob
                for feature, value in gradient.items():
                    weights[feature] += args.rate * value
                count += 1
        print(f'Epoch {epoch+1}/{args.epochs}: {count} player moves, training log loss {loss/count:.3f}')
    model = {'version': 1, 'username': args.username, 'weights': dict(weights),
             'training_games': len(games), 'seed': args.seed, 'epochs': args.epochs}
    path = Path(args.model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model), encoding='utf-8')
    print(f'Saved {path}')


def load_model(path):
    model = json.loads(Path(path).read_text(encoding='utf-8'))
    if model.get('version') != 1:
        raise ValueError('Unsupported model version')
    return model


def evaluate(args):
    model = load_model(args.model)
    games = read_games(args.pgn, model['username'])
    if not games:
        raise ValueError('No usable evaluation games.')
    top1 = top3 = count = 0
    loss = random_top1 = 0.0
    for game in games:
        for board, actual in positions(game, model['username']):
            moves, probs = distribution(board, model['weights'])
            ranked = sorted(range(len(moves)), key=lambda i: probs[i], reverse=True)
            index = moves.index(actual)
            top1 += index == ranked[0]
            top3 += index in ranked[:3]
            loss -= math.log(max(probs[index], 1e-300))
            random_top1 += 1 / len(moves)
            count += 1
    if not count:
        raise ValueError('No player moves in evaluation games.')
    print(f'Games: {len(games)}; player moves: {count}')
    print(f'Top-1 accuracy: {top1/count:.1%}; top-3 accuracy: {top3/count:.1%}')
    print(f'Uniform random top-1 baseline: {random_top1/count:.1%}; mean log loss: {loss/count:.3f}')
    print('Move matching measures imitation, not playing strength or rating.')


def play(args):
    model = load_model(args.model)
    board = chess.Board()
    human = chess.WHITE if args.human == 'white' else chess.BLACK
    rng = random.Random(args.seed)
    while not board.is_game_over(claim_draw=True):
        print('\n', board, '\n', sep='')
        if board.turn == human:
            try:
                text = input('Your move (SAN or UCI, or quit): ').strip()
            except EOFError:
                print('\nGame ended.')
                return
            if text.lower() in ('quit', 'exit'):
                return
            try:
                move = board.parse_san(text)
            except ValueError:
                print('Invalid or illegal move; try again.')
                continue
        else:
            moves, probs = distribution(board, model['weights'], args.temperature)
            move = rng.choices(moves, weights=probs, k=1)[0]
            print(f"{model['username']} model plays {board.san(move)}")
        board.push(move)
    print(board, '\nResult:', board.result(claim_draw=True))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    d = sub.add_parser('download', help='Download public Chess.com game archives')
    d.add_argument('--username', default=DEFAULT_USER); d.add_argument('--output', default='chess_data/games.pgn')
    d.set_defaults(func=lambda a: download(a.username, a.output))
    s = sub.add_parser('prepare', help='Deduplicate and split games')
    s.add_argument('--pgn', default='chess_data/games.pgn'); s.add_argument('--username', default=DEFAULT_USER)
    s.add_argument('--output', default='chess_data/split'); s.add_argument('--holdout', type=float, default=0.2)
    s.add_argument('--seed', type=int, default=42); s.set_defaults(func=prepare)
    t = sub.add_parser('train', help='Train on the training games only')
    t.add_argument('--train', default='chess_data/split/train.pgn'); t.add_argument('--username', default=DEFAULT_USER)
    t.add_argument('--model', default='chess_data/model.json'); t.add_argument('--epochs', type=int, default=5)
    t.add_argument('--rate', type=float, default=0.03); t.add_argument('--seed', type=int, default=42); t.set_defaults(func=train)
    e = sub.add_parser('evaluate', help='Evaluate on held-out games')
    e.add_argument('--model', default='chess_data/model.json'); e.add_argument('--pgn', default='chess_data/split/holdout.pgn')
    e.set_defaults(func=evaluate)
    q = sub.add_parser('play', help='Play against the trained model')
    q.add_argument('--model', default='chess_data/model.json'); q.add_argument('--human', choices=['white', 'black'], default='white')
    q.add_argument('--temperature', type=float, default=1.0); q.add_argument('--seed', type=int, default=42); q.set_defaults(func=play)
    return p


def main():
    args = parser().parse_args()
    try:
        args.func(args)
    except (ValueError, OSError, urllib.error.URLError, KeyError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
