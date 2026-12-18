#!/usr/bin/env python3
"""Download all standard-chess games for a Chess.com player.

Uses only the Python standard library so it can run anywhere (CI, laptop, ...).

Outputs (into --out dir):
  <username>.pgn         all games as PGN (with [%clk] annotations)
  <username>_meta.jsonl  one JSON object per game: url, time_class, ratings,
                         result, accuracies, termination, ...
  <username>_archives.json  the monthly archive URLs that were fetched

Usage:
  python fetch_games.py Uchihamadara_169 --out data/raw
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

API_ROOT = "https://api.chess.com/pub/player"
USER_AGENT = "chess-style-bot/1.0 (open research: style-cloning a chess.com player)"


def get_json(url, retries=5, timeout=90):
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            last_err = err
            wait = 2 * (attempt + 1)
            print(f"  retry {attempt + 1}/{retries} for {url} in {wait}s: {err}", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch {url}: {last_err}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("username", help="chess.com username")
    ap.add_argument("--out", default="data/raw", help="output directory (default: data/raw)")
    ap.add_argument("--sleep", type=float, default=0.4, help="politeness delay between API calls")
    args = ap.parse_args()

    user = args.username.strip().lower()
    os.makedirs(args.out, exist_ok=True)

    archives_url = f"{API_ROOT}/{user}/games/archives"
    print(f"Fetching archive list: {archives_url}")
    archives = get_json(archives_url).get("archives", [])
    print(f"Found {len(archives)} monthly archives")

    games = []
    for i, url in enumerate(archives):
        print(f"[{i + 1}/{len(archives)}] {url}")
        data = get_json(url)
        month_games = data.get("games", [])
        kept = 0
        for g in month_games:
            # Only standard chess (exclude chess960, bughouse, ...).
            if g.get("rules", "chess") != "chess":
                continue
            if "pgn" not in g:
                continue
            games.append(g)
            kept += 1
        print(f"    {kept} standard games")
        time.sleep(args.sleep)

    # Sort chronologically for reproducibility.
    games.sort(key=lambda g: (g.get("end_time", 0), g.get("url", "")))

    pgn_path = os.path.join(args.out, f"{user}.pgn")
    meta_path = os.path.join(args.out, f"{user}_meta.jsonl")
    arch_path = os.path.join(args.out, f"{user}_archives.json")

    with open(pgn_path, "w", encoding="utf-8") as f:
        for g in games:
            pgn = g["pgn"].rstrip() + "\n\n"
            f.write(pgn)

    with open(meta_path, "w", encoding="utf-8") as f:
        for g in games:
            meta = {
                "url": g.get("url"),
                "time_class": g.get("time_class"),
                "time_control": g.get("time_control"),
                "rated": g.get("rated"),
                "end_time": g.get("end_time"),
                "eco": g.get("eco"),
                "accuracies": g.get("accuracies"),
                "white": {
                    "username": (g.get("white") or {}).get("username"),
                    "rating": (g.get("white") or {}).get("rating"),
                    "result": (g.get("white") or {}).get("result"),
                },
                "black": {
                    "username": (g.get("black") or {}).get("username"),
                    "rating": (g.get("black") or {}).get("rating"),
                    "result": (g.get("black") or {}).get("result"),
                },
                "fen": g.get("fen"),
            }
            f.write(json.dumps(meta, sort_keys=True) + "\n")

    with open(arch_path, "w", encoding="utf-8") as f:
        json.dump({"username": user, "archives": archives}, f, indent=2)

    print(f"\nWrote {len(games)} games")
    print(f"  {pgn_path}")
    print(f"  {meta_path}")
    print(f"  {arch_path}")


if __name__ == "__main__":
    main()
