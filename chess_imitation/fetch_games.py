#!/usr/bin/env python3
"""Download public Chess.com PGN archives for one player."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_USER = "Uchihamadara_169"
USER_AGENT = "chess-imitation-research/1.0 (public Chess.com archives)"


def request_json(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=40) as response:
        return json.load(response)


def download(username: str, destination: Path, pause: float = 0.1) -> int:
    if not re.fullmatch(r"[A-Za-z0-9_-]{2,30}", username):
        raise ValueError("Chess.com usernames may contain letters, digits, underscores and hyphens")
    user_key = username.lower()
    base = f"https://api.chess.com/pub/player/{user_key}/games/"
    archives = request_json(base + "archives").get("archives", [])
    if not archives:
        raise ValueError(f"No public monthly archives found for {username}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8") as out:
        for index, url in enumerate(archives, 1):
            if not url.startswith(base) or not re.fullmatch(r"\d{4}/\d{2}", url[len(base):]):
                raise ValueError(f"Unexpected Chess.com archive URL: {url}")
            archive = request_json(url)
            for record in archive.get("games", []):
                pgn = record.get("pgn")
                if pgn:
                    out.write(pgn.strip() + "\n\n")
                    count += 1
            print(f"Fetched archive {index}/{len(archives)}")
            if index < len(archives) and pause > 0:
                time.sleep(pause)
    if count == 0:
        raise ValueError("Archives were found, but contained no PGN games")
    print(f"Downloaded {count} games to {destination}")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username", nargs="?", default=DEFAULT_USER)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pause", type=float, default=0.1)
    args = parser.parse_args()
    output = args.output or Path("data") / f"{args.username.lower()}.pgn"
    try:
        download(args.username, output, args.pause)
    except (OSError, ValueError, urllib.error.URLError, json.JSONDecodeError) as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    print("Downloaded public archive data; check site terms before redistribution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
