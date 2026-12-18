#!/usr/bin/env python3
"""Download public Chess.com monthly PGN archives for one account."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.chess.com/pub/player/{username}/games/archives"
USER_AGENT = "chess-imitation-research/1.0 (public Chess.com archive downloader)"


def get(url: str, accept: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    with urllib.request.urlopen(request, timeout=40) as response:
        return response.read()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username", help="Chess.com username, e.g. Uchihamadara_169")
    parser.add_argument("--output", type=Path, help="Output PGN path (default: data/<username>.pgn)")
    parser.add_argument("--pause", type=float, default=0.2, help="Seconds between archive requests")
    args = parser.parse_args()
    username = args.username.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{2,30}", username):
        parser.error("username must contain only letters, digits, underscores, or hyphens")
    out = args.output or Path("data") / f"{username.lower()}.pgn"
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        payload = json.loads(get(API.format(username=username), "application/json"))
        archives = payload.get("archives", [])
        if not archives:
            print("No public game archives found for that username.", file=sys.stderr)
            return 2
        chunks = []
        for index, url in enumerate(archives, 1):
            try:
                data = get(url, "application/x-chess-pgn, text/plain, */*")
            except urllib.error.HTTPError as exc:
                print(f"Skipping archive {url}: HTTP {exc.code}", file=sys.stderr)
                continue
            text = data.decode("utf-8", errors="replace").strip()
            if text:
                chunks.append(text)
            print(f"Downloaded archive {index}/{len(archives)} ({len(text):,} characters)")
            if index < len(archives) and args.pause > 0:
                time.sleep(args.pause)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"Could not download Chess.com archives: {exc}", file=sys.stderr)
        return 1

    if not chunks:
        print("Archives were found, but no PGN games could be downloaded.", file=sys.stderr)
        return 2
    out.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")
    print(f"Saved {len(chunks)} monthly archive(s) to {out}")
    print("Check the PGN's usage rights and Chess.com's terms before redistribution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
