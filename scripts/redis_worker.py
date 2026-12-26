"""Independent Redis worker for the optional local job backend."""

from __future__ import annotations

import argparse

from backend.core.redis_jobs import consume_once


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.once:
        print(consume_once(timeout=2))
        return
    while True:
        consume_once(timeout=5)


if __name__ == "__main__":
    main()
