"""Command line: python -m safe_longtail {serve,study,report}."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="safe_longtail")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="open the demo on localhost")
    serve.add_argument("--port", type=int, default=8000)
    study = commands.add_parser("study", help="download data, train and run all experiments")
    study.add_argument("--data", type=Path, default=Path("data"))
    study.add_argument("--output", type=Path, default=Path("artifacts"))
    commands.add_parser("report", help="draw the figure and write the Word report")
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            import uvicorn
            uvicorn.run("safe_longtail.server:app", host="127.0.0.1", port=args.port)
        elif args.command == "study":
            from .study import run
            run(args.data, args.output)
        else:
            from .report import build
            print(build(Path("artifacts"), Path("docs")))
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
