"""daeg/cli.py — `daeg` command-line entry point."""
import argparse

from daeg import __version__


def main() -> None:
    parser = argparse.ArgumentParser(prog="daeg", description="DAEG PURE command-line tool.")
    parser.add_argument("--version", action="store_true", help="Print the installed version and exit.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("benchmark", help="Run the full benchmark suite (writes to ./results).")

    args = parser.parse_args()

    if args.version or args.command is None:
        print(f"daeg-pure {__version__}")
        return

    if args.command == "benchmark":
        from benchmarks.run_all import main as run_all
        run_all()


if __name__ == "__main__":
    main()
