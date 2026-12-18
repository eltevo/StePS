#!/usr/bin/env python3
"""Experimental geometric relaxation for StePS glass initial conditions."""

import argparse
import sys
from time import perf_counter

from steps_relaxation import config, runner

__author__ = "Gabor Racz"
__version__ = "v0.0.1"
__year__ = "2026"

def main():
    print("+---------------------------------------------------------------+\n"
              "| RelaxZoomInitialLoad.py: StePS glass initial-load relaxation \t|\n"
              "| %s\t\t\t\t\t\t\t|\n"
              "| %s %s\t\t\t\t\t\t|\n"
              "+---------------------------------------------------------------+" % ( __version__,__author__, __year__), file=sys.stderr, flush=True)
    
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="relaxation YAML configuration")
    parser.add_argument("--dry-run", action="store_true", help="validate without writing output")
    parser.add_argument("--resume", help="resume a compatible checkpoint")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a YAML value")
    args = parser.parse_args()
    start = perf_counter()
    try:
        print(f"Reading configuration: {args.config}", file=sys.stderr, flush=True)
        settings = config.load(args.config, args.set)
        print(f"Configuration read in {perf_counter() - start:.2f} s", file=sys.stderr, flush=True)
        return runner.run(settings, args.dry_run, args.resume)
    except runner.CheckpointError as error:
        print(f"Checkpoint error: {error}", file=sys.stderr)
        return 4
    except FloatingPointError as error:
        print(f"Numerical failure: {error}", file=sys.stderr)
        return 2
    except (ValueError, OSError, MemoryError) as error:
        print(f"Configuration or input error: {error}", file=sys.stderr)
        return 1
    finally:
        print(f"Total elapsed: {perf_counter() - start:.2f} s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    sys.exit(main())
