"""Check or run the installed numerical runtime; no Web or database is started."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from cad_recovery.unified_release_runtime_v1 import check, run_numerical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.check and not (args.source or args.output):
        result = check(ROOT)
    elif args.source and args.output and not args.check:
        result = run_numerical(ROOT, args.source, args.output)
    else:
        parser.error('Use --check or --source/--output')
    print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    main()
