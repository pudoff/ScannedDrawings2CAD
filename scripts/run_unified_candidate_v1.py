"""Experimental numerical composition CLI; does not start or replace the Web service."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
for folder in ('src','scripts','runtime/algorithm-deps','artifacts/service-runtime-v1/deps','artifacts/cv-skeleton-runtime-v1/deps'):
    sys.path.insert(0, str(ROOT/folder))

from cad_recovery.unified_contract_v1 import resolve_profile, ProcessingOptions
from cad_recovery.unified_pipeline_v1 import run_profile, complete_from_base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--finish-base', type=Path, help='Finish an existing sealed C12 attempt within the same output')
    args = parser.parse_args()
    if args.check:
        binding = resolve_profile()
        print(json.dumps(dict(profile_sha256=binding['sha256'], numerical_base_sha256=binding['numerical_base_profile_sha256'],
                              code_files=len(binding['code']), Web_updated=False)))
    elif args.output and args.finish_base:
        report = complete_from_base(args.finish_base, args.output, ProcessingOptions().model_dump())
        print(json.dumps(dict(status=report['status'], integration=report['unified_integration']), ensure_ascii=True))
    elif args.source and args.output:
        report = run_profile(args.source, args.output)
        print(json.dumps(dict(status=report['status'], integration=report['unified_integration']), ensure_ascii=True))
    else:
        parser.error('Use --check, or --source/--output, or --finish-base/--output')


if __name__ == '__main__':
    main()
