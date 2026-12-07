"""Additional compact residual profile CLI; retains the default C12 pipeline."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('artifacts/cv-skeleton-runtime-v1/deps','artifacts/service-runtime-v1/deps','runtime/algorithm-deps','src','scripts')]
from cad_recovery.unified_contract_v5 import resolve_profile,ProcessingOptions
from cad_recovery.unified_pipeline_v5 import run_profile,complete_from_base

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true');parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--finish-base',type=Path)
    args=parser.parse_args()
    if args.check:
        binding=resolve_profile();print(json.dumps(dict(profile_sha256=binding['sha256'],base_sha256=binding['numerical_base_profile_sha256'])))
    elif args.output and args.finish_base:
        report=complete_from_base(args.finish_base,args.output,ProcessingOptions().model_dump());print(report['status'])
    elif args.output and args.source:
        report=run_profile(args.source,args.output);print(report['status'])
    else:parser.error('Use --check, --source/--output, or --finish-base/--output')
if __name__=='__main__':main()
