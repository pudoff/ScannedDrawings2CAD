"""Owned V36 child entry point; no legacy compact profile activation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
    env = os.environ.copy()
    for name in ('PYTHONPATH','PYTHONHOME'):
        env.pop(name,None)
    # Windows execv does not quote arguments containing spaces. Keep a waiting
    # bootstrap parent so the isolated interpreter remains in the owned tree.
    raise SystemExit(subprocess.call(
        [sys.executable, '-I', '-S', '-B', str(Path(__file__).resolve()), *sys.argv[1:]],
        env=env, cwd=ROOT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)))
sys.path[:0] = [str(ROOT/name) for name in ('artifacts/cv-skeleton-runtime-v1/deps',
    'artifacts/service-runtime-v1/deps','runtime/algorithm-deps','src','scripts')]
from cad_recovery.child_lifecycle_v1 import child_main
from cad_recovery.unified_service_pipeline_v1 import execute

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',type=Path,required=True)
    child_main(parser.parse_args().request,execute)
