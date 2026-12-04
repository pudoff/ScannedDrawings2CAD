"""Bootstrap V35: retained C12 with confirmed-rollback publication recovery."""
import os
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]
PATHS=[ROOT/n for n in ('src','scripts','artifacts/service-runtime-v1/deps','artifacts/cv-skeleton-runtime-v1/deps')]


def main():
    if not all(p.is_dir() for p in PATHS):raise RuntimeError('Service/CV runtime directories missing')
    for path in PATHS:sys.path.insert(0,str(path))
    prior=os.environ.get('PYTHONPATH')
    os.environ['PYTHONPATH']=os.pathsep.join([*(str(p) for p in PATHS),*([prior] if prior else [])])
    os.environ.setdefault('XDG_CACHE_HOME',str(ROOT/'artifacts/.cache'))
    runpy.run_path(str(ROOT/'scripts/run_profiles_v35.py'),run_name='__main__')


if __name__=='__main__':main()
