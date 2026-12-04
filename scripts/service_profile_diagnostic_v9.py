"""Profile10 operation with unchanged compute and explicit archived evidence."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
for name in('src','scripts','artifacts/service-runtime-v1/deps','artifacts/cv-skeleton-runtime-v1/deps'):
    sys.path.insert(0,str(ROOT/name))
from cad_recovery.profile_evidence_bridge_v1 import install
install()
from cad_recovery.sealed_child_v3 import child_main
from service_profile_diagnostic_v7 import execute
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',type=Path,required=True)
    child_main(p.parse_args().request,execute)
