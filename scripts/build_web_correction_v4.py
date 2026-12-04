"""Keep correction operationV3, with explicit profile10 evidence resolution."""
import runpy
from pathlib import Path
from cad_recovery.profile_evidence_bridge_v1 import install
install()
from build_web_correction_v3 import child_main,operation
if __name__=='__main__':runpy.run_path(str(Path(__file__).with_name('build_web_correction_v3.py')),run_name='__main__')
