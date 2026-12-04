"""Keep table operationV11, with the explicit profile10 evidence resolver."""
import runpy
from pathlib import Path
from cad_recovery.profile_evidence_bridge_v1 import install
install()
from build_web_tables_v11 import child_main,build_table
if __name__=='__main__':runpy.run_path(str(Path(__file__).with_name('build_web_tables_v11.py')),run_name='__main__')
