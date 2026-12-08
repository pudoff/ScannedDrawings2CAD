"""Deployment adapter outside the sealed V36 runtime."""
import os
from pathlib import Path
import runpy
import subprocess
import sys

SERVICE = '/app/docker/unified_linux_service_v2.py'


def main():
    mode = sys.argv[1] if len(sys.argv) == 2 else ''
    if mode not in ('init', 'check', 'web', 'worker', 'trainer'):
        raise SystemExit('Expected init, check, web, worker or trainer')
    if mode == 'init':
        # Verify in the original executable, with no deployment adapter imported
        # into its sealed module inventory. Do not weaken the import boundary.
        subprocess.run([sys.executable, '-I', '-S', '-B', SERVICE, 'check'],
            check=True, stdout=subprocess.DEVNULL)
        service = runpy.run_path(SERVICE)
        service['configure_storage']()
        source = Path('/app/artifacts/c12/storage')
        if source.exists():
            from cad_recovery.unified_service_entry_v1 import settings_from_environment
            migration = runpy.run_path('/opt/cad/v36_storage_migration.py')
            migration['migrate_database_storage'](source, settings_from_environment())
    os.execv(sys.executable, [sys.executable, '-I', '-S', '-B', SERVICE, mode])


if __name__ == '__main__':
    main()
