"""Exercise the real initializer lock in a separate normal/optimized process."""
import json
from pathlib import Path
import sys
import time
from cad_recovery import retained_numerical_runtime_v1 as runtime
root,control=map(Path,sys.argv[1:3]);identity=sys.argv[3]
original_verify=runtime._verify;original_sleep=time.sleep


def measured_verify(base,value,*,full):
    if '.incomplete-' in base.name:
        (control/('stage-'+identity)).write_text(str(base))
        deadline=time.monotonic()+30
        while not (control/'release').exists():
            if time.monotonic()>deadline:raise TimeoutError('Initializer test gate not released')
            original_sleep(.01)
    return original_verify(base,value,full=full)


def measured_sleep(seconds):
    if seconds==.05:(control/('waiting-'+identity)).touch()
    original_sleep(seconds)


runtime._verify=measured_verify;runtime.time.sleep=measured_sleep
base,proof=runtime.prepare(root)
with (control/('result-'+identity+'.json')).open('x') as stream:
    json.dump(dict(base=str(base),optimization=sys.flags.optimize,source_bytes=(base/'src/example.py').read_text('utf-8')),stream)
