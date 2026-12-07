"""Wrong generation must fail before creating output; matching generation still authenticates assets."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(sys.argv[1]).resolve()
def require(value,message):
    if not value:raise ValueError(message)

cases=[]
with tempfile.TemporaryDirectory() as temporary:
    parent=Path(temporary);archive=parent/'wrong.zip';archive.write_bytes(b'wrong original capsule')
    configuration=parent/'configuration.json';configuration.write_text('{}',encoding='utf-8')
    for label,name,version in [('IO','build_linux_io_guard_context_v2.py','unified-runtime/4.0-api-output-guard'),('frontend','build_linux_frontend_guard_context_v1.py','unified-runtime/4.1-api-frontend-guard'),('feedback','build_linux_large_feedback_context_v1.py','unified-runtime/4.2-large-feedback')]:
        spec=importlib.util.spec_from_file_location('context_builder_'+label,ROOT/'docker'/name)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for case,value in [('matching',{'runtime_version':version}),('wrong',{'runtime_version':'another generation'}),('missing',{}),('wrong_shape',[])]:
            source=parent/(label+'-'+case);(source/'configs').mkdir(parents=True)
            (source/'configs/unified-release-v4.json').write_text(json.dumps(value),encoding='utf-8')
            module.ROOT=source;output=parent/(label+'-'+case+'-output')
            try:module.prepare(output,archive,configuration)
            except ValueError as error:
                expected='Original Linux capsule differs' if case=='matching' else 'requires source release'
                require(expected in str(error),'Wrong validation order or asset authentication was bypassed')
            else:raise ValueError('Invalid source/capsule was accepted')
            require(not output.exists(),'Failed source guard mutated the destination')
            cases.append(label+'_'+case)
print(json.dumps(dict(status='LINUX_CONTEXT_SOURCE_GENERATION_CONTROLS_PASS',optimization=sys.flags.optimize,cases=cases,model_or_container_builds=0)))
