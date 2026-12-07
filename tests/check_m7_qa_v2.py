"""Source-only controls for the versioned M7 QA script; no PostgreSQL or models."""
import ast
import hashlib
import json
from pathlib import Path
import runpy
import sys

SOURCE=Path(sys.argv[1]).resolve()
def require(condition,message):
    if not condition:raise ValueError(message)

tree=ast.parse(SOURCE.read_text('utf-8'))
require(not any(isinstance(n,ast.Assert) for n in ast.walk(tree)),'An optimization-dependent assert remains')
namespace=runpy.run_path(str(SOURCE),run_name='m7_QA_test_module');check=namespace['require']
calls=[]
def operation(value):calls.append(value);return value
check(operation(True),'true result')
try:check(operation(False),'invalid fixture must fail')
except ValueError as error:require(str(error)=='invalid fixture must fail','Failure message changed')
else:raise ValueError('False predicate accepted')
require(calls==[True,False],'Side-effecting conditions were not evaluated exactly once')
source=SOURCE.read_text('utf-8')
require("*(['-O'] if sys.flags.optimize else [])" in source,'Child optimization not propagated')
require("value['optimization']==sys.flags.optimize" in source,'Child optimization not checked')
print(json.dumps(dict(status='M7_EXPLICIT_CHECK_SOURCE_CONTROLS_PASS',optimization=sys.flags.optimize,
    actual_source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),assert_nodes=0,
    predicate_evaluations=calls,false_check_rejected=True,runpy_did_not_execute_QA_main=True,new_models_or_DB=0)))
