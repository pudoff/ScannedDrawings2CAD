"""Behaviour of actual generated JS, executed in V8 with isolated DOM boundaries."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from cad_recovery.service_unified_v1 import api


def test_selected_profile_hint_matches_next_options_and_preserves_saved_binding():
    executable = os.environ.get('CAD_TEST_NODE') or shutil.which('node')
    if not executable:
        candidate = Path.home() / 'AppData/Local/Programs/Microsoft VS Code/Code.exe'
        if candidate.is_file():
            executable = str(candidate)
    if not executable:
        pytest.skip('Node/V8 is required for the generated JavaScript behaviour test')
    bundle = api.check_assets()
    selector = re.search(r'<select id="profile">(.*?)</select>', bundle['index.html'], re.S)[1]
    profiles = [dict(value=match[1], label=match[3]) for match in
                re.finditer(r'<option value="([^"]+)"([^>]*)>(.*?)</option>', selector, re.S)]
    assert profiles == [
        dict(value='native_cad_unified_draft', label='Профиль по умолчанию'),
        dict(value='native_cad_compact_draft', label='CAD · компактный остаток'),
        dict(value='native_cad_defense_draft', label='Последний экспериментальный'),
    ]
    default = re.search(r'<option value="([^"]+)" selected>', selector)[1]
    note = re.search(r'<p id="unified-profile-note"[^>]*>(.*?)</p>', bundle['index.html'], re.S)[1]
    result = subprocess.run([executable, str(Path(__file__).with_name('unified_profile_hint.cjs'))],
                            input=json.dumps(dict(javascript=bundle['app.js'], profiles=profiles,
                                                  defaultProfile=default, initialNote=note)),
                            text=True, encoding='utf-8', capture_output=True, timeout=20,
                            env={**os.environ, 'ELECTRON_RUN_AS_NODE': '1'})
    assert result.returncode == 0, result.stdout + '\n' + result.stderr
    evidence = json.loads(result.stdout)
    assert evidence['status'] == 'PASS'
    assert len(evidence['cases']) == 19
