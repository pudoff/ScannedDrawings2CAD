"""Check the V36 service and compact profile, using only the stdlib."""
import json
import urllib.request

for path in ('/health', '/v1/service-runtime', '/v1/profiles'):
    with urllib.request.urlopen('http://127.0.0.1:8000' + path, timeout=2) as response:
        value = json.load(response)
    if path == '/health' and value.get('status') != 'ok':
        raise SystemExit('Unhealthy service')
    if path == '/v1/service-runtime' and (value.get('service_version') != 'V36'
            or value.get('runtime_version') != 'unified-runtime/4.2-large-feedback-linux.1'):
        raise SystemExit('Wrong runtime')
    if path == '/v1/profiles' and 'native_cad_compact_draft' not in value.get('labels', {}):
        raise SystemExit('Compact profile absent')
