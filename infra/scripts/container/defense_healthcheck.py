"""Check the exact defense runtime and all three supported upload profiles."""
import json
import urllib.request

EXPECTED_RUNTIME = 'unified-runtime/6.1-cv-diagnostics-linux.1'
EXPECTED_PROFILES = {"native_cad_unified_draft", "native_cad_compact_draft", "native_cad_defense_draft"}
for path in ("/health", "/v1/service-runtime", "/v1/profiles"):
    with urllib.request.urlopen("http://127.0.0.1:8000" + path, timeout=3) as response:
        value = json.load(response)
    if path == "/health" and value.get("status") != "ok":
        raise SystemExit("Unhealthy service")
    if path == "/v1/service-runtime" and (value.get("service_version") != "V36" or value.get("runtime_version") != EXPECTED_RUNTIME):
        raise SystemExit("Wrong defense runtime")
    if path == "/v1/profiles":
        if set(value.get("labels", {})) != EXPECTED_PROFILES:
            raise SystemExit("Unexpected defense profile catalog")
        defense = [row for row in value.get("profiles", []) if row.get("name") == "native_cad_defense_draft"]
        if len(defense) != 1 or defense[0].get("schema_version") != "unified-cad/6.0":
            raise SystemExit("Wrong defense numerical profile")
