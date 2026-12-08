# Qualified offline Linux defense release; load this image before building.
# Retained C12 is unchanged; source-bound recovery is an explicit third profile.
FROM cad-stage4-trolley:cv-diagnostics-v1@sha256:2a22ae5eb830f628102f226fc16130766d8f09d0fdd97c7e7735023fa7b783a1
RUN python -I -S -B -c "import hashlib,pathlib; p=pathlib.Path('/app/runtime/compact/index.json'); expected='d36ebcef1e4c1dfce260de1f44c2227dadf31763fb159a2dcde28a21d52960cf'; actual=hashlib.sha256(p.read_bytes()).hexdigest(); actual == expected or exit('Wrong defense release index: '+actual)"
# Deployment adapters stay outside the sealed /app runtime.
COPY docker/v36_entrypoint.py docker/v36_storage_migration.py docker/defense_healthcheck.py /opt/cad/
ENTRYPOINT ["python", "-I", "-S", "-B", "/opt/cad/v36_entrypoint.py"]
CMD ["web"]
