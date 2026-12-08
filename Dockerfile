# Qualified offline Linux defense release; load this image before building.
# Retained C12 is unchanged; source-bound recovery is an explicit third profile.
FROM cad-stage4-defense:linux-candidate-v2@sha256:9c38bad0c206b482628bfe3efdcc0e4738e57575813e9d98c571d9865faaec2a
RUN python -I -S -B -c "import hashlib,pathlib; p=pathlib.Path('/app/runtime/compact/index.json'); expected='6ee2dc97ad3fc56552d73411e11193b6d66333eb594ffb166c7ac65e7e772a2f'; actual=hashlib.sha256(p.read_bytes()).hexdigest(); actual == expected or exit('Wrong defense release index: '+actual)"
# Deployment adapters stay outside the sealed /app runtime.
COPY docker/v36_entrypoint.py docker/v36_storage_migration.py docker/defense_healthcheck.py /opt/cad/
ENTRYPOINT ["python", "-I", "-S", "-B", "/opt/cad/v36_entrypoint.py"]
CMD ["web"]
