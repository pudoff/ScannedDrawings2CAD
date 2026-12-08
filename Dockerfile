# Qualified offline Linux defense release; load this image before building.
# Retained C12 is unchanged; source-bound recovery is an explicit third profile.
FROM cad-stage4-defense:linux-ui-candidate-v1@sha256:7a16dd58586743d09718c27c191ed069fdd00713a35e34637aac2a257f1e96f1
RUN python -I -S -B -c "import hashlib,pathlib; p=pathlib.Path('/app/runtime/compact/index.json'); expected='e8a2ed37fa8d2256478af0b5788b673c07c0096197d17b3e13efe5c6289dd982'; actual=hashlib.sha256(p.read_bytes()).hexdigest(); actual == expected or exit('Wrong defense release index: '+actual)"
# Deployment adapters stay outside the sealed /app runtime.
COPY docker/v36_entrypoint.py docker/v36_storage_migration.py docker/defense_healthcheck.py /opt/cad/
ENTRYPOINT ["python", "-I", "-S", "-B", "/opt/cad/v36_entrypoint.py"]
CMD ["web"]
