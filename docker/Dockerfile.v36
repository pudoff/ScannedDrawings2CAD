# V36 only: docker compose -f compose.v36.yaml build web.
# Qualified offline Linux release; load this image before building.
# Base image ID: sha256:c886699cb92511c0f3b60e4a0dbfede8722856457ef2cc52463f8504a5cf9909
# An image ID is not a registry manifest digest. See docs/DOCKER_V36.md.
FROM cad-stage4-large-feedback:linux-candidate-v2
RUN python -I -S -B -c "import hashlib,pathlib; p=pathlib.Path('/app/runtime/compact/index.json'); expected='4107800354630c18b3f1e719d18bb481c1f5656c4239efc08eda63d0dc2cda63'; actual=hashlib.sha256(p.read_bytes()).hexdigest(); actual == expected or exit('Wrong V36 release index: '+actual)"
# Keep the sealed /app runtime intact. Deployment adapters live separately.
COPY docker/v36_entrypoint.py docker/v36_storage_migration.py docker/v36_healthcheck.py /opt/cad/
ENTRYPOINT ["python", "-I", "-S", "-B", "/opt/cad/v36_entrypoint.py"]
CMD ["web"]
