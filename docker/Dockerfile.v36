# syntax=docker/dockerfile:1
# Complete V36 build from this checkout and public dependencies.
FROM python:3.14.6-slim-bookworm@sha256:4c92ffcde4dd6f1ff72a24518f49fd4990b27134987dfa31a733badde66df9f8 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

FROM base AS dependencies
WORKDIR /build
COPY requirements.runtime.lock /build/requirements.runtime.lock
RUN python -m pip install --no-cache-dir --no-compile --no-deps \
    --target /app/runtime/algorithm-deps -r /build/requirements.runtime.lock
RUN PYTHONPATH=/app/runtime/algorithm-deps python -m pip check

FROM dependencies AS build
COPY . /build/source/
RUN python -I -S -B /build/source/docker/prepare_source_release_v1.py /build/source /app

FROM base AS service
WORKDIR /app
COPY --from=build /app/ /app/
COPY docker/v36_entrypoint.py docker/v36_storage_migration.py docker/source_healthcheck_v1.py /opt/cad/
ENV WINDIR=/app/runtime/font CAD_DEMO_OCR_MODELS=/app/artifacts/models/ppocr-v5 \
    CAD_SERVICE_TIMEOUT_SECONDS=1800 XDG_CACHE_HOME=/tmp/cad-startup-cache
RUN groupadd --gid 10001 cad && useradd --uid 10001 --gid cad --no-create-home cad \
    && mkdir -p /app/artifacts/c12 /app/artifacts/.cache \
    && chown cad:cad /app/artifacts/c12 /app/artifacts/.cache
USER cad
RUN python -I -S -B /app/docker/unified_linux_service_v2.py check
EXPOSE 8000
ENTRYPOINT ["python", "-I", "-S", "-B", "/opt/cad/v36_entrypoint.py"]
CMD ["web"]
