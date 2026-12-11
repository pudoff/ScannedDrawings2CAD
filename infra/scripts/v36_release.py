"""Build and install an offline V36 distribution without retagging existing images."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from shutil import rmtree
import subprocess
import tarfile
from types import SimpleNamespace
from uuid import uuid4

from infra.scripts.docker_ops import CAMBRIA_SHA256, ComposeProject, checksum, smoke


DEFAULT_PROJECT = "scanned-drawings-to-cad-v36-release"
LEGACY_PROJECT = "scanned-drawings-to-cad"
SOURCE_PROJECT = "scanned-drawings-to-cad-source"
SOURCE_RELEASE_PROJECT = DEFAULT_PROJECT + "-source"
DISTRIBUTION_LABEL = "org.scanned-drawings-to-cad.distribution"
VARIANT_LABEL = "org.scanned-drawings-to-cad.variant"
FORMAT = "scanned-drawings-to-cad/v36-release-v1"
PLATFORM = "linux/amd64"
IMAGES = "images.tar"
COMPOSE = "compose.yaml"
MANIFEST = "manifest.json"
IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
HEX_SHA = re.compile(r"[0-9a-f]{64}\Z")
RECIPE = Path("infra/docker/Dockerfile.v36")
ADAPTERS = ("v36_entrypoint.py", "v36_storage_migration.py", "v36_healthcheck.py")


def load_manifest(directory):
    path = directory / MANIFEST
    if not path.is_file():
        raise ValueError(f"Манифест комплекта V36 не найден: {path}. Укажите --bundle DIRECTORY.")
    value = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(value, dict) or value.get("format") != FORMAT or value.get("platform") != PLATFORM
            or value.get("variant", "legacy") not in ("source", "legacy")
            or "font_sha256" not in value
            or value["font_sha256"] != (None if value.get("variant") == "source" else CAMBRIA_SHA256)):
        raise ValueError("Неизвестный формат или платформа комплекта V36.")
    images = value.get("images")
    if (not isinstance(images, dict) or images.keys() != {"web", "db"}
            or any(not isinstance(item, str) or not IMAGE_ID.fullmatch(item) for item in images.values())
            or images["web"] == images["db"]):
        raise ValueError("Манифест должен содержать два закреплённых ID образов.")
    files = value.get("files")
    if not isinstance(files, dict) or files.keys() != {IMAGES, COMPOSE}:
        raise ValueError("Манифест должен описывать архив образов и конфигурацию Compose.")
    for spec in files.values():
        if (not isinstance(spec, dict) or not isinstance(spec.get("sha256"), str)
                or not HEX_SHA.fullmatch(spec["sha256"]) or type(spec.get("size")) is not int or spec["size"] < 1):
            raise ValueError("Неверная запись о контрольной сумме или размере файла.")
    return value


def verify_archive(path, images):
    """Only load archives with the expected two configs and no tag assignments."""
    try:
        with tarfile.open(path, "r:") as archive:
            members = archive.getmembers()
            names = set()
            for entry in members:
                name = PurePosixPath(entry.name)
                if name.is_absolute() or ".." in name.parts or name in names or not (entry.isfile() or entry.isdir()):
                    raise ValueError("Архив образов содержит небезопасные пути или типы файлов.")
                names.add(name)
            if PurePosixPath("repositories") in names and archive_json(archive, "repositories"):
                raise ValueError("Архив выпуска должен содержать образы без тегов, меняющих локальные установки.")
            if PurePosixPath("index.json") in names:
                verify_oci_index(archive, set(images.values()))
            metadata = archive_json(archive, "manifest.json")
            if not isinstance(metadata, list) or len(metadata) != len(images):
                raise ValueError("В архиве должно быть ровно два образа.")
            actual = set()
            for record in metadata:
                if record.get("RepoTags") or record.get("RepoDigests"):
                    raise ValueError("Архив выпуска должен содержать образы без тегов, меняющих локальные установки.")
                config = archive.getmember(record["Config"])
                if not config.isfile() or config.size > 4 * 1024 * 1024:
                    raise ValueError("Неверная конфигурация образа в архиве.")
                data = archive.extractfile(config).read()
                config_json = json.loads(data)
                if (config_json.get("os"), config_json.get("architecture")) != ("linux", "amd64"):
                    raise ValueError("В комплект допускаются только образы linux/amd64.")
                actual.add("sha256:" + hashlib.sha256(data).hexdigest())
            if actual != set(images.values()):
                raise ValueError("ID образов в архиве отличаются от манифеста выпуска.")
    except (tarfile.TarError, KeyError, TypeError, AttributeError) as error:
        raise ValueError("Некорректный архив Docker.") from error


def archive_json(archive, name):
    member = archive.getmember(name)
    if not member.isfile() or member.size > 4 * 1024 * 1024:
        raise ValueError(f"Некорректный файл метаданных Docker: {name}.")
    return json.load(archive.extractfile(member))


def verify_oci_index(archive, images):
    """Newer Docker versions can load name references from the OCI index as well."""
    index = archive_json(archive, "index.json")
    pending = list(index["manifests"])
    visited, configs = set(), set()
    while pending:
        entry = pending.pop()
        annotations = entry.get("annotations") or {}
        if any(annotations.get(key) for key in ("org.opencontainers.image.ref.name", "io.containerd.image.name")):
            raise ValueError("Архив OCI выпуска должен содержать образы без тегов.")
        digest = entry.get("digest", "")
        if not IMAGE_ID.fullmatch(digest):
            raise ValueError("Неверный digest в индексе OCI.")
        if digest in visited:
            continue
        visited.add(digest)
        descriptor = archive_json(archive, "blobs/sha256/" + digest.split(":", 1)[1])
        if "manifests" in descriptor:
            pending.extend(descriptor["manifests"])
        else:
            configs.add(descriptor["config"]["digest"])
    # Docker's compatibility manifest can describe both images when index.json
    # describes only the first one, particularly with mixed image stores.
    if not configs or not configs <= images:
        raise ValueError("ID образов в индексе OCI отличаются от манифеста выпуска.")


def run(command, root, env, *, capture=False, input_data=None):
    return subprocess.run(command, cwd=root, env=env, check=True, input=input_data,
                          stdout=subprocess.PIPE if capture else None).stdout


def local_image(reference, root, env):
    result = run(["docker", "image", "inspect", "--format", "{{json .}}", reference], root, env, capture=True)
    image = json.loads(result)
    if (image["Os"], image["Architecture"]) != ("linux", "amd64"):
        raise ValueError(f"Образ {reference} должен иметь платформу {PLATFORM}.")
    return image["Id"]


def install(directory, root, env):
    manifest = load_manifest(directory)
    for filename, specification in manifest["files"].items():
        path = directory / filename
        if path.is_symlink() or not path.is_file() or checksum(path) != specification:
            raise ValueError(f"Размер или SHA-256 файла {filename} не совпадает с манифестом.")
    verify_archive(directory / IMAGES, manifest["images"])
    run(["docker", "image", "load", "--input", str(directory / IMAGES)], root, env)
    for image in manifest["images"].values():
        if local_image(image, root, env) != image:
            raise ValueError(f"После загрузки не найден образ {image}.")
    print(f"Образы V36 загружены из {directory}.")


def verify_project(project):
    """An explicit project name must never claim a legacy project's volumes."""
    available = set(project.docker("volume", "ls", "--quiet", capture=True).decode().splitlines())
    for name in set(project.volumes.values()) & available:
        labels = json.loads(project.docker("volume", "inspect", "--format", "{{json .Labels}}", name, capture=True))
        if (labels or {}).get(DISTRIBUTION_LABEL) != "v36-release":
            raise ValueError(f"Том {name} принадлежит другой установке. Выберите новый --project.")
        variant = project.config["volumes"]["documents"]["labels"][VARIANT_LABEL]
        if labels.get(VARIANT_LABEL, "legacy") != variant:
            raise ValueError(f"Том {name} относится к другому выпуску V36. Выберите новый --project.")


def portable_compose(config):
    """Freeze the resolved services while leaving operator paths and ports configurable."""
    config.pop("x-app", None)
    config.pop("x-release", None)
    for resource in (*config["volumes"].values(), *config["networks"].values()):
        resource.pop("name", None)
    for service in config["services"].values():
        for mount in service.get("volumes", []):
            if mount["target"] == "/font/Fonts/cambria.ttc":
                mount["source"] = "${CAD_CAMBRIA_TTC:?Set the path to the pinned cambria.ttc}"
    binding = config["services"]["web"]["ports"][0]
    binding["published"] = "${CAD_V36_RELEASE_PORT:-" + str(binding["published"]) + "}"
    return json.dumps(config, indent=2) + "\n"


def build_environment(directory):
    if directory.exists():
        raise ValueError(f"Каталог уже существует: {directory}.")
    env = {key: value for key, value in os.environ.items() if not key.startswith(("COMPOSE_", "CAD_"))}
    env["COMPOSE_DISABLE_ENV_FILE"] = "1"
    return env


def export_bundle(directory, root, prefix, env, images, metadata, *, font=None):
    source = metadata.get("variant") == "source"
    release_args = SimpleNamespace(stack="v36-release", project=None, env_file=None,
                                   port=None, profile=[], bundle=None, font=font)
    command, settings = prefix(release_args, images, source_release=source)
    env.update({key: value for key, value in settings.items()
                if key.startswith("CAD_V36_RELEASE_") or key == "CAD_CAMBRIA_TTC" and font})
    smoke(command, root, env, "v36", False, 2100 if source else 900)
    all_profiles = ComposeProject([*command, "--profile", "training"], root, env)
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        (directory / COMPOSE).write_text(portable_compose(all_profiles.config), encoding="utf-8")
        run(["docker", "image", "save", "--output", str(directory / IMAGES), *images.values()], root, env)
        verify_archive(directory / IMAGES, images)
        manifest = dict(format=FORMAT, platform=PLATFORM, images=images, **metadata,
                        files={name: checksum(directory / name) for name in (IMAGES, COMPOSE)})
        (directory / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        rmtree(directory)
        raise
    print(f"Офлайн-комплект V36 проверен и собран: {directory}.")


def remove_temporary_image(tag, root, env):
    if run(["docker", "image", "ls", "--quiet", "--filter", f"reference={tag}"], root, env, capture=True).strip():
        run(["docker", "image", "rm", tag], root, env)


def package(directory, args, root, prefix):
    env = build_environment(directory)
    if args.font:
        raise ValueError("Актуальный V36 включает DejaVu Sans. Для исторического Cambria используйте package-legacy.")
    if run(["git", "status", "--porcelain"], root, env, capture=True).strip():
        raise ValueError("Перед упаковкой актуального V36 сохраните изменения в Git.")
    config = ComposeProject(["docker", "compose", "--project-directory", str(root), "-f",
                             str(root / COMPOSE)], root, env)
    db_reference = config.services["db"]["image"]
    try:
        db_id = local_image(db_reference, root, env)
    except subprocess.CalledProcessError:
        run(["docker", "pull", "--platform", PLATFORM, db_reference], root, env)
        db_id = local_image(db_reference, root, env)
    revision = run(["git", "rev-parse", "HEAD"], root, env, capture=True).decode().strip()
    build = config.services["web"]["build"]
    tag = "scanned-drawings-to-cad:v36-package-" + uuid4().hex[:12]
    try:
        run(["docker", "build", "--platform", PLATFORM, "--target", build["target"],
             "--file", str(root / build["dockerfile"]), "--tag", tag, build["context"]], root, env)
        images = {"web": local_image(tag, root, env), "db": db_id}
        export_bundle(directory, root, prefix, env, images, dict(variant="source", source_commit=revision,
                      postgres_reference=db_reference, font_sha256=None))
    finally:
        remove_temporary_image(tag, root, env)


def package_legacy(directory, args, root, prefix, base_id):
    env = build_environment(directory)
    font = args.font or os.environ.get("CAD_CAMBRIA_TTC")
    if not font:
        raise ValueError("Укажите --font PATH перед package-legacy.")
    font = Path(font).resolve()
    if not font.is_file() or checksum(font)["sha256"] != CAMBRIA_SHA256:
        raise ValueError(f"Cambria отсутствует или SHA-256 не совпадает: {font}.")
    inputs = (RECIPE, *(Path("infra/scripts/container") / name for name in ADAPTERS))
    revision = run(["git", "rev-parse", "HEAD"], root, env, capture=True).decode().strip()
    for item in inputs:
        committed = run(["git", "show", f"{revision}:{item.as_posix()}"], root, env, capture=True)
        if (root / item).read_bytes() != committed:
            raise ValueError(f"Закоммитьте изменения сборочного входа {item} перед упаковкой.")
    dockerfile = (root / RECIPE).read_text(encoding="utf-8")
    base = next(line.split()[1] for line in dockerfile.splitlines() if line.startswith("FROM "))
    try:
        current_base = local_image(base, root, env)
    except subprocess.CalledProcessError as error:
        raise ValueError(f"Загрузите базовый образ {base} с ID {base_id} перед упаковкой.") from error
    if current_base != base_id:
        raise ValueError(f"Базовый образ {base} должен иметь ID {base_id}.")
    existing = ComposeProject(["docker", "compose", "--project-directory", str(root), "-f",
                               str(root / "infra/compose/compose.v36.yaml")], root, env)
    db_reference = existing.services["db"]["image"]
    db_id = local_image(db_reference, root, env)
    tag = "scanned-drawings-to-cad:v36-package-" + uuid4().hex[:12]
    base_tag = tag + "-base"
    try:
        run(["docker", "image", "tag", current_base, base_tag], root, env)
        frozen_recipe = dockerfile.replace(f"\nFROM {base}\n", f"\nFROM {base_tag}\n", 1)
        if frozen_recipe == dockerfile:
            raise ValueError("Не удалось закрепить базу в Dockerfile V36.")
        run(["docker", "build", "--platform", PLATFORM, "--pull=false", "--network=none", "--file", "-",
             "--tag", tag, str(root)], root, env, input_data=frozen_recipe.encode())
        web_id = local_image(tag, root, env)
        images = {"web": web_id, "db": db_id}
        export_bundle(directory, root, prefix, env, images, dict(source_commit=revision, base_image=base_id,
                      postgres_reference=db_reference, font_sha256=CAMBRIA_SHA256,
                      inputs={item.as_posix(): checksum(root / item)["sha256"] for item in inputs}), font=font)
    finally:
        for temporary_tag in (tag, base_tag):
            remove_temporary_image(temporary_tag, root, env)
