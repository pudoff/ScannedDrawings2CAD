"""Build and install an offline V36 distribution without retagging existing images."""

import hashlib
import json
import os
from pathlib import Path
import re
from shutil import rmtree
import subprocess
import tarfile
import tempfile
from types import SimpleNamespace
from uuid import uuid4

from infra.scripts.docker_ops import CAMBRIA_SHA256, ComposeProject, checksum, smoke
from infra.scripts.image_archive import portable_archive, reference, verify_archive


DEFAULT_PROJECT = "scanned-drawings-to-cad-v36-release"
LEGACY_PROJECT = "scanned-drawings-to-cad"
SOURCE_PROJECT = "scanned-drawings-to-cad-source"
SOURCE_RELEASE_PROJECT = DEFAULT_PROJECT + "-source"
DISTRIBUTION_LABEL = "org.scanned-drawings-to-cad.distribution"
VARIANT_LABEL = "org.scanned-drawings-to-cad.variant"
FORMAT = "scanned-drawings-to-cad/v36-release-v1"
PORTABLE_FORMAT = "scanned-drawings-to-cad/v36-release-v2"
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
    if (not isinstance(value, dict) or value.get("format") not in (FORMAT, PORTABLE_FORMAT) or value.get("platform") != PLATFORM
            or value.get("variant", "legacy") not in ("source", "legacy")
            or "font_sha256" not in value
            or value["font_sha256"] != (None if value.get("variant") == "source" else CAMBRIA_SHA256)):
        raise ValueError("Неизвестный формат или платформа комплекта V36.")
    images = value.get("images")
    if not isinstance(images, dict) or images.keys() != {"web", "db"} or images["web"] == images["db"]:
        raise ValueError("Manifest must identify two distinct images")
    if value["format"] == PORTABLE_FORMAT:
        configs = value.get("image_configs")
        if (not isinstance(configs, dict) or configs.keys() != images.keys()
                or any(images[key] != reference(configs[key]) for key in images)):
            raise ValueError("Portable image refs must be derived from config digests")
    elif any(not isinstance(item, str) or not IMAGE_ID.fullmatch(item) for item in images.values()):
        raise ValueError("Legacy manifest must contain pinned image IDs")
    files = value.get("files")
    if not isinstance(files, dict) or files.keys() != {IMAGES, COMPOSE}:
        raise ValueError("Манифест должен описывать архив образов и конфигурацию Compose.")
    for spec in files.values():
        if (not isinstance(spec, dict) or not isinstance(spec.get("sha256"), str)
                or not HEX_SHA.fullmatch(spec["sha256"]) or type(spec.get("size")) is not int or spec["size"] < 1):
            raise ValueError("Неверная запись о контрольной сумме или размере файла.")
    return value



def run(command, root, env, *, capture=False, input_data=None):
    return subprocess.run(command, cwd=root, env=env, check=True, input=input_data,
                          stdout=subprocess.PIPE if capture else None).stdout


def local_image(reference, root, env):
    result = run(["docker", "image", "inspect", "--format", "{{json .}}", reference], root, env, capture=True)
    image = json.loads(result)
    if (image["Os"], image["Architecture"]) != ("linux", "amd64"):
        raise ValueError(f"Образ {reference} должен иметь платформу {PLATFORM}.")
    return image["Id"]


def local_config_digest(image, root, env):
    """Resolve rare equivalent aliases with different OCI transport metadata.

Export by immutable ID, not by a mutable tag. This path is only needed when a
release tag already exists with an ID not present in the incoming archive.
"""
    with tempfile.TemporaryDirectory(prefix="cad-release-identity-") as temporary:
        path = Path(temporary) / "image.tar"
        run(["docker", "image", "save", "--output", str(path), image], root, env)
        with tarfile.open(path, "r:") as archive:
            manifest = archive.getmember("manifest.json")
            if not manifest.isfile() or manifest.size > 4 * 1024 * 1024:
                raise ValueError("Invalid existing image metadata")
            records = json.load(archive.extractfile(manifest))
            if not isinstance(records, list) or len(records) != 1:
                raise ValueError("Existing release ref does not identify one platform image")
            member = archive.getmember(records[0]["Config"])
            if not member.isfile() or member.size > 4 * 1024 * 1024:
                raise ValueError("Invalid existing image config")
            return "sha256:" + hashlib.sha256(archive.extractfile(member).read()).hexdigest()


def install(directory, root, env):
    manifest = load_manifest(directory)
    for filename, specification in manifest["files"].items():
        path = directory / filename
        if path.is_symlink() or not path.is_file() or checksum(path) != specification:
            raise ValueError(f"Размер или SHA-256 файла {filename} не совпадает с манифестом.")
    inventory = verify_archive(directory / IMAGES, manifest["images"], manifest.get("image_configs"))
    accepted = {role: {identity for identity, selected in inventory["identities"].items()
                       if selected == {inventory["configs"][role]}}
                for role in manifest["images"]}
    if manifest["format"] == PORTABLE_FORMAT:
        # Never allow docker load to repoint a pre-existing, different image.
        for role, ref in manifest["images"].items():
            present = run(["docker", "image", "ls", "--quiet", "--filter", f"reference={ref}"],
                          root, env, capture=True).strip()
            if present:
                current = local_image(ref, root, env)
                if current not in accepted[role] and local_config_digest(current, root, env) != inventory["configs"][role]:
                    raise ValueError("Release tag already belongs to a different image: " + ref)
    run(["docker", "image", "load", "--input", str(directory / IMAGES)], root, env)
    for role, image in manifest["images"].items():
        if local_image(image, root, env) not in accepted[role]:
            raise ValueError("Loaded image does not match the verified config or OCI manifest: " + image)
    print(f"V36 images loaded from {directory}.")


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
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        raw = directory / ".source-images.tar"
        run(["docker", "image", "save", "--output", str(raw), *images.values()], root, env)
        references, configs = portable_archive(raw, directory / IMAGES, images)
        raw.unlink()
        portable_command, settings = prefix(release_args, references, source_release=source)
        env.update({key: value for key, value in settings.items()
                    if key.startswith("CAD_V36_RELEASE_") or key == "CAD_CAMBRIA_TTC" and font})
        all_profiles = ComposeProject([*portable_command, "--profile", "training"], root, env)
        (directory / COMPOSE).write_text(portable_compose(all_profiles.config), encoding="utf-8")
        manifest = dict(format=PORTABLE_FORMAT, platform=PLATFORM, images=references,
                        image_configs=configs, source_image_ids=images, **metadata,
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
        # Container builders keep their output only in the build cache unless exported.
        run(["docker", "buildx", "build", "--load", "--platform", PLATFORM, "--target", build["target"],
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
    context = run(["docker", "context", "show"], root, env, capture=True).decode().strip()
    tag = "scanned-drawings-to-cad:v36-package-" + uuid4().hex[:12]
    base_tag = tag + "-base"
    try:
        run(["docker", "image", "tag", current_base, base_tag], root, env)
        frozen_recipe = dockerfile.replace(f"\nFROM {base}\n", f"\nFROM {base_tag}\n", 1)
        if frozen_recipe == dockerfile:
            raise ValueError("Не удалось закрепить базу в Dockerfile V36.")
        # The historical base is local to this daemon, so use its integrated builder.
        run(["docker", "buildx", "build", "--builder", context, "--load", "--platform", PLATFORM,
             "--pull=false", "--network=none", "--file", "-",
             "--tag", tag, str(root)], root, env, input_data=frozen_recipe.encode())
        web_id = local_image(tag, root, env)
        images = {"web": web_id, "db": db_id}
        export_bundle(directory, root, prefix, env, images, dict(source_commit=revision, base_image=base_id,
                      postgres_reference=db_reference, font_sha256=CAMBRIA_SHA256,
                      inputs={item.as_posix(): checksum(root / item)["sha256"] for item in inputs}), font=font)
    finally:
        for temporary_tag in (tag, base_tag):
            remove_temporary_image(temporary_tag, root, env)
