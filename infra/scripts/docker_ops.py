"""Operator commands for the Compose stacks selected by cli.py."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile
import time
from uuid import UUID, uuid4


WAIT = ("--wait", "--wait-timeout", "300")
WRITERS = {"web", "worker", "corrections", "tables", "trainer"}
BACKUP_FORMAT = "scanned-drawings-to-cad/backup-v1"
DUMP = "database.dump"
DOCUMENTS = "documents.tar.gz"
MANIFEST = "manifest.json"
CAMBRIA_SHA256 = "84e70ccc1664482f4a960442c7a166c91a1b2cf98ff88c33cb73f79403f66d7b"
QUEUE_STATUS = """
SELECT (SELECT count(*) FROM cad_service_v1.runs WHERE status IN ('queued', 'running'))
     + (SELECT count(*) FROM cad_corrections_v1.proposals WHERE status IN ('queued', 'running'))
     + (SELECT count(*) FROM cad_tables_v1.proposals WHERE status IN ('queued', 'running'));
"""
STORAGE_ID = "SELECT storage_id FROM cad_service_v1.storage_binding WHERE singleton"
HTTP_CHECK = """
import json
import sys
from urllib.request import urlopen

def get(path):
    with urlopen('http://127.0.0.1:8000' + path, timeout=10) as response:
        return json.load(response)

edition = sys.argv[1]
if get('/health').get('status') != 'ok':
    raise SystemExit('Web health endpoint is not ready')
if edition == 'v32':
    version = get('/v1/runtime').get('web_version')
    if version != '32':
        raise SystemExit('Expected Web V32, got ' + repr(version))
else:
    runtime = get('/v1/service-runtime')
    if runtime.get('service_version') != 'V36':
        raise SystemExit('Expected Web V36')
    version = runtime['runtime_version']
print('Web: ' + version)
"""


class ComposeProject:
    def __init__(self, command, root, env):
        self.command, self.root, self.env = command, root, env
        self.config = json.loads(self.compose("config", "--format", "json", capture=True))
        self.name = self.config["name"]
        self.services = self.config["services"]
        self.volumes = {key: value["name"] for key, value in self.config["volumes"].items()}
        self.db = self.services["db"]["environment"]
        self.storage_mount = next(mount["target"] for mount in self.services["web"]["volumes"]
                                  if mount["type"] == "volume" and mount["source"] == "documents")

    def run(self, command, *, capture=False, check=True, stdout=None, **options):
        result = subprocess.run(command, cwd=self.root, env=self.env, check=check,
                                stdout=subprocess.PIPE if capture else stdout, **options)
        return result.stdout

    def compose(self, *args, **options):
        return self.run([*self.command, *args], **options)

    def docker(self, *args, **options):
        return self.run(["docker", *args], **options)

    def sql(self, sql):
        return self.compose("exec", "-T", "db", "psql", "-XAt", "-v", "ON_ERROR_STOP=1",
                            *self.db_args, "-c", sql, capture=True).decode().strip()

    @property
    def db_args(self):
        return "--username", self.db["POSTGRES_USER"], "--dbname", self.db["POSTGRES_DB"]

    @property
    def image(self):
        return self.docker("image", "inspect", "--format", "{{.Id}}", self.services["web"]["image"],
                           capture=True).decode().strip()

    def containers(self):
        ids = self.docker("ps", "--all", "--no-trunc", "--quiet", "--filter",
                          f"label=com.docker.compose.project={self.name}", capture=True).decode().split()
        return json.loads(self.docker("inspect", *ids, capture=True)) if ids else []

    def check_empty(self):
        volumes = set(self.docker("volume", "ls", "--quiet", capture=True).decode().splitlines())
        networks = set(self.docker("network", "ls", "--format", "{{.Name}}", capture=True).decode().splitlines())
        if self.containers() or volumes.intersection(self.volumes.values()) or f"{self.name}_default" in networks:
            raise ValueError(f"Проект {self.name} уже существует. Выберите новое имя через --project.")

    def volume_users(self, volume):
        return set(self.docker("ps", "--no-trunc", "--quiet", "--filter", f"volume={volume}",
                               capture=True).decode().split())

    def document_tar(self, image, mode, stream):
        mount = f"type=volume,source={self.volumes['documents']},target=/documents"
        if mode == "backup":
            self.docker("run", "--rm", "--pull=never", "--network=none", "--user", "0",
                        "--mount", mount + ",readonly", "--entrypoint", "tar", image,
                        "--hard-dereference", "-C", "/documents", "-czf", "-", ".", stdout=stream)
        else:
            self.docker("run", "--rm", "--pull=never", "--network=none", "--user", "0",
                        "--mount", mount, "--entrypoint", "sh", "-i", image, "-ec",
                        'test -z "$(ls -A /documents)" || { echo "Documents volume is not empty" >&2; exit 1; }; '
                        'exec tar --numeric-owner --same-owner -C /documents -xzf -', stdin=stream)

    @contextmanager
    def data_lock(self, image):
        lock_name = f"{self.name}-cad-data-operation"
        lock_id = self.docker("create", "--pull=never", "--name", lock_name, "--entrypoint", "true",
                              image, capture=True).decode().strip()
        try:
            yield
        finally:
            self.docker("rm", "-v", lock_id, capture=True)


def service_of(container):
    return container["Config"]["Labels"].get("com.docker.compose.service")


def main_containers(project):
    return {service_of(container): container for container in project.containers()
            if container["Config"]["Labels"].get("com.docker.compose.oneoff", "false").lower() == "false"}


def healthcheck(project, edition):
    containers = main_containers(project)
    problems = []
    for service in sorted(project.services):
        container = containers.get(service)
        expected = "running"
        if container is None:
            state = "missing"
        else:
            state = container["State"]["Status"]
            if service == "setup":
                expected = "completed"
                if state == "exited" and container["State"]["ExitCode"] == 0:
                    state = "completed"
            elif "healthcheck" in project.services[service]:
                expected = "healthy"
                if state == "running":
                    state = container["State"].get("Health", {}).get("Status", "no health status")
        print(f"{service}: {state}", flush=True)
        if state != expected:
            problems.append(service)
    if problems:
        raise ValueError(f"Проект {project.name} не готов: {', '.join(problems)}.")
    if (containers["web"]["Config"]["Image"] != project.services["web"]["image"]
            or containers["web"]["Image"] != project.image):
        raise ValueError(f"Проект {project.name} запущен с другим образом Web.")
    if project.sql("SELECT 1 FROM cad_service_v1.schema_version WHERE version = 1") != "1":
        raise ValueError(f"Модель данных проекта {project.name} не инициализирована.")
    project.compose("exec", "-T", "web", "python", "-c", HTTP_CHECK, edition)


def preflight(project, stack, build):
    engine = project.docker("info", "--format", "{{.ServerVersion}}", capture=True).decode().strip()
    required = {service["image"] for service in project.services.values() if service.get("pull_policy") == "never"}
    if build:
        required.difference_update(service["image"] for service in project.services.values() if "build" in service)
        if stack == "v36-offline":
            recipe = project.root / project.services["web"]["build"]["dockerfile"]
            base = next(line.split()[1] for line in recipe.read_text(encoding="utf-8").splitlines()
                        if line.startswith("FROM "))
            required.add(base)
    for image in sorted(required):
        project.docker("image", "inspect", "--format", "{{.Id}}", image, capture=True)
    for mount in project.services["web"]["volumes"]:
        if mount["type"] == "bind" and mount["target"] == "/font/Fonts/cambria.ttc":
            path = Path(mount["source"])
            if not path.is_file() or checksum(path)["sha256"] != CAMBRIA_SHA256:
                raise ValueError(f"Cambria отсутствует или SHA-256 не совпадает: {path}.")
    ports = {str(port["published"]) for port in project.services["web"].get("ports", [])}
    ids = project.docker("ps", "--no-trunc", "--quiet", capture=True).decode().split()
    if ports and ids:
        containers = json.loads(project.docker("inspect", *ids, capture=True))
        for container in containers:
            if (container["Config"].get("Labels") or {}).get("com.docker.compose.project") == project.name:
                continue
            bindings = container["NetworkSettings"].get("Ports") or {}
            published = {entry["HostPort"] for key, entries in bindings.items()
                         if key.endswith("/tcp") for entry in entries or ()
                         if entry["HostIp"] in {"0.0.0.0", "127.0.0.1", "::"}}
            if collision := ports.intersection(published):
                raise ValueError(f"Порт {', '.join(sorted(collision))} занят контейнером {container['Name']}.")
    print(f"Docker Engine {engine}, проект {project.name}: предварительная проверка пройдена.")


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "size": path.stat().st_size}


def archive_storage_id(path, storage_mount):
    """Validate the paths before GNU tar can write anything into a volume."""
    identities = []
    seen = set()
    try:
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if (name.is_absolute() or ".." in name.parts or name in seen
                        or not (member.isdir() or member.isfile()) or member.mode & 0o7000):
                    raise ValueError(f"Небезопасный элемент архива документов: {member.name}.")
                if not name.parts and not member.isdir():
                    raise ValueError("Корень архива документов должен быть каталогом.")
                seen.add(name)
                if storage_mount == "/app/artifacts/c12":
                    identity = len(name.parts) == 5 and name.parts[1:] == (
                        "artifacts", "service", "storage", "storage-id.json",
                    )
                else:
                    identity = name.parts == ("storage", "storage-id.json")
                if identity:
                    if not member.isfile() or member.size > 4096:
                        raise ValueError("Неверный файл storage-id.json.")
                    identities.append(str(UUID(json.load(archive.extractfile(member))["storage_id"])))
    except (tarfile.TarError, EOFError, KeyError, TypeError) as error:
        raise ValueError("Архив документов или storage-id.json повреждён.") from error
    # A V36 update keeps a verified copy in the previous runtime directory.
    # Every published copy must still identify the same database storage.
    if len(set(identities)) != 1:
        raise ValueError("Архив должен содержать один идентификатор активного хранилища.")
    return identities[0]


def wait_resumed(project, writers):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        containers = json.loads(project.docker("inspect", *writers, capture=True))
        states = [(item["State"]["Status"], item["State"].get("Health", {}).get("Status"))
                  for item in containers]
        if all(state == "running" and health in {None, "healthy"} for state, health in states):
            return
        if any(state in {"exited", "dead"} or health == "unhealthy" for state, health in states):
            break
        time.sleep(2)
    raise ValueError("Копия сохранена, но не все сервисы исходного проекта вернулись в рабочее состояние.")


def backup(project, directory):
    containers = main_containers(project)
    web = containers.get("web")
    if web is None or web["Config"]["Image"] != project.services["web"]["image"]:
        raise ValueError("Для backup нужен контейнер Web выбранного выпуска.")
    image = web["Image"]
    with project.data_lock(image):
        containers = main_containers(project)
        if ("db" not in containers or not containers["db"]["State"]["Running"]
                or "web" not in containers or containers["web"]["Image"] != image):
            raise ValueError("Для backup нужны работающая БД и контейнер Web выбранного выпуска.")
        for service, volume in (("db", "database"), ("web", "documents")):
            mounts = {mount.get("Name"): mount["Destination"] for mount in containers[service]["Mounts"]}
            expected = next(mount["target"] for mount in project.services[service]["volumes"]
                            if mount["type"] == "volume" and mount["source"] == volume)
            if mounts.get(project.volumes[volume]) != expected:
                raise ValueError(f"Контейнер {service} использует другой том {volume}.")
        writers = [container["Id"] for name, container in containers.items()
                   if name in WRITERS and container["State"]["Running"]]
        users = project.volume_users(project.volumes["documents"]) | project.volume_users(project.volumes["database"])
        if users - {containers["db"]["Id"], *writers}:
            raise ValueError("Тома проекта используются сторонними контейнерами.")
        if project.sql(QUEUE_STATUS) != "0":
            raise ValueError("Дождитесь завершения заданий в очередях перед резервным копированием.")
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        with tempfile.TemporaryDirectory(prefix=".pending-", dir=directory) as staged:
            staged = Path(staged)
            try:
                if writers:
                    project.docker("stop", *writers, capture=True)
                if project.volume_users(project.volumes["documents"]) or project.sql(QUEUE_STATUS) != "0":
                    raise ValueError("После остановки остались активные задания или пользователи тома документов.")
                storage_id = str(UUID(project.sql(STORAGE_ID)))
                server_major = int(project.sql("SHOW server_version_num")) // 10000
                with (staged / DUMP).open("wb") as stream:
                    project.compose("exec", "-T", "db", "pg_dump", "--format=custom", *project.db_args, stdout=stream)
                with (staged / DOCUMENTS).open("wb") as stream:
                    project.document_tar(image, "backup", stream)
                if archive_storage_id(staged / DOCUMENTS, project.storage_mount) != storage_id:
                    raise ValueError("База и архив документов относятся к разным хранилищам.")
                manifest = dict(format=BACKUP_FORMAT, project=project.name, image=image,
                                postgres_major=server_major, storage_mount=project.storage_mount,
                                storage_id=storage_id, files={name: checksum(staged / name) for name in (DUMP, DOCUMENTS)})
                for name in (DUMP, DOCUMENTS):
                    (staged / name).rename(directory / name)
                (staged / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                (staged / MANIFEST).rename(directory / MANIFEST)
            finally:
                if writers:
                    try:
                        project.docker("start", *writers, capture=True)
                    except (OSError, subprocess.CalledProcessError) as error:
                        if (directory / MANIFEST).is_file():
                            raise ValueError(f"Копия сохранена в {directory}, но сервисы не удалось запустить снова.") from error
                        raise
        print(f"Резервная копия проекта {project.name}: {directory}", flush=True)
        if writers:
            wait_resumed(project, writers)


def read_backup(directory):
    manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("format") != BACKUP_FORMAT
            or not {"project", "image", "postgres_major", "storage_mount", "storage_id", "files"} <= manifest.keys()):
        raise ValueError("Неизвестный формат резервной копии.")
    files = manifest["files"]
    if not isinstance(files, dict) or files.keys() != {DUMP, DOCUMENTS}:
        raise ValueError("Манифест должен описывать дамп БД и архив документов.")
    for name in files:
        path = directory / name
        if path.is_symlink() or not path.is_file() or checksum(path) != files[name]:
            raise ValueError(f"Содержимое {name} не совпадает с манифестом.")
    return manifest


def restore(project, directory, edition):
    project.check_empty()
    manifest = read_backup(directory)
    if manifest["project"] == project.name:
        raise ValueError("Для восстановления укажите новое имя проекта.")
    image = project.image
    if image != manifest["image"] or project.storage_mount != manifest["storage_mount"]:
        raise ValueError("Для восстановления нужен исходный образ приложения и его схема хранения.")
    storage_id = archive_storage_id(directory / DOCUMENTS, project.storage_mount)
    if storage_id != manifest["storage_id"]:
        raise ValueError("Идентификатор архива документов не совпадает с манифестом.")
    with project.data_lock(image):
        project.check_empty()
        project.compose("up", "-d", "--no-build", *WAIT, "db")
        for attempt in range(30):
            try:
                project.compose("exec", "-T", "db", "pg_isready", "-h", "127.0.0.1", "-q", *project.db_args)
                break
            except subprocess.CalledProcessError:
                if attempt == 29:
                    raise
                time.sleep(1)
        if int(project.sql("SHOW server_version_num")) // 10000 != manifest["postgres_major"]:
            raise ValueError("Версия PostgreSQL не совместима с резервной копией.")
        # Starting only db does not create the documents volume on all Compose versions.
        labels = {**project.config["volumes"]["documents"].get("labels", {}),
                  "com.docker.compose.project": project.name, "com.docker.compose.volume": "documents"}
        label_options = [value for key, label in labels.items() for value in ("--label", f"{key}={label}")]
        project.docker("volume", "create", *label_options, project.volumes["documents"], capture=True)
        with (directory / DOCUMENTS).open("rb") as stream:
            project.document_tar(image, "restore", stream)
        with (directory / DUMP).open("rb") as stream:
            project.compose("exec", "-T", "db", "pg_restore", "--exit-on-error", "--single-transaction",
                            *project.db_args, stdin=stream)
        if project.sql(STORAGE_ID) != storage_id:
            raise ValueError("Восстановленная база привязана к другому хранилищу. Web не запущен.")
        project.compose("up", "-d", "--no-build", *WAIT)
        healthcheck(project, edition)
    print(f"Резервная копия восстановлена в проект {project.name}.")


def smoke(command, root, env, edition, build, timeout):
    name = f"cad-smoke-{uuid4().hex[:12]}"
    original = ComposeProject([*command, "--project-name", name], root, env)
    original.check_empty()
    config = original.config
    source_release = "/opt/cad/source_healthcheck_v1.py" in config["services"]["web"].get("healthcheck", {}).get("test", [])
    if timeout is None:
        timeout = 2100 if source_release else 900
    config["services"]["web"].pop("ports", None)
    images = {service["image"]: f"scanned-drawings-to-cad:{name}-{key}"
              for key, service in config["services"].items() if build and "build" in service}
    for service in config["services"].values():
        # The first config already selected the active services and profiles.
        service.pop("profiles", None)
        if service.get("image") in images:
            service["image"] = images[service["image"]]
    # Compose interpolates the effective config a second time when reading the temporary file.
    rendered = json.dumps(config).replace("$", "$$")
    with tempfile.TemporaryDirectory(prefix="cad-smoke-") as temp:
        path = Path(temp) / "compose.json"
        path.write_text(rendered, encoding="utf-8")
        isolated = ComposeProject(["docker", "compose", "--project-directory", str(root), "-f", str(path),
                                   "--project-name", name], root, env)
        try:
            wait = ("--wait", "--wait-timeout", "600") if source_release else WAIT
            isolated.compose("up", "-d", "--build" if build else "--no-build", *wait)
            healthcheck(isolated, edition)
            if source_release:
                isolated.compose("exec", "-T", "web", "python", "-I", "-S", "-B",
                                 "/app/docker/smoke_source_release_v1.py", "--output", "/app/artifacts/c12/cli-smoke",
                                 "--timeout", str(timeout))
                return
            script = root / "infra/scripts/smoke/smoke_test.py"
            with script.open("rb") as stream:
                isolated.compose("exec", "-T", "-e", "PYTHONPATH=/app/src:/app/scripts:/app/runtime/algorithm-deps",
                                 "web", "python", "-B", "-", "--edition", edition,
                                 "--url", "http://127.0.0.1:8000", "--timeout", str(timeout), stdin=stream)
        except (ValueError, subprocess.CalledProcessError):
            isolated.compose("logs", "--no-color", "--tail", "40", check=False)
            raise
        finally:
            isolated.compose("down", "--volumes")
            for image in images.values():
                available = isolated.docker("image", "ls", "--quiet", "--filter", f"reference={image}", capture=True)
                if available.strip():
                    isolated.docker("image", "rm", image)


def operate(args, command, root, env, build):
    action, tail = args.action, args.arguments
    edition = "v32" if args.stack in {"v32", "legacy", "gpu", "legacy-gpu"} else "v36"
    if action == "smoke":
        timeout = None
        if len(tail) == 2 and tail[0] == "--timeout" and tail[1].isdigit() and int(tail[1]) > 0:
            timeout = int(tail[1])
        elif tail:
            raise ValueError("Используйте smoke [--timeout SECONDS].")
        smoke(command, root, env, edition, build, timeout)
        return
    if action == "healthcheck":
        if tail not in ([], ["--preflight"]):
            raise ValueError("Используйте healthcheck [--preflight].")
        project = ComposeProject(command, root, env)
        if tail:
            preflight(project, args.stack, build)
        else:
            healthcheck(project, edition)
        return
    if len(tail) != 1:
        raise ValueError(f"Укажите каталог после {action}.")
    if action == "restore" and not args.project:
        raise ValueError("Для restore укажите имя нового проекта через --project перед действием.")
    project = ComposeProject(command, root, env)
    directory = Path(tail[0]).resolve()
    if action == "backup":
        backup(project, directory)
    else:
        restore(project, directory, edition)
