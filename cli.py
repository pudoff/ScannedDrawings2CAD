#!/usr/bin/env python3
"""Launch ScannedDrawings2CAD using only the Python standard library."""

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
COMPOSE = Path("infra/compose")
V32_FILES = (COMPOSE / "compose.yaml",)
GPU_FILES = (COMPOSE / "compose.yaml", COMPOSE / "compose.gpu.yaml")
V36_SOURCE_FILES = (Path("compose.yaml"),)
V36_OFFLINE_FILES = (COMPOSE / "compose.v36.yaml",)
RELEASE_OVERLAY = (COMPOSE / "compose.v36-release.yaml",)
QUALIFICATION_FILES = (COMPOSE / "qualification/compose.stage4.yaml",)
QUALIFICATION_IMAGES = {
    "api-output-guard": "sha256:5b66d8f49d73f63faba4ff0936999219c0a68e63fa26ddfb6a6fce277ce9e456",
    "api-frontend-guard": "sha256:a340280d39716f0dcb596c54ad7251825f24afda435e1e77b7b97af0dfdf5880",
    "large-feedback": "sha256:c886699cb92511c0f3b60e4a0dbfede8722856457ef2cc52463f8504a5cf9909",
}
DEFAULT_DOCKER_STACK = "v36"
RELEASE_STACK = "v36-release"
OPERATOR_ACTIONS = {"healthcheck", "smoke", "backup", "restore"}
RELEASE_ACTIONS = OPERATOR_ACTIONS | {"package", "package-legacy", "install", "up", "config", "ps", "logs", "port", "exec", "check",
                                     "stop", "restart", "down"}
DOCKER_STACKS = {
    "v32": V32_FILES,
    "v36": V36_SOURCE_FILES,
    "v36-offline": V36_OFFLINE_FILES,
    RELEASE_STACK: V36_OFFLINE_FILES + RELEASE_OVERLAY,
    "legacy": V32_FILES,
    "gpu": GPU_FILES,
    "legacy-gpu": GPU_FILES,
    "m7": (COMPOSE / "qualification/compose.unified-v36.yaml",),
    **dict.fromkeys(QUALIFICATION_IMAGES, QUALIFICATION_FILES),
}
TRAINING_STACKS = {"legacy", "gpu", "legacy-gpu"}
LOCAL_BUILDS = {"v32", "v36", "v36-offline"} | TRAINING_STACKS
V36_SOURCE = "515c072"
LEGACY_SOURCE = "bd1c394"
V36_PACKAGE = ROOT / ".unified-service/v36-large-feedback"
RUNTIME_ZIP = "runtime-win-cp314-v31-20261125.zip"
RETAINED_ZIP = "retained-c12-runtime-v1.zip"

DOCKER_HELP = """Стек
  v32                 Web V32 из Git. Первый запуск скачивает зависимости и PostgreSQL.
  v36                 Актуальный V36 / 6.2. Сборка из Git с DejaVu Sans.
  v36-offline         Исторический V36 / 4.2 с локальными образами и Cambria.
  v36-release         Готовый офлайн-выпуск V36. Отдельный проект и порт 8137.
  legacy              V32 с автоматически включённым профилем training.
  gpu / legacy-gpu    V32 с профилем training и NVIDIA GPU для тренера.
  m7                  Изолированный V36/C12. По умолчанию порт 8136.
  api-output-guard    Изолированная поставка V36 с защитой выдачи.
  api-frontend-guard  Изолированная поставка V36 с защитой фронтенда.
  large-feedback      Изолированная поставка V36 для больших PNG.

Действия
  up                 Запуск с обычными для стека параметрами.
  check              Проверка runtime в одноразовом контейнере `web`.
  healthcheck [--preflight]  Состояние запущенного стека или проверка перед стартом.
  smoke [--timeout SECONDS]  Конвертация PNG → DXF во временном проекте (900 с, для V36 из исходников 2100 с).
  backup DIRECTORY   Согласованная копия PostgreSQL и тома документов.
  restore DIRECTORY  Восстановление копии в новый проект с явным --project.
  package DIRECTORY  Собрать и проверить офлайн-комплект актуального V36 из Git.
  package-legacy DIRECTORY  Собрать офлайн-комплект V36 / 4.2 из исторического образа.
  install DIRECTORY  Проверить комплект v36-release и загрузить его образы.
  load-image FILE    Загрузка локального Docker-архива.
  compose ...        Любая команда Compose с исходными параметрами.
  Любое другое действие передаётся Compose, например ps, logs, stop, build, config.

Примеры
  python cli.py docker v32 up
  python cli.py docker v32 --profile training up
  python cli.py docker gpu up
  python cli.py docker v32 logs -f web worker
  python cli.py docker v32 stop
  python cli.py docker v32 compose up -d --wait --wait-timeout 300
  python cli.py docker v32 --project cad-test --port 18095 up
  python cli.py docker m7 --font /path/to/cambria.ttc check
  python cli.py run v36
  python cli.py docker v36-offline load-image ScannedDrawings2CAD-V36-4.2-base.tar
  python cli.py docker v36-offline --font /path/to/cambria.ttc up
  python cli.py docker v36-release install release-assets/v36-release
  python cli.py docker v36-release up

Docker работает в режиме Linux containers с Compose, поддерживающим include.
Приложение рассчитано на linux/amd64. Для Docker Desktop выделите от 6 ГБ памяти.
Файлы Compose используют корневой .env. Web по умолчанию на http://127.0.0.1:8000.
Для GPU нужен доступ Docker к NVIDIA. Для M7 образ можно выбрать через CAD_UNIFIED_IMAGE.
Готовые образы M7 и трёх стендов приёмки загрузите до запуска. Точные выпуски
описаны в docs/M7_LINUX_INSTALL.md и соответствующих docs/STAGE4_*.md.

V36 / 4.2
  Пример up выше относится к чистой установке. Подготовьте базовый образ,
  PostgreSQL и Cambria по docs/DOCKER_V36_OFFLINE.md. --font задаёт CAD_FONT_FILE для
  M7 или CAD_CAMBRIA_TTC для остальных Docker-поставок V36.
  V32 и V36 / 4.2 по умолчанию используют общие имена томов. Для перехода
  с V32 используйте раздел «Переход со старого Docker» в docs/DOCKER_V36_OFFLINE.md.
"""

WINDOWS_HELP = f"""Режимы
  unified  Нативный V36 из репозитория, по умолчанию .unified-service/v36-large-feedback.
  legacy   Прежний V32, установка через setup_repository.py.
  package  Распакованный Windows-пакет V36. Укажите --package PATH.

Действия
  install [параметры]  Установка из архивов выпуска.
  check / open / stop Проверка, запуск и остановка выбранной установки.
  run [параметры]     Передача аргументов исходному лаунчеру.

CLI работает из системного Python. Нативной поставке нужны Windows x64,
CPython 3.14 (для V36 — 3.14.6), Cambria и архивы выпуска. Её установщик
сам создаёт изолированное окружение приложения.

Новая установка V36
  git worktree add --detach ../ScannedDrawings2CAD-v36 {V36_SOURCE}
  py cli.py windows unified --source-checkout ../ScannedDrawings2CAD-v36 install
  Поместите архивы в release-assets/ текущего репозитория или укажите их после
  install через --runtime-archive и --retained-runtime-archive.
  Имена архивов: {RUNTIME_ZIP} и {RETAINED_ZIP}.
  Контрольные суммы хранятся в configs/unified-environment-v1.json
  и configs/retained-c12-runtime-v1.json, в разделе archive.
  Установка сохраняется в --package или .unified-service/v36-large-feedback.

Прежний Windows V32
  Для существующей установки используйте py cli.py windows legacy open.
  Для новой установки из закреплённых исходников выполните:
  git worktree add --detach ../ScannedDrawings2CAD-v32 {LEGACY_SOURCE}
  py cli.py windows legacy --source-checkout ../ScannedDrawings2CAD-v32 install --runtime-archive PATH
  Для запуска из этого каталога повторите --source-checkout. Установщик legacy
  также поддерживает --runtime-url с HTTPS URL архива.

Другие примеры
  py cli.py windows unified check
  py cli.py windows unified open --port 8001 --db-port 55446
  py cli.py windows unified stop
  py cli.py windows legacy open
  py cli.py windows package --package D:\\ScannedDrawings2CAD-v36 install --runtime-archive PATH/{RUNTIME_ZIP}
  py cli.py windows package --package D:\\ScannedDrawings2CAD-v36 open
  py cli.py windows package --package D:\\ScannedDrawings2CAD-v36 stop
"""


def docker_prefix(args, release_images=None, source_release=False):
    env = os.environ.copy()
    files = DOCKER_STACKS[args.stack]
    project = args.project
    if args.stack == RELEASE_STACK:
        from infra.scripts.v36_release import DEFAULT_PROJECT, LEGACY_PROJECT, SOURCE_PROJECT, SOURCE_RELEASE_PROJECT, load_manifest

        if release_images is None:
            bundle = load_manifest(args.bundle or ROOT / "release-assets" / RELEASE_STACK)
            release_images = bundle["images"]
            source_release = bundle.get("variant") == "source"
        project = project or (SOURCE_RELEASE_PROJECT if source_release else DEFAULT_PROJECT)
        if project in {LEGACY_PROJECT, SOURCE_PROJECT}:
            raise ValueError(f"Для {RELEASE_STACK} выберите проект, отличный от {project}.")
        if source_release:
            files = (COMPOSE / "compose.v36-source.yaml",) + RELEASE_OVERLAY
        env["CAD_V36_RELEASE_VARIANT"] = "source" if source_release else "legacy"
        env["CAD_V36_RELEASE_APP"] = release_images["web"]
        env["CAD_V36_RELEASE_DB"] = release_images["db"]
    elif getattr(args, "bundle", None):
        raise ValueError("--bundle используется со стеком v36-release.")
    if args.stack in QUALIFICATION_IMAGES:
        env["CAD_QUALIFICATION_PROJECT"] = f"cad-v36-{args.stack}"
        env["CAD_QUALIFICATION_IMAGE"] = QUALIFICATION_IMAGES[args.stack]
    command = ["docker", "compose", "--project-directory", str(ROOT)]
    for path in files:
        command.extend(["-f", str(ROOT / path)])
    if project:
        command.extend(["--project-name", project])
    if args.env_file:
        command.extend(["--env-file", str(args.env_file.resolve())])
    profiles = list(args.profile)
    if args.stack in TRAINING_STACKS and "training" not in profiles:
        profiles.append("training")
    for profile in profiles:
        command.extend(["--profile", profile])
    if args.port is not None:
        if args.stack not in LOCAL_BUILDS | {"m7", RELEASE_STACK}:
            raise ValueError(f"{args.stack} использует фиксированный порт 8000.")
        port_var = {"m7": "CAD_UNIFIED_HTTP_PORT", RELEASE_STACK: "CAD_V36_RELEASE_PORT"}
        env[port_var.get(args.stack, "CAD_HTTP_PORT")] = str(args.port)
    if args.font:
        if args.stack in LOCAL_BUILDS - {"v36-offline"} or source_release:
            raise ValueError(f"Стек {args.stack} использует шрифт из образа.")
        key = "CAD_FONT_FILE" if args.stack == "m7" else "CAD_CAMBRIA_TTC"
        env[key] = str(args.font.resolve())
    return command, env


def docker_command(args, command_env=None):
    command, env = command_env or docker_prefix(args)
    action, tail = args.action, args.arguments
    if action == "load-image":
        if len(tail) != 1:
            raise ValueError("Укажите один файл Docker-архива после load-image.")
        command = ["docker", "image", "load", "--input", str(Path(tail[0]).resolve())]
    elif action == "check":
        command.extend(["run", "--rm", "--no-deps", "web", "check", *tail])
    elif action == "compose":
        if not tail:
            raise ValueError("После compose укажите действие и параметры Docker Compose.")
        command.extend(tail)
    elif action == "up":
        command.extend(["up", "-d"])
        if args.stack == RELEASE_STACK:
            command.extend(["--no-build", "--pull", "never", "--wait", "--wait-timeout", "600"])
        elif args.stack in LOCAL_BUILDS:
            wait = {"v36": "600", "v36-offline": "240"}.get(args.stack, "300")
            command.extend(["--build", "--wait", "--wait-timeout", wait])
        command.extend(tail)
    else:
        command.extend([action, *tail])
    return command, ROOT, env


def python314():
    if (sys.version_info[:2] == (3, 14) and sys.maxsize > 2**32
            and platform.python_implementation() == "CPython"):
        return [sys.executable]
    if shutil.which("py"):
        return ["py", "-3.14"]
    raise ValueError("Для установки нативного runtime нужен CPython 3.14 x64.")


def windows_command(args):
    if os.name != "nt":
        raise ValueError("Нативный запуск доступен на Windows. Для контейнеров используйте docker.")
    if args.source_checkout and (args.mode == "package"
                                 or (args.mode == "unified" and args.action != "install")):
        raise ValueError("--source-checkout используется для legacy и unified install.")
    if args.mode == "legacy" and args.package:
        raise ValueError("Legacy устанавливается в корне своего checkout и не принимает --package.")
    if args.mode == "package" and not args.package:
        raise ValueError("Укажите каталог распакованного пакета через --package.")

    package = args.package.absolute() if args.package else V36_PACKAGE
    source = args.source_checkout.resolve() if args.source_checkout else ROOT
    action, tail = args.action, args.arguments
    flags = [] if action == "run" else [f"--{action}"]
    if args.mode == "unified":
        interpreter = python314() if action == "install" else [sys.executable]
        if action == "install" and not package.exists():
            if source == ROOT:
                raise ValueError(f"Для новой установки укажите --source-checkout с исходниками {V36_SOURCE}. "
                                 "См. windows --help.")
            if not (source / "run_unified.py").is_file():
                raise ValueError(f"В каталоге исходников отсутствует run_unified.py: {source}")
        if args.source_checkout and action == "install":
            defaults = []
            for flag, archive in (("--runtime-archive", RUNTIME_ZIP),
                                  ("--retained-runtime-archive", RETAINED_ZIP)):
                if not any(value == flag or value.startswith(flag + "=") for value in tail):
                    defaults.extend([flag, str(ROOT / "release-assets" / archive)])
            tail = [*defaults, *tail]
        command = [*interpreter, "-B", str(source / "run_unified.py"),
                   "--package", str(package), *flags, *tail]
    elif action == "install":
        installer = (source / "setup_repository.py" if args.mode == "legacy"
                     else package / "setup_unified_runtime.py")
        command = [*python314(), "-B", str(installer), *tail]
    else:
        root = source if args.mode == "legacy" else package
        interpreter = root / ".venv/Scripts/python.exe"
        if not interpreter.is_file():
            raise ValueError(f"Сначала выполните windows {args.mode} install для этой установки.")
        launcher = "run_service.py" if args.mode == "legacy" else "scripts/start_profiles_v36.py"
        command = [str(interpreter), "-B", str(root / launcher), *flags, *tail]
    return command, None, None


def port_number(text):
    value = int(text)
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError("Порт должен быть в диапазоне 1–65535.")
    return value


def add_docker_options(parser):
    parser.add_argument("--project", help="имя Compose-проекта")
    parser.add_argument("--env-file", type=Path, help="явный путь к файлу настроек")
    parser.add_argument("--profile", action="append", default=[], help="профиль Compose, например training")
    parser.add_argument("--port", type=port_number, help="HTTP-порт стека")
    parser.add_argument("--font", type=Path, help="путь к закреплённому Cambria TTC")


def run_child(command, cwd, env):
    with subprocess.Popen(command, cwd=cwd, env=env) as process:
        while True:
            try:
                status = process.wait()
                return status if status >= 0 else 128 - status
            except KeyboardInterrupt:
                # The child receives terminal Ctrl+C too. Let its launcher stop the service.
                continue


def release_command(args):
    from infra.scripts.v36_release import install, package, package_legacy

    if len(args.arguments) != 1 or args.bundle:
        raise ValueError(f"Используйте {args.action} DIRECTORY после выбора v36-release.")
    directory = Path(args.arguments[0]).resolve()
    if args.action == "package":
        package(directory, args, ROOT, docker_prefix)
    elif args.action == "package-legacy":
        package_legacy(directory, args, ROOT, docker_prefix, QUALIFICATION_IMAGES["large-feedback"])
    else:
        install(directory, ROOT, os.environ.copy())


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Единая точка запуска ScannedDrawings2CAD.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Для CLI достаточно системного Python 3.8+. Pip и .venv не нужны.\n"
               "В PowerShell используйте py вместо python, в Unix — python3.\n\n"
               "Первый запуск: python cli.py run\n"
               "Справка:      python cli.py run --help\n"
               "              python cli.py docker --help\n"
               "              python cli.py windows --help",
    )
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser(
        "run", help="запустить Web V32 или V36 в Docker",
        description="Запустите актуальный Web V36 из исходников (по умолчанию) или явно выберите V32.",
    )
    run.add_argument("stack", nargs="?", choices=("v32", "v36"), default=DEFAULT_DOCKER_STACK)
    add_docker_options(run)
    run.set_defaults(handler=docker_command, action="up", arguments=())

    docker = commands.add_parser(
        "docker", help="Docker Compose на Linux, Windows и macOS",
        description="Выберите стек. Параметры CLI задаются перед действием, параметры Compose — после.",
        epilog=DOCKER_HELP, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    docker.add_argument("stack", choices=DOCKER_STACKS, metavar="STACK")
    add_docker_options(docker)
    docker.add_argument("--bundle", type=Path, help="каталог офлайн-комплекта v36-release")
    docker.add_argument("action", metavar="ACTION")
    docker.add_argument("arguments", nargs=argparse.REMAINDER, metavar="ARGS")
    docker.set_defaults(handler=docker_command)

    windows = commands.add_parser(
        "windows", help="Нативные Windows-поставки",
        description="Выберите поставку. Параметры CLI задаются перед действием, параметры лаунчера — после.",
        epilog=WINDOWS_HELP, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    windows.add_argument("mode", choices=("unified", "legacy", "package"))
    windows.add_argument("--package", type=Path, help="каталог установки V36")
    windows.add_argument("--source-checkout", type=Path, help="checkout точного релиза для legacy или unified install")
    windows.add_argument("action", choices=("install", "check", "open", "stop", "run"))
    windows.add_argument("arguments", nargs=argparse.REMAINDER, metavar="ARGS")
    windows.set_defaults(handler=windows_command)

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        prefix = None
        if args.command == "docker" and args.stack == RELEASE_STACK:
            if args.action not in RELEASE_ACTIONS:
                raise ValueError(f"Действие {args.action} недоступно для v36-release.")
            if args.action in {"package", "package-legacy", "install"}:
                release_command(args)
                return 0
            if args.action == "up" and args.arguments:
                raise ValueError("Укажите параметры v36-release перед up.")
            prefix = docker_prefix(args)
            if args.action != "config":
                from infra.scripts.docker_ops import ComposeProject, preflight
                from infra.scripts.v36_release import verify_project

                project = ComposeProject(prefix[0], ROOT, prefix[1])
                verify_project(project)
                if args.action == "up":
                    preflight(project, RELEASE_STACK, False)
        if args.command == "docker" and args.action in OPERATOR_ACTIONS:
            from infra.scripts.docker_ops import operate

            command, env = prefix or docker_prefix(args)
            operate(args, command, ROOT, env, args.stack in LOCAL_BUILDS)
            return 0
        command, cwd, env = docker_command(args, prefix) if prefix else args.handler(args)
        return run_child(command, cwd, env)
    except (OSError, ValueError) as error:
        print(f"cli: {error}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as error:
        print(f"cli: команда {error.cmd[0]} завершилась с кодом {error.returncode}.", file=sys.stderr)
        return error.returncode if error.returncode > 0 else 128 - error.returncode
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
