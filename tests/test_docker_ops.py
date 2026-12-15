import io
import json
from contextlib import nullcontext
from pathlib import Path
import subprocess
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cli
from infra.scripts import docker_ops


STORAGE_ID = "04bfc9bc-6c8c-4cb0-97e4-6effd6dff501"


def backup_fixture(*, start_fails=False, dump_fails=False):
    containers = {
        "web": {"Id": "web-id", "Image": "sha256:original", "Config": {"Image": "app:current"},
                "State": {"Running": True},
                "Mounts": [{"Name": "test_documents", "Destination": "/app/artifacts/profile-service-v1"}]},
        "db": {"Id": "db-id", "State": {"Running": True},
               "Mounts": [{"Name": "test_database", "Destination": "/var/lib/postgresql"}]},
    }
    state = {"stopped": False, "starts": 0}

    def docker(action, *args, **kwargs):
        if action == "stop":
            state["stopped"] = True
        elif action == "start":
            state["starts"] += 1
            if start_fails:
                raise subprocess.CalledProcessError(1, ["docker", "start"])
            state["stopped"] = False
        elif action == "inspect":
            return json.dumps([{"State": {"Status": "running"}}]).encode()
        else:
            raise AssertionError(action)

    def dump(*args, stdout=None):
        if dump_fails:
            raise OSError("backup destination full")
        stdout.write(b"database snapshot")

    def document_tar(image, mode, stream):
        assert mode == "backup"
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            data = json.dumps({"storage_id": STORAGE_ID}).encode()
            member = tarfile.TarInfo("./storage/storage-id.json")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))

    project = SimpleNamespace(
        name="test", services={
            "web": {"image": "app:current", "volumes": [{"type": "volume", "source": "documents",
                                                          "target": "/app/artifacts/profile-service-v1"}]},
            "db": {"volumes": [{"type": "volume", "source": "database", "target": "/var/lib/postgresql"}]},
        }, volumes={"documents": "test_documents", "database": "test_database"},
        storage_mount="/app/artifacts/profile-service-v1", db_args=("--username", "test", "--dbname", "test"),
        data_lock=lambda image: nullcontext(), docker=docker, compose=dump, document_tar=document_tar,
        volume_users=lambda volume: {"db-id"} if volume == "test_database" else
            (set() if state["stopped"] else {"web-id"}),
        sql=lambda query: {docker_ops.QUEUE_STATUS: "0", docker_ops.STORAGE_ID: STORAGE_ID,
                           "SHOW server_version_num": "180006"}[query],
    )
    return project, containers, state


class DockerOpsTests(unittest.TestCase):
    def test_operator_actions_use_the_selected_compose_project(self):
        cases = (("healthcheck",), ("healthcheck", "--preflight"), ("smoke", "--timeout", "10"),
                 ("backup", "snapshot"), ("restore", "snapshot"))
        for action in cases:
            with self.subTest(action=action), patch.object(docker_ops, "operate") as operation:
                self.assertEqual(cli.main(["docker", "v32", "--project", "cad-test", *action]), 0)
                args, command, root, _, build = operation.call_args.args
                self.assertEqual((args.action, args.arguments), (action[0], list(action[1:])))
                self.assertEqual(command[-2:], ["--project-name", "cad-test"])
                self.assertEqual(root, cli.ROOT)
                self.assertTrue(build)

    def test_restore_requires_an_explicit_project_before_contacting_docker(self):
        with patch.object(docker_ops, "ComposeProject") as project, patch("sys.stderr", new_callable=io.StringIO):
            self.assertEqual(cli.main(["docker", "v32", "restore", "snapshot"]), 1)
        project.assert_not_called()

    def test_archive_accepts_current_v36_identity_alongside_legacy_storage(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / docker_ops.DOCUMENTS
            data = json.dumps({"storage_id": STORAGE_ID}).encode()
            with tarfile.open(path, "w:gz") as archive:
                for location in ("./storage/storage-id.json", "./abcdef/artifacts/service/storage/storage-id.json"):
                    member = tarfile.TarInfo(location)
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
            self.assertEqual(docker_ops.archive_storage_id(path, "/app/artifacts/c12"), STORAGE_ID)
            self.assertEqual(docker_ops.archive_storage_id(path, "/app/artifacts/profile-service-v1"), STORAGE_ID)

    def test_v36_runtime_update_preserves_one_storage_identity(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / docker_ops.DOCUMENTS
            for other in (STORAGE_ID, "a4bfc9bc-6c8c-4cb0-97e4-6effd6dff501"):
                with tarfile.open(path, "w:gz") as archive:
                    for prefix, value in (("0"*16, STORAGE_ID), ("1"*16, other)):
                        data = json.dumps({"storage_id": value}).encode()
                        member = tarfile.TarInfo(f"./{prefix}/artifacts/service/storage/storage-id.json")
                        member.size = len(data)
                        archive.addfile(member, io.BytesIO(data))
                if other == STORAGE_ID:
                    self.assertEqual(docker_ops.archive_storage_id(path, "/app/artifacts/c12"), STORAGE_ID)
                else:
                    with self.assertRaises(ValueError):
                        docker_ops.archive_storage_id(path, "/app/artifacts/c12")

    def test_archive_rejects_traversal_and_link_members(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / docker_ops.DOCUMENTS
            for location, kind in (("../outside", tarfile.REGTYPE), ("/absolute", tarfile.REGTYPE),
                                   ("./link", tarfile.SYMTYPE), ("./hardlink", tarfile.LNKTYPE)):
                with self.subTest(location=location):
                    with tarfile.open(path, "w:gz") as archive:
                        member = tarfile.TarInfo(location)
                        member.type = kind
                        archive.addfile(member)
                    with self.assertRaisesRegex(ValueError, "Небезопасный элемент"):
                        docker_ops.archive_storage_id(path, "/app/artifacts/profile-service-v1")

    def test_restore_rejects_an_archive_with_a_changed_checksum(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for filename in (docker_ops.DUMP, docker_ops.DOCUMENTS):
                (root / filename).write_bytes(b"valid")
            manifest = dict(format=docker_ops.BACKUP_FORMAT, project="original", image="app",
                            postgres_major=18, storage_mount="/app/artifacts/profile-service-v1",
                            storage_id=STORAGE_ID, files={key: docker_ops.checksum(root / key)
                                                          for key in (docker_ops.DUMP, docker_ops.DOCUMENTS)})
            (root / docker_ops.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(docker_ops.read_backup(root), manifest)
            (root / docker_ops.DUMP).write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "не совпадает с манифестом"):
                docker_ops.read_backup(root)

    def test_completed_backup_survives_failure_to_restart_original_services(self):
        project, containers, state = backup_fixture(start_fails=True)
        with tempfile.TemporaryDirectory() as name:
            target = Path(name) / "backup"
            with patch.object(docker_ops, "main_containers", return_value=containers):
                with self.assertRaisesRegex(ValueError, "Копия сохранена"):
                    docker_ops.backup(project, target)
            manifest = docker_ops.read_backup(target)
            self.assertEqual(manifest["storage_id"], STORAGE_ID)
            self.assertEqual((target / docker_ops.DUMP).read_bytes(), b"database snapshot")
            self.assertEqual(docker_ops.archive_storage_id(target / docker_ops.DOCUMENTS,
                                                          project.storage_mount), STORAGE_ID)
            self.assertEqual(state["starts"], 1)

    def test_backup_failure_resumes_services_without_publishing_incomplete_copy(self):
        project, containers, state = backup_fixture(dump_fails=True)
        with tempfile.TemporaryDirectory() as name:
            target = Path(name) / "backup"
            with patch.object(docker_ops, "main_containers", return_value=containers):
                with self.assertRaisesRegex(OSError, "destination full"):
                    docker_ops.backup(project, target)
            self.assertFalse((target / docker_ops.MANIFEST).exists())
            self.assertFalse(state["stopped"])
            self.assertEqual(state["starts"], 1)

    def test_healthcheck_rejects_running_web_from_old_image_after_tag_was_rebuilt(self):
        project = SimpleNamespace(name="test", services={"web": {"image": "app:current"}},
                                  image="sha256:new", sql=Mock(return_value="1"), compose=Mock())
        containers = {"web": {"State": {"Status": "running"}, "Config": {"Image": "app:current"},
                              "Image": "sha256:old"}}
        with patch.object(docker_ops, "main_containers", return_value=containers), patch("sys.stdout", io.StringIO()):
            with self.assertRaisesRegex(ValueError, "другим образом"):
                docker_ops.healthcheck(project, "v36")
        project.sql.assert_not_called()
        project.compose.assert_not_called()

    def test_healthcheck_accepts_running_web_with_selected_immutable_image(self):
        project = SimpleNamespace(name="test", services={"web": {"image": "app:current"}},
                                  image="sha256:current", sql=Mock(return_value="1"), compose=Mock())
        containers = {"web": {"State": {"Status": "running"}, "Config": {"Image": "app:current"},
                              "Image": "sha256:current"}}
        with patch.object(docker_ops, "main_containers", return_value=containers), patch("sys.stdout", io.StringIO()):
            docker_ops.healthcheck(project, "v36")
        project.compose.assert_called_once()

    def test_smoke_build_uses_private_tag_for_all_app_services_and_no_host_port(self):
        production_tag = "scanned-drawings-to-cad:v36-source"
        original = SimpleNamespace(check_empty=Mock(), config={"services": {
            "web": {"image": production_tag, "build": {"context": "."},
                    "ports": [{"published": "8000", "target": 8000}],
                    "healthcheck": {"test": ["CMD", "python", "/opt/cad/source_healthcheck_v1.py"]}},
            "setup": {"image": production_tag}, "worker": {"image": production_tag},
            "db": {"image": "postgres:pinned"},
        }})
        isolated = SimpleNamespace(compose=Mock(), docker=Mock(return_value=b""))
        configs = []

        def project(command, root, env):
            if not configs:
                configs.append(None)
                return original
            config = json.loads(Path(command[command.index("-f") + 1]).read_text("utf8"))
            configs.append(config)
            return isolated

        with patch.object(docker_ops, "ComposeProject", side_effect=project), \
                patch.object(docker_ops, "healthcheck"):
            docker_ops.smoke(["docker", "compose"], Path.cwd(), {}, "v36", True, 60)
        services = configs[1]["services"]
        app_tags = {services[key]["image"] for key in ("setup", "web", "worker")}
        self.assertEqual(len(app_tags), 1)
        self.assertTrue(next(iter(app_tags)).startswith("scanned-drawings-to-cad:cad-smoke-"))
        self.assertNotIn(production_tag, app_tags)
        self.assertNotIn("ports", services["web"])
        self.assertEqual(services["db"]["image"], "postgres:pinned")
        isolated.compose.assert_any_call("up", "-d", "--build", "--wait", "--wait-timeout", "600")
        isolated.compose.assert_any_call("down", "--volumes")
