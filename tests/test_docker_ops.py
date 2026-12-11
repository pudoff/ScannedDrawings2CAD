import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import cli
from infra.scripts import docker_ops


STORAGE_ID = "04bfc9bc-6c8c-4cb0-97e4-6effd6dff501"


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
