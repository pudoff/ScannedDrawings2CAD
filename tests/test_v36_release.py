import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cli
from infra.scripts import v36_release as release


def manifest(directory, images):
    value = dict(format=release.FORMAT, platform=release.PLATFORM, font_sha256=release.CAMBRIA_SHA256,
                 images=images, files={name: release.checksum(directory / name)
                                      for name in (release.IMAGES, release.COMPOSE)})
    (directory / release.MANIFEST).write_text(json.dumps(value), encoding="utf-8")


def archive_fixture(directory, tags=None):
    images, configs = {}, {}
    for role in ("web", "db"):
        data = json.dumps(dict(os="linux", architecture="amd64", role=role)).encode()
        digest = hashlib.sha256(data).hexdigest()
        images[role] = f"sha256:{digest}"
        configs[f"{digest}.json"] = data
    index = [dict(Config=name, RepoTags=tags, Layers=[]) for name in configs]
    with tarfile.open(directory / release.IMAGES, "w") as archive:
        for name, data in {**configs, "manifest.json": json.dumps(index).encode()}.items():
            item = tarfile.TarInfo(name)
            item.size = len(data)
            archive.addfile(item, io.BytesIO(data))
    (directory / release.COMPOSE).write_text("# fixture\n", encoding="utf-8")
    manifest(directory, images)
    return images


class ReleaseTests(unittest.TestCase):
    def test_install_checks_files_and_pins_images(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            images = archive_fixture(directory)
            with patch.object(release, "run") as docker, patch.object(release, "local_image", side_effect=lambda image, *_: image):
                release.install(directory, cli.ROOT, {})
                docker.assert_called_once_with(["docker", "image", "load", "--input", str(directory / release.IMAGES)], cli.ROOT, {})
            with (directory / release.IMAGES).open("ab") as archive:
                archive.write(b"tampered")
            with patch.object(release, "run") as docker, self.assertRaisesRegex(ValueError, "SHA-256"):
                release.install(directory, cli.ROOT, {})
            docker.assert_not_called()
            self.assertEqual(release.load_manifest(directory)["images"], images)

    def test_archive_cannot_retag_images(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            images = archive_fixture(directory, ["scanned-drawings-to-cad:v36-4.2-local"])
            with self.assertRaisesRegex(ValueError, "без тегов"):
                release.verify_archive(directory / release.IMAGES, images)

    def test_oci_index_cannot_assign_legacy_tags(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            images = archive_fixture(directory)
            index = dict(manifests=[dict(digest=images["web"], annotations={
                "org.opencontainers.image.ref.name": "scanned-drawings-to-cad:v36-4.2-local",
            })])
            data = json.dumps(index).encode()
            with tarfile.open(directory / release.IMAGES, "a") as archive:
                item = tarfile.TarInfo("index.json")
                item.size = len(data)
                archive.addfile(item, io.BytesIO(data))
            with self.assertRaisesRegex(ValueError, "OCI.*без тегов"):
                release.verify_archive(directory / release.IMAGES, images)

    def test_partial_oci_index_is_compatible_with_complete_docker_manifest(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            images = archive_fixture(directory)
            descriptor = json.dumps(dict(config=dict(digest=images["web"]))).encode()
            digest = hashlib.sha256(descriptor).hexdigest()
            index = json.dumps(dict(manifests=[dict(digest=f"sha256:{digest}")])).encode()
            with tarfile.open(directory / release.IMAGES, "a") as archive:
                for path, data in (("index.json", index), (f"blobs/sha256/{digest}", descriptor)):
                    item = tarfile.TarInfo(path)
                    item.size = len(data)
                    archive.addfile(item, io.BytesIO(data))
            release.verify_archive(directory / release.IMAGES, images)

    def test_project_cannot_reuse_a_legacy_volume(self):
        project = SimpleNamespace(volumes={"documents": "example_documents"}, docker=Mock(
            side_effect=[b"example_documents\n", b'{"com.docker.compose.project":"example"}'],
        ))
        with self.assertRaisesRegex(ValueError, "другой установке"):
            release.verify_project(project)

    def test_release_up_is_offline_and_uses_its_own_project(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            images = archive_fixture(directory)
            args = SimpleNamespace(stack="v36-release", bundle=directory, project=None, env_file=None,
                                   profile=[], port=18037, font=None, action="up", arguments=[])
            command, _, env = cli.docker_command(args)
            self.assertIn(release.DEFAULT_PROJECT, command)
            self.assertEqual(env["CAD_V36_RELEASE_APP"], images["web"])
            self.assertEqual(env["CAD_V36_RELEASE_PORT"], "18037")
            self.assertEqual(command[-8:], ["up", "-d", "--no-build", "--pull", "never", "--wait", "--wait-timeout", "300"])
            args.project = release.LEGACY_PROJECT
            with self.assertRaisesRegex(ValueError, "выберите проект"):
                cli.docker_command(args)
