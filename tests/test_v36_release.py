import hashlib
import gzip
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
from infra.scripts import image_archive


def manifest(directory, images):
    value = dict(format=release.FORMAT, platform=release.PLATFORM, font_sha256=release.CAMBRIA_SHA256,
                 images=images, files={name: release.checksum(directory / name)
                                      for name in (release.IMAGES, release.COMPOSE)})
    (directory / release.MANIFEST).write_text(json.dumps(value), encoding="utf-8")


def archive_fixture(directory, tags=None):
    images, configs = {}, {}
    for role in ("web", "db"):
        data = json.dumps(dict(os="linux", architecture="amd64", role=role,
                               rootfs=dict(type="layers", diff_ids=[]))).encode()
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


def add_entries(path, entries):
    with tarfile.open(path, "a") as archive:
        for name, data in entries.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def oci_fixture(directory):
    """A containerd export: index IDs, unfetched architectures, and attestations."""
    configs = archive_fixture(directory)
    path = directory / release.IMAGES
    entries, images, roots = {}, {}, []
    with tarfile.open(path) as archive:
        for role, config in configs.items():
            entries[image_archive.blob_name(config)] = archive.extractfile(config[7:]+".json").read()
            manifest = image_archive.encoded(dict(config=dict(digest=config), layers=[]))
            manifest_id = image_archive.digest_bytes(manifest)
            entries[image_archive.blob_name(manifest_id)] = manifest
            children = [dict(digest=manifest_id, platform=dict(os="linux", architecture="amd64")),
                        dict(digest="sha256:"+"c"*64, platform=dict(os="linux", architecture="arm64")),
                        dict(digest="sha256:"+"d"*64, platform=dict(os="unknown", architecture="unknown"))]
            index = image_archive.encoded(dict(manifests=children))
            images[role] = image_archive.digest_bytes(index)
            entries[image_archive.blob_name(images[role])] = index
            roots.append(dict(digest=images[role]))
    entries["index.json"] = image_archive.encoded(dict(manifests=roots))
    add_entries(path, entries)
    return images, configs


def portable_fixture(directory, modern=False):
    images = oci_fixture(directory)[0] if modern else archive_fixture(directory)
    original = directory / "original.tar"
    (directory / release.IMAGES).rename(original)
    refs, configs = image_archive.portable_archive(original, directory / release.IMAGES, images)
    value = dict(format=release.PORTABLE_FORMAT, platform=release.PLATFORM, variant="source", font_sha256=None,
                 images=refs, image_configs=configs,
                 files={name: release.checksum(directory / name) for name in (release.IMAGES, release.COMPOSE)})
    (directory / release.MANIFEST).write_text(json.dumps(value), encoding="utf-8")
    return refs, configs


def layered_fixture(directory, compressed=False, wrong_diff=False, corrupt=False):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        member = tarfile.TarInfo("hello.txt")
        member.size = 5
        archive.addfile(member, io.BytesIO(b"hello"))
    layer = stream.getvalue()
    diff_id = "sha256:" + ("0" * 64 if wrong_diff else hashlib.sha256(layer).hexdigest())
    payload = gzip.compress(layer, mtime=0) if compressed else layer
    if corrupt:
        payload = payload[:-8]
    images, entries, records = {}, {}, []
    for role in ("web", "db"):
        config = image_archive.encoded(dict(os="linux", architecture="amd64", role=role,
                                             rootfs=dict(type="layers", diff_ids=[diff_id])))
        images[role] = image_archive.digest_bytes(config)
        config_path = images[role][7:] + ".json"
        layer_path = role + "/layer.tar"
        entries[config_path], entries[layer_path] = config, payload
        records.append(dict(Config=config_path, RepoTags=None, Layers=[layer_path]))
    entries["manifest.json"] = json.dumps(records).encode()
    with tarfile.open(directory / release.IMAGES, "w") as archive:
        for path, data in entries.items():
            member = tarfile.TarInfo(path)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return images


class ReleaseTests(unittest.TestCase):
    def test_nonempty_raw_and_gzip_layers_produce_the_same_config_refs(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            refs = []
            for compressed in (False, True):
                directory = root / str(compressed)
                directory.mkdir()
                images = layered_fixture(directory, compressed)
                original = directory / "original.tar"
                (directory / release.IMAGES).rename(original)
                references, configs = image_archive.portable_archive(original, directory / release.IMAGES, images)
                self.assertEqual(configs, images)
                refs.append(references)
                release.verify_archive(directory / release.IMAGES, references, configs)
            self.assertEqual(*refs)

    def test_nonempty_layers_must_match_config_diff_ids(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            for compressed in (False, True):
                images = layered_fixture(directory, compressed, wrong_diff=True)
                with self.subTest(compressed=compressed), self.assertRaisesRegex(ValueError, "rootfs diff ID"):
                    release.verify_archive(directory / release.IMAGES, images)

    def test_truncated_gzip_layer_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            images = layered_fixture(directory, compressed=True, corrupt=True)
            with self.assertRaisesRegex(ValueError, "Invalid gzip"):
                release.verify_archive(directory / release.IMAGES, images)

    def test_portable_oci_index_requires_complete_unique_image_coverage(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            images, configs = portable_fixture(directory)
            path = directory / release.IMAGES
            with tarfile.open(path) as archive:
                entries = {item.name: archive.extractfile(item).read() for item in archive if item.isfile()}
            roots = json.loads(entries["index.json"])["manifests"]
            for selected in ([], roots[:1], [roots[0], roots[0]]):
                changed = dict(entries)
                changed["index.json"] = json.dumps(dict(manifests=selected)).encode()
                with tarfile.open(path, "w") as archive:
                    for entry, data in changed.items():
                        member = tarfile.TarInfo(entry)
                        member.size = len(data)
                        archive.addfile(member, io.BytesIO(data))
                with self.subTest(roots=len(selected)), self.assertRaisesRegex(ValueError, "exactly once"):
                    release.verify_archive(path, images, configs)

    def test_nested_containerd_name_cannot_use_an_unqualified_short_tag(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            images, configs = portable_fixture(directory)
            path = directory / release.IMAGES
            with tarfile.open(path) as archive:
                entries = {item.name: archive.extractfile(item).read() for item in archive if item.isfile()}
            index = json.loads(entries["index.json"])
            root = index["manifests"][0]
            child = json.loads(json.dumps(root))
            child["annotations"]["io.containerd.image.name"] = images["web"].split(":", 1)[1]
            nested = image_archive.encoded(dict(manifests=[child]))
            digest = image_archive.digest_bytes(nested)
            entries[image_archive.blob_name(digest)] = nested
            root.update(digest=digest, size=len(nested))
            entries["index.json"] = json.dumps(index).encode()
            with tarfile.open(path, "w") as archive:
                for entry, data in entries.items():
                    member = tarfile.TarInfo(entry)
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
            with self.assertRaisesRegex(ValueError, "OCI.*release-only"):
                release.verify_archive(path, images, configs)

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
            with self.assertRaisesRegex(ValueError, "OCI.*release-only"):
                release.verify_archive(directory / release.IMAGES, images)

    def test_partial_oci_index_is_compatible_with_complete_docker_manifest(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            images = archive_fixture(directory)
            descriptor = json.dumps(dict(config=dict(digest=images["web"]))).encode()
            digest = hashlib.sha256(descriptor).hexdigest()
            index = json.dumps(dict(manifests=[dict(digest=f"sha256:{digest}")])).encode()
            with tarfile.open(directory / release.IMAGES) as archive:
                config = archive.extractfile(images["web"][7:] + ".json").read()
            with tarfile.open(directory / release.IMAGES, "a") as archive:
                for path, data in (("index.json", index), (f"blobs/sha256/{digest}", descriptor),
                                   (image_archive.blob_name(images["web"]), config)):
                    item = tarfile.TarInfo(path)
                    item.size = len(data)
                    archive.addfile(item, io.BytesIO(data))
            release.verify_archive(directory / release.IMAGES, images)

    def test_containerd_index_ids_do_not_require_unfetched_foreign_architectures(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            images, configs = oci_fixture(directory)
            self.assertNotEqual(images, configs)
            verified = release.verify_archive(directory / release.IMAGES, images)
            self.assertEqual(verified["configs"], configs)

    def test_tampered_oci_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            images, _ = oci_fixture(directory)
            path = directory / release.IMAGES
            with tarfile.open(path) as original:
                entries = {item.name: original.extractfile(item).read() for item in original if item.isfile()}
            entries[image_archive.blob_name(images["web"])] += b" "
            with tarfile.open(path, "w") as archive:
                for entry, data in entries.items():
                    member = tarfile.TarInfo(entry)
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                release.verify_archive(path, images)

    def test_classic_and_containerd_exports_have_the_same_portable_references(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            refs = []
            for modern in (False, True):
                directory = root / str(modern)
                directory.mkdir()
                images, configs = portable_fixture(directory, modern)
                refs.append(images)
                self.assertEqual(release.load_manifest(directory)["image_configs"], configs)
                inventory = release.verify_archive(directory / release.IMAGES, images, configs)
                self.assertEqual(inventory["configs"], configs)
            self.assertEqual(*refs)

    def test_portable_install_accepts_both_docker_store_identity_types(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            images, configs = portable_fixture(directory)
            inventory = release.verify_archive(directory / release.IMAGES, images, configs)
            for store in ("classic", "containerd"):
                resolved = {}
                for role, ref in images.items():
                    resolved[ref] = configs[role] if store == "classic" else next(
                        key for key, selected in inventory["identities"].items()
                        if key != configs[role] and selected == {configs[role]})
                with self.subTest(store=store), patch.object(release, "run", return_value=b"") as docker, \
                        patch.object(release, "local_image", side_effect=lambda image, *_: resolved[image]):
                    release.install(directory, cli.ROOT, {})
                    self.assertEqual(sum(call.args[0][1:3] == ["image", "load"]
                                         for call in docker.call_args_list), 1)

    def test_portable_install_never_repoints_a_conflicting_existing_release_tag(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            portable_fixture(directory)
            with patch.object(release, "run", return_value=b"existing\n") as docker, \
                    patch.object(release, "local_image", return_value="sha256:"+"e"*64), \
                    patch.object(release, "local_config_digest", return_value="sha256:"+"e"*64), \
                    self.assertRaisesRegex(ValueError, "already belongs"):
                release.install(directory, cli.ROOT, {})
            self.assertTrue(all(call.args[0][1:3] != ["image", "load"] for call in docker.call_args_list))

    def test_existing_same_config_with_other_transport_metadata_is_not_a_conflict(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            refs, configs = portable_fixture(directory)
            existing = ["sha256:"+"a"*64, "sha256:"+"b"*64]
            with patch.object(release, "run", return_value=b"existing\n") as docker, \
                    patch.object(release, "local_image", side_effect=existing + list(configs.values())), \
                    patch.object(release, "local_config_digest", side_effect=list(configs.values())) as inspect:
                release.install(directory, cli.ROOT, {})
            self.assertEqual(inspect.call_count, 2)
            self.assertEqual(sum(call.args[0][1:3] == ["image", "load"] for call in docker.call_args_list), 1)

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
            self.assertEqual(command[-8:], ["up", "-d", "--no-build", "--pull", "never", "--wait", "--wait-timeout", "600"])
            args.project = release.LEGACY_PROJECT
            with self.assertRaisesRegex(ValueError, "выберите проект"):
                cli.docker_command(args)
