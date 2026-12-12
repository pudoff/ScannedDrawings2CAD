"""Validate Docker archives and produce portable, content-addressed releases.

Classic Docker identifies an image by its config; containerd identifies the OCI
manifest/index. The exported archive gives both loaders the same dedicated tag,
derived from the config digest, without touching any ordinary application tag.
"""

import copy
import gzip
import hashlib
import io
import json
from pathlib import PurePosixPath
import re
import tarfile
import zlib


DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
NAMESPACE = "scanned-drawings-to-cad-release"
OCI = "application/vnd.oci.image."


def reference(config):
    if not isinstance(config, str) or not DIGEST.fullmatch(config):
        raise ValueError("Invalid image config digest")
    return NAMESPACE + ":sha256-" + config.split(":", 1)[1]


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest_bytes(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def blob_name(digest):
    if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
        raise ValueError("Invalid OCI digest")
    return "blobs/sha256/" + digest.split(":", 1)[1]


def json_member(archive, name, digest=None):
    member = archive.getmember(name)
    if not member.isfile() or member.size > 4 * 1024 * 1024:
        raise ValueError("Invalid image metadata: " + name)
    data = archive.extractfile(member).read()
    if digest is not None and digest_bytes(data) != digest:
        raise ValueError("OCI metadata digest mismatch: " + name)
    return json.loads(data)


def file_descriptor(archive, name):
    member = archive.getmember(name)
    if not member.isfile():
        raise ValueError("Image payload must be a regular file: " + name)
    sha = hashlib.sha256()
    with archive.extractfile(member) as stream:
        magic = stream.read(4)
        sha.update(magic)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    media = OCI + "layer.v1.tar"
    if magic.startswith(b"\x1f\x8b"):
        media += "+gzip"
    elif magic == b"\x28\xb5\x2f\xfd":
        # A zstd layer is not readable by every supported classic Docker loader.
        raise ValueError("Use gzip or uncompressed layers for a portable Docker release")
    return dict(digest="sha256:" + sha.hexdigest(), size=member.size, mediaType=media)


def check_annotations(entry, allowed):
    annotations = entry.get("annotations") or {}
    for key in ("org.opencontainers.image.ref.name", "io.containerd.image.name"):
        value = annotations.get(key)
        if value and value not in allowed[key]:
            raise ValueError("OCI image names must be absent or verified release-only tags")


def verify_layer(archive, path, descriptor, diff_id):
    if not isinstance(diff_id, str) or not DIGEST.fullmatch(diff_id):
        raise ValueError("Invalid config layer diff ID")
    if descriptor["mediaType"] == OCI + "layer.v1.tar":
        actual = descriptor["digest"]
    else:
        digest = hashlib.sha256()
        try:
            with archive.extractfile(path) as raw, gzip.GzipFile(fileobj=raw) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        except (OSError, EOFError, zlib.error) as error:
            raise ValueError("Invalid gzip image layer") from error
        actual = "sha256:" + digest.hexdigest()
    if actual != diff_id:
        raise ValueError("Image layer differs from the config rootfs diff ID")


def inspect_archive(archive, images, configs=None):
    """Return verified payloads and every selected manifest/index identity.

Unfetched foreign architectures and attestation descriptors can remain in a
multi-platform index. Only linux/amd64 payloads are exported by Docker save.
"""
    names = set()
    for entry in archive.getmembers():
        name = PurePosixPath(entry.name)
        if name.is_absolute() or ".." in name.parts or name in names or not (entry.isfile() or entry.isdir()):
            raise ValueError("Unsafe or duplicate path in Docker archive")
        names.add(name)
    if PurePosixPath("repositories") in names and json_member(archive, "repositories"):
        raise ValueError("Archive must be without legacy tag assignments (без тегов)")
    records = json_member(archive, "manifest.json")
    if not isinstance(records, list) or len(records) != len(images):
        raise ValueError("Expected exactly two Docker image records")
    portable = configs is not None
    allowed = {"org.opencontainers.image.ref.name": set(), "io.containerd.image.name": set()}
    if portable:
        if set(configs) != set(images) or any(images[k] != reference(configs[k]) for k in images):
            raise ValueError("Release refs must be derived from the verified config digests")
        for ref in images.values():
            allowed["io.containerd.image.name"].update((ref, "docker.io/library/" + ref))
            allowed["org.opencontainers.image.ref.name"].update((ref, "docker.io/library/" + ref,
                                                                ref.split(":", 1)[1]))
    payloads = {}
    for record in records:
        config = json_member(archive, record["Config"])
        raw = archive.extractfile(record["Config"]).read()
        config_id = digest_bytes(raw)
        if (config.get("os"), config.get("architecture")) != ("linux", "amd64"):
            raise ValueError("Only linux/amd64 images may be distributed")
        expected_tags = [reference(config_id)] if portable else []
        if (record.get("RepoTags") or []) != expected_tags or record.get("RepoDigests"):
            raise ValueError("Archive must be without ordinary tags (без тегов) or use exact release-only refs")
        if config_id in payloads:
            raise ValueError("The two image records must have different configs")
        layers = record["Layers"]
        if not isinstance(layers, list):
            raise ValueError("Invalid Docker layer inventory")
        descriptors = [file_descriptor(archive, path) for path in layers]
        rootfs = config.get("rootfs", {})
        diff_ids = rootfs.get("diff_ids")
        if rootfs.get("type") != "layers" or not isinstance(diff_ids, list) or len(diff_ids) != len(descriptors):
            raise ValueError("Config and layer counts differ")
        for path, expected, descriptor in zip(layers, diff_ids, descriptors):
            verify_layer(archive, path, descriptor, expected)
        payloads[config_id] = dict(config_path=record["Config"], config_bytes=raw,
                                   layers=list(zip(layers, descriptors)))
    identities = {config: {config} for config in payloads}
    active = set()

    def visit(entry):
        check_annotations(entry, allowed)
        platform = entry.get("platform")
        if platform and (platform.get("os"), platform.get("architecture")) != ("linux", "amd64"):
            return set()
        digest = entry["digest"]
        if digest in identities and digest not in payloads:
            return identities[digest]
        if digest in active:
            raise ValueError("Cyclic OCI image graph")
        active.add(digest)
        path = blob_name(digest)
        document = json_member(archive, path, digest)
        if "size" in entry and entry["size"] != archive.getmember(path).size:
            raise ValueError("OCI metadata size mismatch")
        if "manifests" in document:
            selected = set()
            for child in document["manifests"]:
                selected.update(visit(child))
        else:
            config_id = document["config"]["digest"]
            if config_id not in payloads:
                raise ValueError("OCI image config is outside the Docker inventory")
            json_member(archive, blob_name(config_id), config_id)
            payload = payloads[config_id]
            actual_layers = [(item["digest"], item["size"]) for _, item in payload["layers"]]
            declared_layers = [(item["digest"], item["size"]) for item in document.get("layers", [])]
            if actual_layers != declared_layers:
                raise ValueError("OCI and Docker layer inventories differ")
            selected = {config_id}
        active.remove(digest)
        identities[digest] = selected
        return selected

    if portable and (PurePosixPath("index.json") not in names or PurePosixPath("oci-layout") not in names):
        raise ValueError("Portable release requires a complete OCI index and layout")
    if portable and json_member(archive, "oci-layout").get("imageLayoutVersion") != "1.0.0":
        raise ValueError("Invalid portable OCI layout")
    if PurePosixPath("index.json") in names:
        roots = json_member(archive, "index.json")["manifests"]
        covered = []
        for root in roots:
            selected = visit(root)
            if portable:
                if len(selected) != 1:
                    raise ValueError("Portable OCI root must select one linux/amd64 image")
                ref = reference(next(iter(selected)))
                annotations = root.get("annotations") or {}
                if annotations.get("io.containerd.image.name") != "docker.io/library/" + ref:
                    raise ValueError("OCI root ref does not match its config digest")
                if annotations.get("org.opencontainers.image.ref.name") != ref.split(":", 1)[1]:
                    raise ValueError("OCI short ref does not match its config digest")
                covered.append(next(iter(selected)))
        if portable and (len(covered) != len(payloads) or set(covered) != payloads.keys()):
            raise ValueError("Portable OCI index must cover every image exactly once")
    resolved = {}
    for role, image in images.items():
        selected = {configs[role]} if portable else identities.get(image, set())
        if len(selected) != 1 or not selected <= payloads.keys():
            raise ValueError("Image ID is not a verified config/manifest/index in this archive")
        resolved[role] = next(iter(selected))
    if set(resolved.values()) != payloads.keys():
        raise ValueError("Archive configs differ from the release inventory")
    return dict(configs=resolved, payloads=payloads, identities=identities)


def verify_archive(path, images, configs=None):
    try:
        with tarfile.open(path, "r:") as archive:
            return inspect_archive(archive, images, configs)
    except (tarfile.TarError, KeyError, TypeError, AttributeError) as error:
        raise ValueError("Invalid Docker archive") from error


def portable_archive(source, destination, images):
    """Write a dual-format archive with tags only in our config-addressed namespace."""
    with tarfile.open(source, "r:") as original:
        inventory = inspect_archive(original, images)
        configs = inventory["configs"]
        refs = {role: reference(config) for role, config in configs.items()}
        compatibility, roots, written = [], [], set()
        with tarfile.open(destination, "w") as target:
            def put(name, data):
                if name in written:
                    return
                member = tarfile.TarInfo(name)
                member.size, member.mode = len(data), 0o644
                target.addfile(member, io.BytesIO(data))
                written.add(name)

            for role, config in configs.items():
                payload = inventory["payloads"][config]
                put(blob_name(config), payload["config_bytes"])
                layers = []
                for path, descriptor in payload["layers"]:
                    name = blob_name(descriptor["digest"])
                    if name not in written:
                        member = copy.copy(original.getmember(path))
                        member.name, member.pax_headers = name, {}
                        target.addfile(member, original.extractfile(path))
                        written.add(name)
                    layers.append(descriptor)
                manifest = encoded(dict(schemaVersion=2, mediaType=OCI + "manifest.v1+json",
                    config=dict(mediaType=OCI + "config.v1+json", digest=config,
                                size=len(payload["config_bytes"])), layers=layers))
                digest = digest_bytes(manifest)
                put(blob_name(digest), manifest)
                ref = refs[role]
                roots.append(dict(mediaType=OCI + "manifest.v1+json", digest=digest, size=len(manifest),
                    platform=dict(os="linux", architecture="amd64"), annotations={
                        "io.containerd.image.name": "docker.io/library/" + ref,
                        "org.opencontainers.image.ref.name": ref.split(":", 1)[1]}))
                compatibility.append(dict(Config=blob_name(config), RepoTags=[ref],
                                           Layers=[blob_name(layer["digest"]) for layer in layers]))
            put("index.json", encoded(dict(schemaVersion=2, mediaType=OCI + "index.v1+json", manifests=roots)))
            put("oci-layout", encoded({"imageLayoutVersion": "1.0.0"}))
            put("manifest.json", encoded(compatibility))
    verify_archive(destination, refs, configs)
    return refs, configs
