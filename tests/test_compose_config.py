"""Verify the effective Compose configuration through the launch CLI."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import cli


V32_IMAGE = "scanned-drawings-to-cad:local"
V36_IMAGE = "scanned-drawings-to-cad:v36-source"
V36_OFFLINE_IMAGE = "scanned-drawings-to-cad:v36-4.2-local"
GPU_IMAGE = "scanned-drawings-to-cad:trainer-gpu"
DEFAULT_PROJECT = "scanned-drawings-to-cad"
BASE_SERVICES = {"db", "setup", "web", "worker"}
V32_SERVICES = BASE_SERVICES | {"corrections", "tables"}
TRAINER = {"trainer"}


class ComposeConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("docker"):
            raise unittest.SkipTest("Docker CLI is unavailable")
        version = subprocess.run(["docker", "compose", "version"], capture_output=True)
        if version.returncode:
            raise unittest.SkipTest("Docker Compose is unavailable")

    def render(self, stack, *options, compose_file=None):
        env = {key: value for key, value in os.environ.items() if not key.startswith(("COMPOSE_", "CAD_"))}
        placeholder_font = str(cli.ROOT / "cambria.ttc")
        env.update(COMPOSE_DISABLE_ENV_FILE="1", CAD_CAMBRIA_TTC=placeholder_font, CAD_FONT_FILE=placeholder_font)
        if compose_file is not None:
            env["COMPOSE_FILE"] = str(compose_file)
        result = subprocess.check_output(
            [sys.executable, "-B", str(cli.ROOT / "cli.py"), "docker", stack, *options,
             "config", "--format", "json"],
            cwd=cli.ROOT, env=env,
        )
        return json.loads(result)

    def test_stack_configuration(self):
        expected = {
            "v32": (DEFAULT_PROJECT, V32_IMAGE, V32_SERVICES, "8000"),
            "v36": ("scanned-drawings-to-cad-source", V36_IMAGE, BASE_SERVICES, "8000"),
            "v36-offline": (DEFAULT_PROJECT, V36_OFFLINE_IMAGE, BASE_SERVICES, "8000"),
            "legacy": (DEFAULT_PROJECT, V32_IMAGE, V32_SERVICES | TRAINER, "8000"),
            "gpu": (DEFAULT_PROJECT, V32_IMAGE, V32_SERVICES | TRAINER, "8000"),
            "legacy-gpu": (DEFAULT_PROJECT, V32_IMAGE, V32_SERVICES | TRAINER, "8000"),
            "m7": ("scanned-drawings-cad-v36-unified", "cad-v36-m7-linux:20261205", BASE_SERVICES | TRAINER, "8136"),
            **{name: (f"cad-v36-{name}", image, BASE_SERVICES | TRAINER, "8000")
               for name, image in cli.QUALIFICATION_IMAGES.items()},
        }
        self.assertEqual(set(expected) | {"v36-release"}, set(cli.DOCKER_STACKS))
        for stack, (project, image, services, port) in expected.items():
            with self.subTest(stack=stack):
                config = self.render(stack)
                self.assertEqual(config["name"], project)
                self.assertEqual(set(config["services"]), services)
                self.assertEqual({name: volume["name"] for name, volume in config["volumes"].items()}, {
                    "database": f"{project}_database",
                    "documents": f"{project}_documents",
                })
                for name in services - {"db"}:
                    expected_image = GPU_IMAGE if name == "trainer" and stack in {"gpu", "legacy-gpu"} else image
                    self.assertEqual(config["services"][name]["image"], expected_image, name)
                published, = config["services"]["web"]["ports"]
                self.assertEqual((published["host_ip"], str(published["published"]), published["target"]),
                                 ("127.0.0.1", port, 8000))

    def test_source_app_image_override_keeps_database_project_and_volumes(self):
        baseline = self.render("v36", "--profile", "training")
        image = "cad-infra-review:v36-isolated"
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / "isolated.env"
            env_file.write_text(f"CAD_APP_IMAGE={image}\n", encoding="utf-8")
            config = self.render("v36", "--profile", "training", "--env-file", str(env_file))
        self.assertEqual(set(config["services"]), BASE_SERVICES | TRAINER)
        self.assertEqual(config["name"], baseline["name"])
        self.assertEqual(config["volumes"], baseline["volumes"])
        self.assertEqual(config["services"]["db"], baseline["services"]["db"])
        for name in ("setup", "web", "worker", "trainer"):
            self.assertEqual(baseline["services"][name]["image"], V36_IMAGE)
            self.assertEqual(config["services"][name]["image"], image, name)
            baseline["services"][name]["image"] = image
        self.assertEqual(config, baseline)

    def test_training_uses_one_cpu_model_and_gpu_only_changes_trainer(self):
        cpu = self.render("v32", "--profile", "training")
        gpu = self.render("gpu")
        self.assertEqual(self.render("legacy"), cpu)
        self.assertEqual(self.render("legacy-gpu"), gpu)
        cpu_services = dict(cpu["services"])
        gpu_services = dict(gpu["services"])
        trainer = gpu_services.pop("trainer")
        cpu_services.pop("trainer")
        self.assertEqual(cpu_services, gpu_services)
        self.assertEqual(trainer["profiles"], ["training"])
        self.assertEqual(trainer["build"]["dockerfile"], "infra/docker/Dockerfile")
        self.assertEqual(trainer["build"]["target"], "training-gpu")
        self.assertEqual(trainer["deploy"]["resources"]["reservations"]["devices"], [
            {"driver": "nvidia", "count": 1, "capabilities": ["gpu"]},
        ])

    def test_version_selection_ignores_foreign_compose_file(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / "foreign.env"
            for stack, foreign, image in (("v32", "compose.yaml", V32_IMAGE),
                                          ("v36", "infra/compose/compose.yaml", V36_IMAGE),
                                          ("v36-offline", "compose.yaml", V36_OFFLINE_IMAGE)):
                with self.subTest(stack=stack):
                    env_file.write_text(f"COMPOSE_FILE={foreign}\n", encoding="utf-8")
                    shell_config = self.render(stack, compose_file=foreign)
                    file_config = self.render(stack, "--env-file", str(env_file))
                    self.assertEqual(shell_config["services"]["web"]["image"], image)
                    self.assertEqual(file_config, shell_config)

    def test_stage4_pins_image_and_respects_explicit_project(self):
        stack = "api-output-guard"
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / "other-stage.env"
            env_file.write_text(
                "CAD_QUALIFICATION_PROJECT=cad-v36-large-feedback\n"
                f"CAD_QUALIFICATION_IMAGE={cli.QUALIFICATION_IMAGES['large-feedback']}\n",
                encoding="utf-8",
            )
            config = self.render(stack, "--env-file", str(env_file))
            isolated = self.render(stack, "--env-file", str(env_file), "--project", "cad-guard-test")
        self.assertEqual(config["name"], "cad-v36-api-output-guard")
        self.assertEqual(isolated["name"], "cad-guard-test")
        self.assertEqual(isolated["volumes"]["documents"]["name"], "cad-guard-test_documents")
        for manifest in (config, isolated):
            self.assertEqual(manifest["services"]["web"]["image"], cli.QUALIFICATION_IMAGES[stack])

    def test_offline_v36_is_separate_and_has_no_build_steps(self):
        from infra.scripts import v36_release as release

        with tempfile.TemporaryDirectory() as directory:
            manifest = dict(format=release.FORMAT, platform=release.PLATFORM, font_sha256=release.CAMBRIA_SHA256,
                            images={"web": "sha256:" + "a" * 64, "db": "sha256:" + "b" * 64},
                            files={name: {"sha256": "a" * 64, "size": 1} for name in (release.IMAGES, release.COMPOSE)})
            (Path(directory) / release.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            legacy = self.render("v36-offline")
            config = self.render("v36-release", "--bundle", directory, "--profile", "training")
            portable = Path(directory) / release.COMPOSE
            portable.write_text(release.portable_compose(config), encoding="utf-8")
            env = {**os.environ, "CAD_CAMBRIA_TTC": str(cli.ROOT / "cambria.ttc"), "COMPOSE_DISABLE_ENV_FILE": "1"}
            standalone = json.loads(subprocess.check_output(["docker", "compose", "-p", release.DEFAULT_PROJECT,
                                                             "-f", str(portable), "config", "--format", "json"], env=env))
        self.assertIn("build", legacy["services"]["web"])
        self.assertEqual(legacy["name"], DEFAULT_PROJECT)
        self.assertEqual(standalone["name"], release.DEFAULT_PROJECT)
        self.assertEqual(set(standalone["services"]), BASE_SERVICES)
        self.assertEqual({volume["name"] for volume in standalone["volumes"].values()},
                         {f"{release.DEFAULT_PROJECT}_database", f"{release.DEFAULT_PROJECT}_documents"})
        self.assertEqual(standalone["services"]["db"]["image"], manifest["images"]["db"])
        self.assertEqual(standalone["services"]["web"]["image"], manifest["images"]["web"])
        self.assertEqual(str(standalone["services"]["web"]["ports"][0]["published"]), "8137")
        for service in standalone["services"].values():
            self.assertNotIn("build", service)
            self.assertEqual(service["pull_policy"], "never")

    def test_source_bundle_preserves_source_healthcheck_and_needs_no_font(self):
        from infra.scripts import v36_release as release

        with tempfile.TemporaryDirectory() as directory:
            manifest = dict(format=release.FORMAT, platform=release.PLATFORM, variant="source", font_sha256=None,
                            images={"web": "sha256:" + "a" * 64, "db": "sha256:" + "b" * 64},
                            files={name: {"sha256": "a" * 64, "size": 1} for name in (release.IMAGES, release.COMPOSE)})
            (Path(directory) / release.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            config = self.render("v36-release", "--bundle", directory)
            source = self.render("v36")
        self.assertEqual(config["name"], release.SOURCE_RELEASE_PROJECT)
        self.assertEqual(source["name"], release.SOURCE_PROJECT)
        self.assertNotIn("build", config["services"]["web"])
        self.assertEqual(config["services"]["web"]["volumes"], source["services"]["web"]["volumes"])
        self.assertEqual(config["services"]["web"]["healthcheck"], source["services"]["web"]["healthcheck"])
        self.assertTrue(all(service["pull_policy"] == "never" for service in config["services"].values()))
