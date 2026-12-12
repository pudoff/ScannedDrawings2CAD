import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cli


class CliTests(unittest.TestCase):
    def command(self, *args):
        with patch.object(cli, "run_child", return_value=0) as run:
            self.assertEqual(cli.main(args), 0)
        return run.call_args.args

    def test_default_docker_up_runs_from_repository_root(self):
        command, cwd, _ = self.command("docker", "v32", "up")
        self.assertEqual(cwd, cli.ROOT)
        self.assertEqual(command, [
            "docker", "compose", "--project-directory", str(cli.ROOT),
            "-f", str(cli.ROOT / "infra/compose/compose.yaml"),
            "up", "-d", "--build", "--wait", "--wait-timeout", "300",
        ])

    def test_run_defaults_to_current_v36(self):
        self.assertEqual(self.command("run"), self.command("run", "v36"))
        self.assertEqual(self.command("run"), self.command("docker", "v36", "up"))

    def test_v32_requires_explicit_selection(self):
        self.assertEqual(self.command("run", "v32"), self.command("docker", "v32", "up"))
        self.assertNotEqual(self.command("run"), self.command("run", "v32"))

    def test_run_uses_requested_version_with_foreign_compose_file(self):
        v32 = cli.ROOT / "infra/compose/compose.yaml"
        v36 = cli.ROOT / "compose.yaml"
        for stack, expected, foreign, timeout in (("v32", v32, v36, "300"), ("v36", v36, v32, "600")):
            with self.subTest(stack=stack), patch.dict(os.environ, {"COMPOSE_FILE": str(foreign)}):
                command, cwd, _ = self.command("run", stack)
                self.assertEqual(cwd, cli.ROOT)
                self.assertEqual(command, [
                    "docker", "compose", "--project-directory", str(cli.ROOT),
                    "-f", str(expected), "up", "-d", "--build", "--wait", "--wait-timeout", timeout,
                ])

    def test_run_v36_uses_same_docker_options_as_up(self):
        options = ("--project", "cad-test", "--port", "18099",
                   "--env-file", "test.env", "--profile", "training")
        self.assertEqual(self.command("run", "v36", *options), self.command("docker", "v36", *options, "up"))

    def test_each_docker_stack_uses_its_compose_files(self):
        expected = {
            "v32": ("infra/compose/compose.yaml",),
            "v36": ("compose.yaml",),
            "v36-offline": ("infra/compose/compose.v36.yaml",),
            "legacy": ("infra/compose/compose.yaml",),
            "gpu": ("infra/compose/compose.yaml", "infra/compose/compose.gpu.yaml"),
            "legacy-gpu": ("infra/compose/compose.yaml", "infra/compose/compose.gpu.yaml"),
            "m7": ("infra/compose/qualification/compose.unified-v36.yaml",),
            "api-output-guard": ("infra/compose/qualification/compose.stage4.yaml",),
            "api-frontend-guard": ("infra/compose/qualification/compose.stage4.yaml",),
            "large-feedback": ("infra/compose/qualification/compose.stage4.yaml",),
        }
        for stack, files in expected.items():
            with self.subTest(stack=stack):
                command, _, _ = self.command("docker", stack, "config", "--services")
                paths = [Path(command[index + 1]) for index, value in enumerate(command) if value == "-f"]
                self.assertEqual(paths, [cli.ROOT / name for name in files])
                self.assertTrue(all(path.is_file() for path in paths))
                self.assertEqual(command[-2:], ["config", "--services"])
                self.assertEqual("--profile" in command, stack in {"legacy", "gpu", "legacy-gpu"})

    def test_m7_uses_its_own_environment_variables(self):
        command, _, env = self.command(
            "docker", "m7", "--project", "cad-test", "--font", "path with spaces/cambria.ttc",
            "--port", "18099", "check",
        )
        self.assertIn("cad-test", command)
        self.assertEqual(command[-5:], ["run", "--rm", "--no-deps", "web", "check"])
        self.assertEqual(env["CAD_FONT_FILE"], str(Path("path with spaces/cambria.ttc").resolve()))
        self.assertEqual(env["CAD_UNIFIED_HTTP_PORT"], "18099")

    def test_raw_compose_up_keeps_its_flags(self):
        command, _, _ = self.command("docker", "v36", "compose", "up", "-d", "--remove-orphans")
        self.assertEqual(command[-3:], ["up", "-d", "--remove-orphans"])
        self.assertNotIn("--build", command)

    def test_docker_load_passes_archive_as_one_argument(self):
        command, _, _ = self.command("docker", "v36", "load-image", "release dir/base.tar")
        self.assertEqual(command, ["docker", "image", "load", "--input",
                                   str(Path("release dir/base.tar").resolve())])

    def test_windows_existing_unified_installation_uses_existing_launcher(self):
        with patch.object(cli, "os", SimpleNamespace(name="nt")):
            command, _, _ = self.command("windows", "unified", "open", "--port", "8001")
        self.assertEqual(command, [sys.executable, "-B", str(cli.ROOT / "run_unified.py"),
                                   "--package", str(cli.V36_PACKAGE), "--open", "--port", "8001"])

    def test_windows_new_install_uses_release_checkout_and_current_package(self):
        with tempfile.TemporaryDirectory() as name:
            source = Path(name)
            (source / "run_unified.py").touch()
            package = source / "new package"
            with patch.object(cli, "os", SimpleNamespace(name="nt")), \
                    patch.object(cli, "python314", return_value=["py", "-3.14"]):
                command, _, _ = self.command(
                    "windows", "unified", "--source-checkout", str(source),
                    "--package", str(package), "install", "--runtime-archive", "custom.zip",
                )
            self.assertEqual(command[:8], ["py", "-3.14", "-B", str(source.resolve() / "run_unified.py"),
                                           "--package", str(package), "--install", "--retained-runtime-archive"])
            self.assertEqual(command[-2:], ["--runtime-archive", "custom.zip"])

    def test_windows_package_and_legacy_use_their_own_interpreters(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            python = root / ".venv/Scripts/python.exe"
            python.parent.mkdir(parents=True)
            python.touch()
            with patch.object(cli, "os", SimpleNamespace(name="nt")):
                package, _, _ = self.command("windows", "package", "--package", name, "stop")
                legacy, _, _ = self.command("windows", "legacy", "--source-checkout", name, "check")
            self.assertEqual(package, [str(python), "-B", str(root / "scripts/start_profiles_v36.py"), "--stop"])
            self.assertEqual(legacy, [str(python), "-B", str(root / "run_service.py"), "--check"])

    def test_child_can_complete_cleanup_after_interrupt(self):
        with patch.object(cli.subprocess, "Popen") as popen:
            child = popen.return_value.__enter__.return_value
            child.wait.side_effect = [KeyboardInterrupt, 0]
            self.assertEqual(cli.run_child(["test"], None, os.environ), 0)
            self.assertEqual(child.wait.call_count, 2)
            child.kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
