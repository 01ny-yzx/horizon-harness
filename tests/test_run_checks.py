"""Exercise the checks CLI against small, temporary source trees."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest


RUNNER = Path(__file__).resolve().parents[1] / "scripts/run_checks.py"


class RunChecks(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "scripts").mkdir()
        self.assertTrue(RUNNER.is_file(), "missing checks entry point")
        shutil.copyfile(RUNNER, self.root / "scripts/run_checks.py")
        shutil.copyfile(RUNNER.with_name("build_source.py"), self.root / "scripts/build_source.py")
        self.write("tui/__init__.py", "")
        self.write("tui/version.py", "__version__ = '0.0.0'")
        for name in ("session_queue_controls", "initial_agent_turn_full_loop",
                     "final_answer_real_exit_wiring", "host_execution_access_modes", "tui_queue"):
            self.write(f"scripts/smoke_{name}.py", f"print('exercised {name}')")
        self.write("tests/test_example.py", """
            import unittest
            class Example(unittest.TestCase):
                def test_example(self):
                    print("unit case ran")
        """)
        self.write("evals/run_evals.py", "print('evals ran')")

    def write(self, name, source):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source), encoding="utf-8")

    def checks(self, *args):
        env = dict(os.environ, HOME=str(self.root), HORIZON_USER_DATA_ROOT=str(self.root),
                   LLM_API_KEY="private", GITHUB_TOKEN="private", PYTHONOPTIMIZE="1")
        return subprocess.run(
            [sys.executable, "scripts/run_checks.py", *args], cwd=self.root, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30,
        )

    def test_quick_check_isolates_files_environment_and_python_network(self):
        self.write("workspace_store/.gitkeep", "")
        for filename in (".env", "config/mcp_servers.local.json", "workspace_store/private.txt",
                         "usage_store/private.json", "horizon.db", "tests/horizon.db",
                         "tests/config.local.json", "tests/.pytest_cache/private.txt"):
            self.write(filename, "private")
        self.write("scripts/smoke_session_queue_controls.py", """
            from pathlib import Path
            import os, socket
            if not __debug__:
                raise RuntimeError("assertions disabled")
            assert "LLM_API_KEY" not in os.environ and "GITHUB_TOKEN" not in os.environ
            assert not Path(".env").exists()
            assert not Path("config/mcp_servers.local.json").exists()
            assert not Path("workspace_store/private.txt").exists()
            assert Path("workspace_store/.gitkeep").is_file()
            assert not Path("usage_store/private.json").exists()
            assert not Path("horizon.db").exists()
            assert not Path("tests/horizon.db").exists()
            assert not Path("tests/config.local.json").exists()
            assert not Path("tests/.pytest_cache").exists()
            for target in (Path.cwd(), Path.home(), Path(os.environ["HORIZON_USER_DATA_ROOT"])):
                target.mkdir(exist_ok=True)
                (target / "marker").touch()
            socket.getaddrinfo("127.0.0.1", 80)
            try:
                socket.getaddrinfo("192.0.2.1", 80)
            except PermissionError:
                pass
            else:
                raise RuntimeError("external network allowed")
        """)
        self.write("scripts/smoke_tui_queue.py", "from pathlib import Path\nassert not Path('marker').exists()")
        self.write("scripts/smoke_slow.py", "raise AssertionError('full only')")
        result = self.checks()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertFalse((self.root / "marker").exists())
        self.assertIn("unit case ran", result.stdout)
        self.assertIn("exercised initial_agent_turn_full_loop", result.stdout)
        self.assertIn("exercised final_answer_real_exit_wiring", result.stdout)
        self.assertIn("exercised host_execution_access_modes", result.stdout)
        self.assertNotIn("evals ran", result.stdout)

    def test_full_discovers_smokes_collects_failures_and_reports_native_jobs(self):
        self.write("scripts/smoke_extra.py", "raise SystemExit(7)")
        self.write("scripts/smoke_another.py", "print('another ran')")
        self.write("scripts/smoke_native_download.py", "raise AssertionError('needs binaries')")
        self.write("scripts/smoke_installation_channels.py", "raise AssertionError('needs binaries')")
        self.write("tests/test_other.py", """
            import unittest
            class Other(unittest.TestCase):
                def test_failure(self):
                    self.fail("broken unit")
        """)
        result = self.checks("--full")
        self.assertEqual(result.returncode, 1, result.stdout)
        for message in ("broken unit", "unit case ran", "another ran", "evals ran",
                        "smoke_native_download.py", "smoke_installation_channels.py",
                        "native-bundles.yml", "smoke_extra.py", "failed=2"):
            self.assertIn(message, result.stdout)
        self.assertNotIn("needs binaries", result.stdout)

    def test_missing_required_check_and_empty_unit_module_are_failures(self):
        (self.root / "scripts/smoke_tui_queue.py").unlink()
        self.write("tests/test_example.py", "pass")
        result = self.checks()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("smoke_tui_queue.py", result.stdout)
        self.assertIn("tests/test_example.py", result.stdout)
        self.assertIn("failed=2", result.stdout)

    def test_absent_unit_suite_does_not_return_success(self):
        (self.root / "tests/test_example.py").unlink()
        result = self.checks()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("test_*.py", result.stdout)

    def test_unit_package_can_import_siblings_and_print_test_output(self):
        self.write("tests/__init__.py", "")
        self.write("tests/example.py", "output = 'Ran 0 tests in 0.000s'")
        self.write("tests/test_example.py", """
            import unittest
            from .example import output
            class Example(unittest.TestCase):
                def test_print(self):
                    print(output)
        """)
        result = self.checks()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Ran 0 tests in 0.000s", result.stdout)

    def test_unittest_smoke_without_main_still_runs(self):
        self.write("scripts/smoke_no_main.py", """
            import unittest
            class Example(unittest.IsolatedAsyncioTestCase):
                async def test_failure(self):
                    self.fail("missing entry point")
        """)
        result = self.checks("--full")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("missing entry point", result.stdout)
