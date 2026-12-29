"""Verify the source archive against tracked and newly created files."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import run_checks
from scripts.build_source import build_source


class SourceArchive(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)

    def write(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")

    def archived_files(self):
        with zipfile.ZipFile(build_source(self.root)) as archive:
            return {name.removeprefix("horizon-harness/") for name in archive.namelist()}

    def test_includes_checks_and_new_python_modules(self):
        self.write("scripts/run_checks.py")
        subprocess.run(["git", "add", "scripts"], cwd=self.root, check=True)
        self.write("core/agent/turn.py")
        self.write("tests/test_turn.py")
        self.write("requirements-constraints-py312.txt")
        self.assertEqual(self.archived_files(), {
            "scripts/run_checks.py", "core/agent/turn.py", "tests/test_turn.py",
            "requirements-constraints-py312.txt",
        })

    def test_excludes_private_data_even_when_tracked(self):
        public = {".env.example", "config/mcp_servers.example.json", "config/mcp.d/sample.example.json"}
        private = {
            ".env", "config/mcp_servers.json", "config/mcp.d/private.json", "config/model.local.json",
            "workspace_store/session.json", "tests/.env.test", "tests/__pycache__/test.pyc",
            "tests/.pytest_cache/v/cache/nodeids", "tests/horizon.db", "frontend/node_modules/a/index.js",
        }
        for name in public | private:
            self.write(name)
        subprocess.run(["git", "add", "-f", "."], cwd=self.root, check=True)
        self.assertEqual(self.archived_files(), public)

    def test_export_evals_get_empty_store_placeholders_only(self):
        stores = ("browser_artifacts", "cache_store", "document_store", "usage_store",
                  "vector_store", "workspace_store")
        for store in stores:
            self.write(f"{store}/.gitkeep")
            self.write(f"{store}/session.json")
        with zipfile.ZipFile(build_source(self.root)) as archive:
            expected = {f"horizon-harness/{store}/.gitkeep" for store in stores}
            self.assertEqual(set(archive.namelist()), expected)
            for name in expected:
                self.assertEqual(archive.read(name), b"")

    def test_nested_runtime_data_stays_out_of_archives_and_check_copies(self):
        public = {"tests/runtime/test_connections.py", "tests/runtime/config/mcp.d/demo.example.json",
                  "providers/connection_presets.json", "core/usage.py", "core/agent/batch.py"}
        private = {
            "connections/providers.json", "connections/search.json", "connections/default-model.json",
            "workspace_store/alice/traces/run.json", "workspace_store/.gitkeep", "memory_store/profile.json",
            "cache_store/session.json", "browser_artifacts/result.png", "usage/usage.json",
            "usage/usage.corrupt-123.json", "tui/.preferences-private", "tui/preferences.json",
            "exports/private.txt", "config/mcp.d/private.json",
            "config/mcp_servers.json", "Horizon Runtime/private.txt", "horizon-runtime/private.txt",
        }
        private.update(f"history.{extension}{suffix}"
                       for extension in ("db", "db3", "sqlite", "sqlite3", "SQLITE3")
                       for suffix in ("", "-wal", "-shm", "-journal"))
        for name in public:
            self.write(name)
        for name in private:
            self.write(f"tests/runtime/{name}")
        with self.subTest("archive"):
            self.assertEqual(self.archived_files(), public)
        with self.subTest("check copy"), tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "source"
            with patch.object(run_checks, "ROOT", self.root):
                shutil.copytree(self.root, target, ignore=run_checks.ignore_local)
            copied = {path.relative_to(target).as_posix() for path in target.rglob("*") if path.is_file()}
            self.assertEqual(copied, public)
            self.assertFalse((target / "tests/runtime/connections").exists())
            self.assertFalse((target / "tests/runtime/workspace_store").exists())

    def test_excludes_tracked_files_replaced_by_directory_symlink(self):
        self.write("core/agent/turn.py")
        subprocess.run(["git", "add", "core"], cwd=self.root, check=True)
        directory = self.root / "core/agent"
        directory.rename(self.root / "private")
        try:
            directory.symlink_to(self.root / "private", target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Directory symlinks unavailable: {exc}")
        self.assertEqual(self.archived_files(), set())
