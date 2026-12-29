"""Run offline source checks in disposable copies of the current working tree."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
QUICK = (
    "smoke_session_queue_controls.py",
    "smoke_initial_agent_turn_full_loop.py",
    "smoke_final_answer_real_exit_wiring.py",
    "smoke_host_execution_access_modes.py",
    "smoke_tui_queue.py",
)
NATIVE = {"smoke_native_download.py", "smoke_installation_channels.py"}
STORE_DIRS = {
    "browser_artifacts", "cache_store", "document_store", "memory_store",
    "usage_store", "vector_store", "workspace_store",
}


def ignore_local(directory: str, names: list[str]) -> set[str]:
    """Copy sources, including uncommitted tests, without local data or symlinks."""
    from scripts.build_source import source_path

    parent = Path(directory)
    ignored = set()
    for name in names:
        path = parent / name
        relative = path.relative_to(ROOT)
        if path.is_symlink() or name.startswith("horizon-check-"):
            ignored.add(name)
        elif relative.parts[0] in STORE_DIRS:
            # Evals verify that exports keep the placeholders, never store contents.
            if len(relative.parts) > 1 and name != ".gitkeep":
                ignored.add(name)
        elif not source_path(relative.as_posix()):
            ignored.add(name)
    return ignored


def check_network(event: str, args: tuple) -> None:
    """Catch accidental external Python requests, including in API child processes."""
    if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"}:
        host = args[0]
    elif event in {"socket.connect", "socket.sendto"} and isinstance(args[1], tuple):
        host = args[1][0]
    else:
        return
    if host not in (None, "localhost", "127.0.0.1", "::1"):
        raise PermissionError(f"Offline check blocked {event} to {host!r}")


def environment(base: Path, source: Path) -> dict[str, str]:
    home = base / "home"
    home.mkdir()
    # Python imports sitecustomize at startup, before any application modules.
    (base / "sitecustomize.py").write_text(
        "import sys\nfrom scripts.run_checks import check_network\nsys.addaudithook(check_network)\n",
        encoding="utf-8",
    )
    keep = ("PATH", "SystemRoot", "COMSPEC", "PATHEXT", "WINDIR")
    return {
        **{key: os.environ[key] for key in keep if key in os.environ},
        "HOME": str(home), "USERPROFILE": str(home), "HORIZON_USER_DATA_ROOT": str(base / "data"),
        "TMPDIR": str(base), "TMP": str(base), "TEMP": str(base),
        "PYTHONPATH": os.pathsep.join((str(base), str(source))),
        "PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "MCP_ENABLED": "false", "EMBEDDING_ENABLED": "false",
    }


def run_unit(filename: str) -> None:
    import unittest

    path = Path(filename)
    top = "." if (path.parent / "__init__.py").is_file() else None
    suite = unittest.defaultTestLoader.discover(str(path.parent), pattern=path.name, top_level_dir=top)
    if not suite.countTestCases():
        raise SystemExit(f"No unittest cases found in {filename}")
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)


def needs_discovery(path: Path) -> bool:
    """Some smoke modules define unittest cases without a script entry point."""
    import ast

    if path.parent.name == "tests":
        return True
    tree = ast.parse(path.read_bytes(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.If) and any(
            isinstance(item, ast.Name) and item.id == "__name__" for item in ast.walk(node.test)
        ):
            return False
    return any(isinstance(node, ast.ClassDef) for node in tree.body)


def run_check(path: Path) -> bool:
    with TemporaryDirectory(prefix="horizon-check-") as temp:
        base = Path(temp).resolve()
        source = base / "source"
        shutil.copytree(ROOT, source, ignore=ignore_local)
        if not (source / path).is_file():
            print(f"Missing required check: {path}")
            return False
        args = [str(path)]
        if needs_discovery(source / path):
            args = ["-c", "import sys; from scripts.run_checks import run_unit; run_unit(sys.argv[1])", str(path)]
        result = subprocess.run(
            [sys.executable, *args], cwd=source, env=environment(base, source),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", timeout=180,
        )
        print(result.stdout, end="")
        if result.returncode:
            print(f"Exit code {result.returncode}")
        return result.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Include all source smokes and evals")
    args = parser.parse_args()
    checks = sorted(path.relative_to(ROOT) for path in (ROOT / "tests").glob("test_*.py"))
    if not checks:
        parser.error("No tests/test_*.py found")
    smokes = set(QUICK)
    if args.full:
        smokes.update(path.name for path in (ROOT / "scripts").glob("smoke_*.py"))
        for name in sorted(smokes & NATIVE):
            print(f"BUILD REQUIRED: scripts/{name} runs in native-bundles.yml")
    checks.extend(Path("scripts") / name for name in sorted(smokes - NATIVE))
    if args.full:
        checks.append(Path("evals/run_evals.py"))

    failures = []
    for index, path in enumerate(checks, 1):
        print(f"\n[{index}/{len(checks)}] {path}", flush=True)
        try:
            if run_check(path):
                continue
        except (OSError, SyntaxError, subprocess.TimeoutExpired) as exc:
            print(exc)
        failures.append(path)
    print(f"\nChecks: passed={len(checks) - len(failures)} failed={len(failures)}")
    for path in failures:
        print(f"FAIL {path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
