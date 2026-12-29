"""Export versioned source without private data or generated build artifacts."""
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tui.version import __version__

SOURCE_DIRS = {'.github', 'api', 'cloud_mcp', 'config', 'core', 'desktop', 'distribution',
               'docs', 'evals', 'frontend', 'marketplace', 'mcp_servers', 'packaging',
               'prompts', 'providers', 'scripts', 'tests', 'tools', 'tui', 'workflows'}
STORE_DIRS = {'browser_artifacts', 'cache_store', 'document_store', 'usage_store', 'vector_store', 'workspace_store'}
STORE_PLACEHOLDERS = {f'{store}/.gitkeep' for store in STORE_DIRS}
EXCLUDED_DIRS = STORE_DIRS | {
    'connections', 'memory_store', 'sandbox_store', 'rag_cache', 'context_cache', 'exports', 'usage',
    'horizon runtime', 'horizon-runtime', 'logs', '__pycache__', '.pytest_cache', '.mypy_cache',
    '.ruff_cache', 'node_modules', '.git', '.venv', '.venvs', 'venv', 'dist', 'build',
    'superpowers', 'audits', '.ds_store',
}
SQLITE_SUFFIXES = tuple(extension + suffix
                        for extension in ('.db', '.db3', '.sqlite', '.sqlite3')
                        for suffix in ('', '-wal', '-shm', '-journal'))
ROOT_FILES = {'.env.example', '.gitignore', 'README.md', 'README.zh-CN.md',
              'CONTRIBUTING.md', 'CONTRIBUTING.zh-CN.md', 'SECURITY.md', 'SECURITY.zh-CN.md',
              'LICENSE', 'LICENSE.zh-CN', 'main.py', 'requirements.txt',
              'requirements-browser.txt', 'requirements-build.txt', 'requirements-constraints-py312.txt'}


def source_path(name: str) -> bool:
    if name in ROOT_FILES or name in STORE_PLACEHOLDERS:
        return True
    path = Path(name)
    if not path.parts or path.parts[0] not in SOURCE_DIRS or '..' in path.parts:
        return False
    # User data can be rooted inside any source directory, including test fixtures.
    parts = tuple(part.lower() for part in path.parts)
    if EXCLUDED_DIRS.intersection(parts):
        return False
    if any(part.startswith('.env') and part != '.env.example' for part in parts):
        return False
    filename = parts[-1]
    if path.parent.name.lower() == 'tui' and (filename == 'preferences.json' or filename.startswith('.preferences-')):
        return False
    if 'config' in parts and filename.endswith('.json') and not filename.endswith('.example.json'):
        return False
    return not filename.endswith(('.pyc', '.pyo', '.local.json') + SQLITE_SUFFIXES)


def build_source(root: Path = ROOT, output: Path | None = None) -> Path:
    root = root.resolve()
    if not (root / '.git').exists():
        raise ValueError('Build the source archive from a Git checkout')
    names = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=root).decode().split('\0')
    # A tracked directory may have been replaced with a symlink in the working tree.
    files = [name for name in sorted(set(names)) if source_path(name)
             and (root / name).is_file() and (root / name).resolve() == root / name]
    out = output or root / 'dist'
    out.mkdir(parents=True, exist_ok=True)
    archive = out / f'horizon-{__version__}-source.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as file:
        for name in files:
            target = 'horizon-harness/' + name
            if name in STORE_PLACEHOLDERS:
                # Export checks need these directories, never their local contents.
                file.writestr(target, b'')
            else:
                file.write(root / name, target)
    with zipfile.ZipFile(archive) as file:
        if file.testzip() is not None:
            raise ValueError('Source archive verification failed')
    return archive


if __name__ == '__main__':
    print('Source archive verified:', build_source())
