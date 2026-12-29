# Contributing to Horizon Agent Harness

[简体中文](CONTRIBUTING.zh-CN.md)

Thank you for helping improve Horizon Agent Harness.

## Before you start

- Use a public issue for bugs, feature proposals, and design discussion.
- Use the private process in [SECURITY.md](SECURITY.md) for vulnerabilities.
- Keep changes focused and preserve the current ToolCall execution contract and deterministic safety boundaries.

## Development setup

```bash
git clone https://github.com/01ny-yzx/horizon-harness.git
cd horizon-harness
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use Python 3.11 or later. Source checks run without a model key or a local `.env`. The [development guide](docs/development.md#validation) explains how to reproduce the Python 3.12 CI environment.

Never commit real credentials, `.env`, local MCP configuration, runtime stores, browser artifacts, or generated build output.

## Making a change

1. Create a branch from `main`.
2. Follow the existing project structure and naming style.
3. Keep runtime decisions independent of metrics and traces.
4. Cover the changed behavior with a unit test in `tests/test_*.py` or an integration check in `scripts/smoke_*.py`.
5. Avoid unrelated cleanup in the same pull request.

## Validation

Run `python scripts/run_checks.py` during development. Before a pull request, run these checks from the repository root.

```bash
python scripts/check_git_safety.py
python scripts/run_checks.py --full
git diff --check
```

For website or installer changes, also run the Node.js checks with Node.js 22.12 or later.

```bash
node --test distribution/tests/npm.test.cjs
npm ci --prefix frontend
npm run build --prefix frontend
```

## Pull requests

Include:

- what changed and why;
- affected runtime or safety behavior;
- tests performed and their results;
- any compatibility or migration notes.

By contributing, you agree that your contribution will be licensed under the repository's MIT License.
