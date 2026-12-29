# 参与 Horizon Agent Harness 贡献

[English](CONTRIBUTING.md)

感谢你帮助改进 Horizon Agent Harness。

## 开始之前

- Bug、功能建议和设计讨论可以使用公开 Issue。
- 安全漏洞请使用 [SECURITY.zh-CN.md](SECURITY.zh-CN.md) 中的私密反馈方式。
- 修改应保持聚焦，并保留当前 ToolCall 执行约定和确定性安全边界。

## 开发环境

```bash
git clone https://github.com/01ny-yzx/horizon-harness.git
cd horizon-harness
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

请使用 Python 3.11 或更高版本。运行源码检查无需模型密钥和本地 `.env` 文件。复现 Python 3.12 持续集成环境的方法见[开发指南](docs/development.zh-CN.md#验证)。

不要提交真实凭据、`.env`、本地 MCP 配置、Runtime 数据、浏览器产物或构建输出。

## 修改流程

1. 从 `main` 创建新分支。
2. 遵循项目现有目录结构和命名风格。
3. 保持运行策略的确定性，指标和跟踪记录只用于观察。
4. 行为修改应补充对应的单元测试 `tests/test_*.py` 或集成检查 `scripts/smoke_*.py`。
5. 不要在同一个 Pull Request 中混入无关清理。

## 验证

开发时运行 `python scripts/run_checks.py`。提交 Pull Request 前，建议在仓库根目录运行以下检查。

```bash
python scripts/check_git_safety.py
python scripts/run_checks.py --full
git diff --check
```

修改官网或安装器时，请使用 Node.js 22.12 或更高版本运行以下检查。

```bash
node --test distribution/tests/npm.test.cjs
npm ci --prefix frontend
npm run build --prefix frontend
```

## Pull Request 内容

请说明：

- 修改了什么以及修改原因；
- 影响了哪些 Runtime 或安全行为；
- 执行了哪些测试及结果；
- 是否存在兼容或迁移注意事项。

提交贡献即表示你同意该贡献使用项目的 MIT License。
