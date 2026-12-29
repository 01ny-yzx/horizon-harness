# 架构与运行边界

[← 项目介绍](../README.zh-CN.md) · [English](architecture.md)

## Harness 负责什么

- **Agent 循环**：处理模型回复、ToolCall、ToolObservation 和后续模型调用。
- **动态工具面**：根据工具是否可用、访问模式和任务授权决定本轮可以调用的工具。
- **执行边界**：统一检查 schema、路径、工作目录、URL、SQL、浏览器行为、超时和副作用权限。
- **可靠执行**会在任务内缓存已实际调用的、有副作用的工具结果。只有调用 ID、工具身份和参数都匹配才能复用。单次模型回复中的重复调用另做循环检测。
- **Durable Session**：用户输入先进入持久化收件箱，再提升为模型可见历史；消息、事件和上下文阶段均由 SQLite 保存。
- **长短期记忆**：运行时 Memory 负责当前进程上下文，PersistentMemory 保存用户偏好、稳定事实、项目信息、指令和按需引用。
- **上下文生命周期**：通过 Context Epoch、时间顺序 System 更新和 Durable Compaction 控制长期会话上下文。
- **显式恢复**：进程重启后可以重新读取 Session，并从确定的持久历史显式继续，不盲目重放状态不确定的工具副作用。
- **运行入口**包括 Textual 终端界面、命令行和 FastAPI 服务。

## 执行流程

```text
用户输入
-> PromptAdmitted：先写入 durable session_input
-> SessionExecution：同一 Session 在当前进程内串行执行
-> Prompted：输入进入 canonical session_message
-> Context Epoch + Session History：重建本轮 Provider Context
-> LLM 返回普通回复或结构化 ToolCall
-> 整批校验调用 ID，通过后才记录或执行工具调用
-> 核对工具范围和授权，命中缓存时复用结果
-> 未命中缓存时，先校验权限和执行边界，再执行工具
-> 持久化 ToolObservation
-> LLM 继续调用工具或给出最终回复
-> Assistant / Synthetic 输出写入 durable Session History
```

## 如何跟踪一次请求

`core/session_runner.py` 负责领取持久化输入，并应用接收消息时记录的权限。`core/loop.py` 中的 `AgentLoop._run_request` 负责编排单个任务。下表列出 `core/agent/` 中各模块的职责。

| 阶段 | 模块 | 职责 |
| --- | --- | --- |
| 共享数据 | `contracts.py` | 在各阶段间传递请求、任务状态、工具范围和模型回复 |
| 首轮回复 | `initial.py`、`retry.py`、`simple_chat.py` | 初始化任务并处理首轮回复，首轮工具调用沿用已开启的会话步骤 |
| 后续轮次 | `continuation.py`、`scope.py`、`prompts.py` | 选择工具、构建提示、处理上下文压缩和超限重试 |
| 工具执行 | `batch.py`、`dispatch.py` | 核对工具范围并登记授权。匹配已缓存的调用时复用结果，实际执行前检查权限和执行边界。 |
| 工具结果 | `observations.py`、`effects.py`、`capabilities.py` | 记录工具返回值、更新任务证据、刷新受影响的运行状态 |
| 回答与记录 | `responses.py`、`terminal.py`、`tracing.py` | 处理普通回复、步数上限和终止回复，记录诊断信息 |

同一条模型回复里的工具调用 ID 必须非空、互不重复。任意一条不符合要求，整批都不执行，也不写入会话历史。系统会在原有工具和权限范围内让模型纠正一次。若 ID 仍然无效，当前任务失败，排队消息保留。之前已执行的操作仍有记录，后续回复再次投递同一 ID 时按上面的复用规则处理。

`core/state.py` 的 `TaskState.outcome_status` 表示单个任务的结果。缺少证据时记录为 `incomplete_evidence`。任务失败会停止本次队列处理，保留尚未执行的消息。`core/session_run_status.py` 将整次运行归为 `completed`、`failed` 或 `interrupted`，并提供可公开的错误码。例如，缺少模型配置时根据 `ModelUnconfiguredError` 返回 `model_unconfigured`，修改提示语不会改变判断。

## 会话、记忆与恢复

Horizon 明确区分运行时上下文、会话历史和长期记忆，避免把不同生命周期的数据混成一份聊天记录。

| 层 | Authority | 生命周期与职责 |
| --- | --- | --- |
| `Memory.messages` | 当前进程运行时 overlay | 保存当前 Agent runtime 的短期上下文和任务级提示；不是跨进程会话 authority。 |
| `session_input` | Durable Input Inbox | 保存已可靠接收但可能尚未进入模型历史的输入，支持 `steer`、`queue` 和 `message_id` 幂等。 |
| `session_message` | Canonical Session History | 保存模型可见的 User、Assistant（含 Tool lifecycle）、System、Synthetic 和 Compaction 消息。 |
| `event` | Durable chronology | 使用每个 Session 的单调序号记录 Prompt、Step、Tool、Context 和 Compaction 事实。 |
| `PersistentMemory` | SQLite 长期记忆 | 按用户与项目作用域保存偏好、稳定事实、项目摘要、项目指令、任务历史和记忆引用。 |
| `session_context_epoch` | Durable privileged context | 保存真实发送给模型的 System Context baseline、结构化 Source snapshot 和 `baseline_seq`。 |

### 输入接收与调度

- `PromptAdmitted` 只表示输入已可靠接收，不等于 User Session Message。
- `Prompted` 才会把同一个 `message_id` 提升为模型可见 User Message。
- `steer` 按 durable sequence 顺序并入安全的 Provider turn；`queue` 按 FIFO 一次处理一条。
- SessionRunCoordinator 只负责当前进程内同一 Session 串行化；durable inbox 才是待处理工作的 authority。

### Context Epoch 与 Compaction

- 第一次执行前建立 exact model-visible System Context baseline。
- 后续 Provider turn 在安全边界重新观察环境、日期、根 `HORIZON.md`、持久指令和记忆引用目录。
- Context 变化通过 durable `ContextUpdated` System Message 进入时间线；临时读取失败不会被误判为 Source 删除。
- 长会话超过模型预算时生成 durable Compaction checkpoint。原始事件和消息仍保留，Runner 从最新 checkpoint 边界构建有效历史。

### 进程重启与显式恢复

进程重启不会重启 Session。`session`、`session_input`、`session_message`、`event`、Context Epoch 和长期记忆仍然保留；线程、Provider stream、Tool Python 调用栈和 `SessionExecution.active()` 会清零。

- 读取 Session、context 或 history 不会触发 Provider 或 Tool。
- 未提升的 pending input 只有在新的 wake 或显式 `resume` 后才会执行。
- 已提升的输入不会被普通 wake 当作新工作重复执行；显式 `resume` 会从当前 durable history 开启新的 Provider turn。
- 崩溃前处于 pending/running 的 Tool 会在下一次真实执行时标记为 interrupted/error，不会自动重放其副作用。
- Horizon 当前不恢复旧 Provider stream，也不提供自动 crash replay。

## 内置能力

当前内置工具覆盖：

- 有界分页文本读取、文件搜索、写入和文本替换
- 文档加载、分块和本地 RAG
- Shell 命令和受约束的 Python 执行
- Git 状态、差异、分支及受控修改
- Web 搜索、网页抓取和浏览器自动化
- Durable Session、显式恢复、Context Epoch 和会话压缩
- 短期运行时记忆、长期 PersistentMemory 和向量存储
- 多用户、多项目工作区
- 用量统计、缓存、Trace 和运行指标
- 本地 MCP 服务的安装、配置、启停和状态管理

## 项目结构

| 路径 | 作用 |
| --- | --- |
| `main.py` | 命令行入口 |
| `core/` | AgentLoop、Durable Session、执行协调、上下文、记忆、Compaction 和 RAG |
| `tools/` | 本地工具实现、Schema、注册表和风险元数据 |
| `providers/` | OpenAI-compatible 模型适配层 |
| `api/` | FastAPI 接口 |
| `tui/` | 终端交互与本地服务管理。`model_menu.py` 处理模型选择，`transcript_rows.py` 生成消息显示行 |
| `frontend/` | 产品介绍和下载官网 |
| `mcp_servers/` | 仓库内置的本地 MCP Server |
| `cloud_mcp/` | Cloud MCP 预览基础设施 |
| `scripts/` | 启动、打包、审计和集成检查，通过 `run_checks.py` [运行测试](development.zh-CN.md#验证) |
| `tests/` | 运行逻辑、终端界面、打包和检查工具的单元测试 |
| `evals/` | 行为 Eval |

## 当前版本边界

- AgentLoop 当前使用仓库内置的本地工具。MCP 已有管理、连接和权限基础设施，但 MCP 工具尚未注入模型可调用的工具面。
- Cloud MCP 仍处于预览搭建阶段，远程工具执行尚未开放。
- `/chat` 是 durable admission 接口：返回 `session_id`、`message_id` 和 `admitted_seq`，不等待或返回最终模型答案。默认 `resume=true` 时只负责唤醒后台 Session execution。
- CLI 使用 `prompt(resume=False) -> resume()` 同步等待当前 Session drain，再读取并打印本轮最终输出；这与 API admission 语义有意区分。
- [会话 API](development.zh-CN.md#本地-api) 支持历史查询、队列控制、模型选择、会话删除和 `/session/{id}/events` SSE 订阅。
- TUI 支持模型文字流式显示和执行状态。完成消息仍写入原有 Session 历史；瞬时 token 使用有界内存缓冲，重连缺口通过持久化快照恢复。暂不提供 WebSocket。
- 进程重启后不会自动扫描或续跑旧 Session；Provider stream 和状态不确定的 Tool side effect 不会自动重放。
- Sandbox 是带权限、超时和输出限制的宿主机子进程执行器，不是容器或操作系统级隔离环境。
- API 默认只监听 `127.0.0.1`。当前 `/health` 和 `/status` 为公开端点，其余路由可通过 API Key 保护。

队列控制由 `session_input_control` 记录插队、取回及执行领取状态；插队保留原消息 ID 和接收时的权限。已被执行器领取的消息不能再取回。模型执行失败时保留剩余排队消息，读取历史不会自动重试。
