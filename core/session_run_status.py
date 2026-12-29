"""Safe durable execution outcomes for the presentation transcript."""

from core.model_connections import ModelUnconfiguredError
from core.system_context import SystemContextInitializationBlocked


RUN_FINISHED = 'session.run.finished'
RunOutcome = dict[str, str | dict[str, str]]


def run_outcome(
    *, cancelled: bool, model_failed: bool, failure: BaseException | None,
) -> RunOutcome:
    """Resolve competing terminal signals without publishing exception details."""
    if cancelled:
        return {"status": "interrupted"}
    if model_failed:
        code, message = "provider_failed", "模型调用失败，请检查模型配置、连接和服务状态"
    elif isinstance(failure, ModelUnconfiguredError):
        code, message = "model_unconfigured", ModelUnconfiguredError.public_message
    elif isinstance(failure, SystemContextInitializationBlocked):
        code, message = "system_context_unavailable", "无法加载本地记忆或项目指令，请检查本地数据与文件权限"
    elif failure is not None:
        code, message = "execution_failed", "运行器执行出错，请检查本地配置与日志"
    else:
        return {"status": "completed"}
    return {"status": "failed", "error": {"code": code, "message": message}}


def project_run_finished(connection, event):
    if event.data.get('session_id') != event.aggregate_id or event.data.get('status') not in {'completed', 'failed', 'interrupted'}:
        raise ValueError('Invalid session run outcome')
    cursor = connection.execute('UPDATE session SET time_updated = ? WHERE id = ?', (event.time_created, event.aggregate_id))
    if cursor.rowcount != 1:
        raise ValueError('Session does not exist')
