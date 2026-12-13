"""
app/tasks/manager.py
~~~~~~~~~~~~~~~~~~~~
Gerenciador de tarefas em background.

Responsabilidades:
- Criar, rastrear e cancelar tarefas.
- Expor métodos de atualização de estado para os workers (mark_running,
  mark_module_complete, mark_completed, mark_failed).
- Limpeza de tarefas expiradas via cleanup_expired().

O despacho e a execução das tarefas em background NÃO são responsabilidade
desta classe — ver app/routers/analysis.py para o ponto de integração.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from app.schemas.request import AnalysisRequest
from app.schemas.response import (
  AnalysisResults,
  TaskError,
  TaskProgress,
  TaskStatus,
)


@dataclass
class TaskRecord:
  """Estado completo de uma tarefa de análise mantido em memória."""

  task_id: str
  status: TaskStatus
  request: AnalysisRequest
  created_at: datetime
  completed_at: datetime | None = None
  results: AnalysisResults | None = None
  error: TaskError | None = None
  completed_modules: list[str] = field(default_factory=list)

  @property
  def pending_modules(self) -> list[str]:
    """Módulos ainda não concluídos."""
    return [m.value for m in self.request.modules if m.value not in self.completed_modules]

  @property
  def progress(self) -> TaskProgress:
    """Snapshot do progresso atual da tarefa."""
    return TaskProgress(
      completed_modules=list(self.completed_modules),
      pending_modules=self.pending_modules,
    )


class TaskManager:
  """
  Gerenciador de tarefas em memória, thread-safe via asyncio.Lock.

  Instancie uma única vez (singleton) e injete via Depends() nos routers.
  """

  def __init__(self) -> None:
    self._tasks: dict[str, TaskRecord] = {}
    self._lock = asyncio.Lock()

  async def get(self, task_id: str) -> TaskRecord | None:
    """Retorna o registro de uma tarefa ou None se não encontrada."""
    async with self._lock:
      return self._tasks.get(task_id)

  async def cancel(self, task_id: str) -> bool:
    """
    Tenta cancelar uma tarefa PENDING ou RUNNING.

    Retorna True se o cancelamento foi registrado com sucesso.
    Retorna False se a tarefa já estiver em estado terminal
    (COMPLETED, FAILED ou CANCELLED) — o router deve responder 409.
    """
    async with self._lock:
      task = self._tasks.get(task_id)
      if task is None:
        return False
      if task.status in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
        return False
      task.status = TaskStatus.CANCELLED
      task.completed_at = datetime.now(tz=timezone.utc)
      return True

  async def cleanup_expired(self, ttl_seconds: int) -> int:
    """
    Remove tarefas em estado terminal que ultrapassaram o TTL.

    Deve ser agendado periodicamente pelo sistema de background tasks
    (ex: a cada hora). Retorna o número de tarefas removidas.
    """
    cutoff = datetime.now(tz=timezone.utc) - timedelta(seconds=ttl_seconds)
    terminal_statuses = {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
    to_delete: list[str] = []

    async with self._lock:
      for task_id, task in self._tasks.items():
        if task.status in terminal_statuses and task.created_at < cutoff:
          to_delete.append(task_id)
      for task_id in to_delete:
        del self._tasks[task_id]

    return len(to_delete)


# ── Singleton e injeção de dependência ───────────────────────────────────── #

_task_manager = TaskManager()


def get_task_manager() -> TaskManager:
  """Dependência FastAPI — injeta o TaskManager singleton via Depends()."""
  return _task_manager
