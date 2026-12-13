import pytest
from app.configs import celery_app


@pytest.fixture(autouse=True)
def setup_celery():
  "Configura o Celery para  rodar em  eager mode e com broker e backend em memória."

  original_conf = celery_app.conf.copy()

  celery_app.conf.update(
    task_always_eager=True,
    task_eager_propagates=True,
    broker_url="memory://",
    result_backend="cache+memory://",
  )

  yield celery_app

  celery_app.conf.update(original_conf)