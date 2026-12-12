"""
app/configs.py
~~~~~~~~~~~~~~
Alias para app.config para compatibilidade.
"""

from app.config import config, _Config, celery_app

__all__ = ["config", "_Config", "celery_app"]
