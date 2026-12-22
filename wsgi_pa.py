"""WSGI entrypoint for PythonAnywhere (wraps FastAPI ASGI app via a2wsgi)."""

from __future__ import annotations

import sys
from pathlib import Path

from a2wsgi import ASGIMiddleware

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.main import app  # noqa: E402

application = ASGIMiddleware(app)
