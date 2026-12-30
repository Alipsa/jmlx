"""Verify finite WP1 model-reload evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='f5b592721622e7d1d23ea441a20df230f57e10a7', require_compiled=True)
