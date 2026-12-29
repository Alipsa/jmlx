"""Verify stride-asserted WP1 specialization evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='54374beffbc6099a67161144860fc9debe1e0d87', require_compiled=True)
