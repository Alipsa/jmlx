"""Verify finite WP1 compile-memory evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='ae3558fdd97e3a40e61edb966d4586b9956be1aa', require_compiled=True)
