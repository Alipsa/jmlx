"""Verify schema-7 parent-delta Cleaner and control evidence."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='ba1e2757b7800d36da26b0d86d381ad99c1b97ad', require_compiled=True)
