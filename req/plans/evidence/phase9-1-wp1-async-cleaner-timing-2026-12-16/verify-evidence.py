"""Verify schema-5 Cleaner timing/control evidence with the shared WP1 checks."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='ff00f9312385c417dc370fc1dfcb5f462f497216', require_compiled=True)
