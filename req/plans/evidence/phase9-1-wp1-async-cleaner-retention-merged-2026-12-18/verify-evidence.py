"""Verify merged-code retained-parent Cleaner evidence (schema 8)."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='a9aa159eb906dec139d43319400b31cbb8d0147e', require_compiled=True)
