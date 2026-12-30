"""Verify finite WP1 compile-memory evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='77efb512fe29d810965695b65258a3d15f4b1e2e', require_compiled=True)
