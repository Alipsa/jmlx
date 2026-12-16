"""Verify schema-4 Cleaner/control evidence with the shared WP1 checks."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='efa7cdad12d761a625a4630dff38d1c2cecdea60', require_compiled=True)
