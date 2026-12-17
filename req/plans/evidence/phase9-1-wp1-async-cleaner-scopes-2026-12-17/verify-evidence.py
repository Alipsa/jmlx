"""Verify schema-6 child/parent Cleaner and control evidence."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='f0de773b31967041f9b57c1f23eb44019787515f', require_compiled=True)
