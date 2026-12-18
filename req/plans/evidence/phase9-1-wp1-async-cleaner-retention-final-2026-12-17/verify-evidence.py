"""Verify schema-8 retained-parent Cleaner and control evidence."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='bf66b5e88c4cbee2376ec7097303b6a14b3c3631', require_compiled=True)
