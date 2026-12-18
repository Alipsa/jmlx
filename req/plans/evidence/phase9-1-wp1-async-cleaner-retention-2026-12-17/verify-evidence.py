"""Verify schema-8 retained-parent Cleaner and control evidence."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='57f3c706f6a6660c44e0b11d99a6b78ed92eec2d', require_compiled=True)
