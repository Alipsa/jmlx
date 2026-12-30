"""Verify finite WP1 pipeline request-state evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='57a267381e6122c8d34eb69bfc417268b6c21ac0', require_compiled=True)
