"""Verify finite WP1 pipeline request-state evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='ee78841c68e07671ab86f137201e9789554cc4c2', require_compiled=True)
