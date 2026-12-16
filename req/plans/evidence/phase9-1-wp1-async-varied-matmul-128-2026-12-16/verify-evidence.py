"""Verify one varied-workload evidence bundle with the shared WP1 checks."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='d48fb6a2d8cb488969e5df5676c8784464ff5f5b', require_compiled=True)
