"""Verify finite WP1 shaped compile lifecycle evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='959eff8af77da4e857f5a8d114f06774057c3655', require_compiled=True)
