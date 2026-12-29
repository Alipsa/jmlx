"""Verify finite WP1 compile specialization evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='36660d8646fa7f9da068c00d7207ecd061555307', require_compiled=True)
