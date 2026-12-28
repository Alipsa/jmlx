"""Verify WP1 delayed GPU-stream failure evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='c7443fed5afedb8d39696f863bf293d24cbd6b79', require_compiled=True)
