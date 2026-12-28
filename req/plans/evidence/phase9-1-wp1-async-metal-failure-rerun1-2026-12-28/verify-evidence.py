"""Verify WP1 delayed GPU-stream failure evidence (schema 12) without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='df2cd2778785bac8a7f345826959657e7862bdf0', require_compiled=True)
