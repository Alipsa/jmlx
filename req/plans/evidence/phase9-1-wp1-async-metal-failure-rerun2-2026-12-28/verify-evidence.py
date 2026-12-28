"""Verify WP1 delayed GPU-stream failure evidence (schema 13) without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='24c62150e16c4abd0e44daeb5de0817b6db6a165', require_compiled=True)
