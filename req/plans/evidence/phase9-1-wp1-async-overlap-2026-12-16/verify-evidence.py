"""Verify schema-2 overlap evidence with the shared WP1 checks."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='753b25e3cef2f17ec136d4609b51549d1ad8798d', require_compiled=True)
