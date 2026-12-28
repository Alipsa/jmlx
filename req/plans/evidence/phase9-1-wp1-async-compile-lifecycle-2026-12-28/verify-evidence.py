"""Verify finite WP1 shaped compile lifecycle evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='f4e138168f131aed53ab0259c76b69eb907c68f6', require_compiled=True)
