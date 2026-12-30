"""Verify finite WP1 model-reload evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='aaaf3f25739126372efc871ec7d1a2788ae9e01c', require_compiled=True)
