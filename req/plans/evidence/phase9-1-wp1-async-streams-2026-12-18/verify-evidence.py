"""Verify WP1 stream-affinity follow-up evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='e1a0ad6ee98b27ac0e5a2471f010c4d5854a8307', require_compiled=True)
