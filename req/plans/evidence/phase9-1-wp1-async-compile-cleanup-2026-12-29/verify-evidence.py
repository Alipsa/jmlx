"""Verify finite WP1 compile-cleanup evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='604000d82e8ec40da12a53e0554d30fa0d37fd17', require_compiled=True)
