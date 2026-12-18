"""Verify WP1 bounded completion/failure evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='7358156e9625128d76b6bdd770d500c1c8f215d1', require_compiled=True)
