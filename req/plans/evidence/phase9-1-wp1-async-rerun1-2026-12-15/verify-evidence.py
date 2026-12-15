"""Verify rerun evidence with the shared WP1 checks and required executable digests."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['verify'](
    root, producer='9f7de97e7e9057beb053142315768711c45401fe', require_compiled=True)
