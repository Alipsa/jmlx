"""Verify finite WP1 compile-mode evidence without native execution."""

from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
shared = root.parent / 'phase9-1-wp1-async-2026-12-15/verify-evidence.py'
runpy.run_path(str(shared))['main'](
    root, producer='e5ed3b75b893f8ba8371827653f3a236c5e5111a', require_compiled=True)
