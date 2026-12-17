"""Project-wide logging with Rich formatting."""

from __future__ import annotations

import logging

from rich.logging import RichHandler

_CONFIGURED = False


def get_logger(name: str = "cropclass") -> logging.Logger:
    """Return a logger; configures a single Rich handler on first use."""
    global _CONFIGURED
    if not _CONFIGURED:
        logging.basicConfig(
            level=logging.INFO,
            format="%(message)s",
            datefmt="[%X]",
            handlers=[RichHandler(rich_tracebacks=True, show_path=False, markup=True)],
        )
        for noisy in ("urllib3", "rasterio", "fiona", "PIL", "matplotlib", "googleapiclient", "pyogrio"):
            logging.getLogger(noisy).setLevel(logging.ERROR)
        _CONFIGURED = True
    return logging.getLogger(name)
