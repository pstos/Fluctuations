#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
checkpointing.py

Provides small utilities for persistent checkpoint management during long runs.

Workflow:
- `save_backup(...)` writes a NumPy `.npz` checkpoint to a temporary file first,
  then atomically replaces the target file.
- `clear_backup(...)` removes a checkpoint once the final output has been
  written successfully.

Intended use:
- Shared by long-running scripts such as `pde.py` to support automatic resume
  after an interruption.
- Keeps checkpoint writes robust against partial writes or crashes during save.

Notes:
- The backup cadence is controlled by `BIS` (expressed in seconds).
- Atomic replacement relies on `os.replace`, so readers either see the previous
  complete checkpoint or the newly written one.
"""

import os
from pathlib import Path
import numpy as np


BIS = 24 * 3600  # Backup interval (in seconds)


def save_backup(path: Path, **payload: object) -> None:
    """Write a single-file checkpoint atomically."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as handle:
        np.savez(handle, **payload)
    os.replace(tmp_path, path)


def clear_backup(path: Path) -> None:
    """Remove a checkpoint file if it exists."""
    path.unlink(missing_ok=True)
