"""Binary run serialization for the browser viewer."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch


def _to_export_array(arr: torch.Tensor | np.ndarray) -> tuple[np.ndarray, str]:
    """Convert a tensor or ndarray to a little-endian C-contiguous float32 or int32 array."""
    np_arr = arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)
    if np.issubdtype(np_arr.dtype, np.integer):
        dtype_name = "int32"
        np_dtype = np.dtype("<i4")
    else:
        dtype_name = "float32"
        np_dtype = np.dtype("<f4")
    contiguous = np.ascontiguousarray(np_arr, dtype=np_dtype)
    return contiguous, dtype_name


def save_run(
    run_dir: str | Path,
    manifest: dict,
    arrays: dict[str, torch.Tensor | np.ndarray],
) -> Path:
    """Write binary array files and manifest.json into run_dir."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = copy.deepcopy(manifest)
    array_entries: dict[str, dict[str, object]] = {}

    for name, arr in arrays.items():
        export_arr, dtype_name = _to_export_array(arr)
        file_name = f"{name}.bin"
        (out_dir / file_name).write_bytes(export_arr.tobytes(order="C"))
        array_entries[name] = {
            "file": file_name,
            "dtype": dtype_name,
            "shape": list(export_arr.shape),
        }

    meta["arrays"] = array_entries
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir
