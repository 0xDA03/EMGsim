"""GPU-accelerated motor unit pool and surface EMG simulator backend."""

from .device import device_summary, get_device
from .io import save_run

__all__ = ["device_summary", "get_device", "save_run"]
