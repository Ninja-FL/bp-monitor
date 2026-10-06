"""Framework-independent readers for competition recordings."""

from .track1 import ACC_CHANNELS, PPG_CHANNELS, load_subject, load_targets

__all__ = ["ACC_CHANNELS", "PPG_CHANNELS", "load_subject", "load_targets"]
