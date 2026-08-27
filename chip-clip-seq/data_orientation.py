from __future__ import annotations

import numpy as np


def archived_channels_last(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features)
    if features.ndim != 3 or features.shape[1:] != (4, 200):
        raise AssertionError(
            "expected archived ChIP features shaped (rows, 4, 200); "
            f"got {features.shape}"
        )
    channels_last = features.transpose(0, 2, 1)
    if channels_last.shape[1:] != (200, 4):
        raise AssertionError("ChIP channel transpose failed")
    return channels_last
