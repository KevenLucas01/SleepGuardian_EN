"""
engine.calibration — Dynamic Calibration of EAR Threshold
=========================================================
Collects the average EAR from the first N valid frames to establish
the user's personal baseline. The fatigue threshold is derived
dynamically:

    threshold = EAR_baseline × multiplier (default: 0.80)

This eliminates false positives caused by anatomical variation
(e.g., naturally narrower eyes, eyelid ptosis).

Fallback: if calibration does not complete (e.g. face not detected
for long enough), the static threshold (0.20) is maintained.
"""

import numpy as np

from config import (
    CALIBRATION_FRAMES,
    EAR_BASELINE_MULTIPLIER,
    EAR_THRESHOLD_DEFAULT,
    CALIBRATION_EAR_MIN,
    CALIBRATION_EAR_MAX,
)


class DynamicCalibrator:
    """
    EAR baseline calibrator with outlier rejection.

    The calibrator only accepts EAR values within the range
    [CALIBRATION_EAR_MIN, CALIBRATION_EAR_MAX] to avoid
    contamination from frames with partial occlusion or
    noisy detection.

    Attributes
    ----------
    _n_frames : int
        Number of frames required to complete calibration.
    _multiplier : float
        Multiplier over the baseline to define the threshold.
    _buffer : list[float]
        Buffer of EAR values collected during calibration.
    _baseline : float | None
        Average EAR in alert state (None until calibration is complete).
    _threshold : float
        Active threshold (starts with static fallback).
    _calibrated : bool
        Calibration complete flag.
    """

    __slots__ = (
        "_n_frames",
        "_multiplier",
        "_buffer",
        "_baseline",
        "_threshold",
        "_calibrated",
    )

    def __init__(
        self,
        n_frames: int = CALIBRATION_FRAMES,
        multiplier: float = EAR_BASELINE_MULTIPLIER,
    ) -> None:
        self._n_frames = n_frames
        self._multiplier = multiplier
        self._buffer: list[float] = []
        self._baseline: float | None = None
        self._threshold: float = EAR_THRESHOLD_DEFAULT
        self._calibrated: bool = False

    @property
    def is_calibrated(self) -> bool:
        """Returns True if calibration was successfully completed."""
        return self._calibrated

    @property
    def threshold(self) -> float:
        """
        Active EAR threshold.
        Before calibration: EAR_THRESHOLD_DEFAULT (0.20).
        After calibration: baseline × multiplier.
        """
        return self._threshold

    @property
    def baseline(self) -> float | None:
        """Average EAR from baseline (None if not calibrated)."""
        return self._baseline

    @property
    def progress(self) -> int:
        """Number of valid frames collected so far."""
        return len(self._buffer)

    @property
    def total_frames(self) -> int:
        """Total number of frames required for calibration."""
        return self._n_frames

    def feed(self, ear_avg: float) -> bool:
        """
        Feeds an average EAR value to the calibration buffer.

        Values outside the [CALIBRATION_EAR_MIN, CALIBRATION_EAR_MAX]
        range are silently rejected (outliers).

        Parameters
        ----------
        ear_avg : float
            Average EAR (average of left and right eye).

        Returns
        -------
        bool
            True if calibration is complete (in this frame or previously).
        """
        if self._calibrated:
            return True

        # Outlier rejection: avoids contaminating baseline with
        # frames where eyes are closed or detection failed
        if ear_avg < CALIBRATION_EAR_MIN or ear_avg > CALIBRATION_EAR_MAX:
            return False

        self._buffer.append(ear_avg)

        if len(self._buffer) >= self._n_frames:
            self._baseline = float(np.mean(self._buffer))
            self._threshold = self._baseline * self._multiplier
            self._calibrated = True
            return True

        return False
