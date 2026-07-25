"""
detector.mar — Vectorized Calculation of MAR (Mouth Aspect Ratio)
=================================================================
Formula analogous to EAR, applied to the 6 mouth landmarks:

    MAR = (‖p2 − p6‖ + ‖p3 − p5‖) / (2 · ‖p1 − p4‖)

Where:
    p1 = left corner (idx 61)
    p2 = upper lip center (idx 13)
    p3 = upper lip right (idx 312)
    p4 = right corner (idx 291)
    p5 = lower lip right (idx 317)
    p6 = lower lip center (idx 14)

Post-processing: EMA filter identical to the EAR module.
"""

import numpy as np

from config import MOUTH_IDX, EMA_ALPHA


def _compute_mar_raw(landmarks: np.ndarray) -> float:
    """
    Calculates raw MAR (without filter).

    Parameters
    ----------
    landmarks : np.ndarray
        Array (478, 3) of normalized landmarks.

    Returns
    -------
    float
        Raw MAR value. Returns 0.0 in case of degeneracy.
    """
    pts = landmarks[list(MOUTH_IDX), :2]  # (6, 2)

    # Vertical distances (mouth opening)
    A = np.linalg.norm(pts[1] - pts[5])  # ‖p2 − p6‖ (center)
    B = np.linalg.norm(pts[2] - pts[4])  # ‖p3 − p5‖ (lateral)

    # Horizontal distance (mouth width)
    C = np.linalg.norm(pts[0] - pts[3])  # ‖p1 − p4‖

    if C < 1e-6:
        return 0.0

    return (A + B) / (2.0 * C)


class MARCalculator:
    """
    MAR calculator with integrated EMA filter.

    Attributes
    ----------
    _alpha : float
        EMA smoothing factor.
    _ema_value : float | None
        Current EMA state (None until first frame).
    """

    __slots__ = ("_alpha", "_ema_value")

    def __init__(self, alpha: float = EMA_ALPHA) -> None:
        self._alpha = alpha
        self._ema_value: float | None = None

    def compute(self, landmarks: np.ndarray) -> float:
        """
        Calculates filtered MAR (EMA).

        Parameters
        ----------
        landmarks : np.ndarray
            Array (478, 3) of normalized landmarks.

        Returns
        -------
        float
            MAR value after EMA filtering.
        """
        raw = _compute_mar_raw(landmarks)

        if self._ema_value is None:
            self._ema_value = raw
        else:
            self._ema_value = (
                self._alpha * raw + (1.0 - self._alpha) * self._ema_value
            )

        return self._ema_value

    def reset(self) -> None:
        """Resets EMA state."""
        self._ema_value = None
