"""
detector.ear — Vectorized Calculation of EAR (Eye Aspect Ratio)
===============================================================
Formula (Soukupová & Čech, 2016):

    EAR = (‖p2 − p6‖ + ‖p3 − p5‖) / (2 · ‖p1 − p4‖)

Where p1..p6 are the 6 eyelid landmarks defined in config.py.

Post-processing:
    EMA (Exponential Moving Average) filter applied to the output to
    smooth out stochastic micro-oscillations from MediaPipe before
    passing the signal to the State Machine.

    S_t = α · X_t + (1 − α) · S_{t−1}
"""

import numpy as np

from config import LEFT_EYE_IDX, RIGHT_EYE_IDX, EMA_ALPHA


def _compute_ear_raw(landmarks: np.ndarray, eye_indices: tuple) -> float:
    """
    Calculates raw EAR (without filter) for one eye.

    Parameters
    ----------
    landmarks : np.ndarray
        Array (478, 3) of normalized landmarks.
    eye_indices : tuple
        Tuple of 6 indices [p1, p2, p3, p4, p5, p6].

    Returns
    -------
    float
        Raw EAR value. Returns 0.0 in case of geometric degeneracy.
    """
    # Vectorized slicing: extracts (6, 2) discarding z coordinate
    pts = landmarks[list(eye_indices), :2]

    # Vertical distances (upper ↔ lower eyelid)
    A = np.linalg.norm(pts[1] - pts[5])  # ‖p2 − p6‖
    B = np.linalg.norm(pts[2] - pts[4])  # ‖p3 − p5‖

    # Horizontal distance (outer ↔ inner corner)
    C = np.linalg.norm(pts[0] - pts[3])  # ‖p1 − p4‖

    # Guard: degeneracy (collinear or overlapping points)
    if C < 1e-6:
        return 0.0

    return (A + B) / (2.0 * C)


class EARCalculator:
    """
    EAR calculator with integrated EMA filter.

    The EMA filter smooths the frame-by-frame signal, preventing
    MediaPipe micro-oscillations from prematurely resetting the
    consecutive frames counter in the State Machine.

    Attributes
    ----------
    _alpha : float
        EMA smoothing factor (0 < α ≤ 1).
    _ema_left : float | None
        EMA state for the left eye (None until first frame).
    _ema_right : float | None
        EMA state for the right eye (None until first frame).
    """

    __slots__ = ("_alpha", "_ema_left", "_ema_right")

    def __init__(self, alpha: float = EMA_ALPHA) -> None:
        self._alpha = alpha
        self._ema_left: float | None = None
        self._ema_right: float | None = None

    def compute(
        self, landmarks: np.ndarray
    ) -> tuple[float, float, float]:
        """
        Calculates filtered EAR (EMA) for both eyes.

        Parameters
        ----------
        landmarks : np.ndarray
            Array (478, 3) of normalized landmarks.

        Returns
        -------
        tuple[float, float, float]
            (ear_left, ear_right, ear_avg) after EMA filtering.
        """
        raw_left = _compute_ear_raw(landmarks, LEFT_EYE_IDX)
        raw_right = _compute_ear_raw(landmarks, RIGHT_EYE_IDX)

        # Initialization: first frame defines EMA state
        if self._ema_left is None:
            self._ema_left = raw_left
            self._ema_right = raw_right
        else:
            # S_t = α · X_t + (1 − α) · S_{t−1}
            self._ema_left = (
                self._alpha * raw_left + (1.0 - self._alpha) * self._ema_left
            )
            self._ema_right = (
                self._alpha * raw_right + (1.0 - self._alpha) * self._ema_right
            )

        avg = (self._ema_left + self._ema_right) / 2.0
        return self._ema_left, self._ema_right, avg

    def reset(self) -> None:
        """Resets EMA state (e.g. after camera reconnection)."""
        self._ema_left = None
        self._ema_right = None
