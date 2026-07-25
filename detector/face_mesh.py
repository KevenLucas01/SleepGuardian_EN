"""
detector.face_mesh — MediaPipe Face Mesh Wrapper
================================================
Single responsibility: convert BGR frame to NumPy array (478, 3)
of normalized landmarks (x, y, z ∈ [0, 1]).

Performance:
    - cv2.cvtColor for BGR→RGB conversion (C++ optimized)
    - flags.writeable=False hint to avoid internal copy in MediaPipe
    - Vectorized extraction via list comprehension → np.array (< 1ms for 478 pts)
"""

import numpy as np
import cv2
import mediapipe as mp

from config import (
    MAX_NUM_FACES,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    REFINE_LANDMARKS,
)


class FaceMeshDetector:
    """Encapsulates the MediaPipe FaceMesh pipeline with a NumPy interface."""

    __slots__ = ("_mesh",)

    def __init__(self) -> None:
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=MAX_NUM_FACES,
            refine_landmarks=REFINE_LANDMARKS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )

    def process(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """
        Processes a BGR frame and returns landmarks as a (478, 3) array.

        Returns None if no face is detected in the frame.
        Coordinates are normalized in the [0, 1] range:
            - x: horizontal position (0=left, 1=right)
            - y: vertical position (0=top, 1=bottom)
            - z: relative depth (magnitude similar to x)

        Parameters
        ----------
        frame_bgr : np.ndarray
            Frame captured by the camera in BGR format, shape (H, W, 3).

        Returns
        -------
        np.ndarray | None
            Array (478, 3) with (x, y, z) coordinates, or None.
        """
        # BGR → RGB (cvtColor performs an optimized C++ copy)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Hint: array will not be modified → MediaPipe avoids internal copy
        frame_rgb.flags.writeable = False

        results = self._mesh.process(frame_rgb)

        if not results.multi_face_landmarks:
            return None

        # First detected face (max_num_faces=1)
        face = results.multi_face_landmarks[0]

        # Vectorized extraction: (478, 3) in one operation
        landmarks = np.array(
            [(lm.x, lm.y, lm.z) for lm in face.landmark],
            dtype=np.float64,
        )

        return landmarks

    def release(self) -> None:
        """Releases MediaPipe resources."""
        self._mesh.close()
