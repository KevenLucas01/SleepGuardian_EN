"""
Sleep Guardian — Central Configuration
======================================
Immutable constants, parametric thresholds and topological indices
for MediaPipe Face Mesh (478 landmarks, refine_landmarks=True).

Index convention (EAR/MAR):
    [p1, p2, p3, p4, p5, p6]
    p1 = outer/left corner
    p2 = upper medial eyelid / upper central lip
    p3 = upper lateral eyelid / upper lateral lip
    p4 = inner/right corner
    p5 = lower lateral eyelid / lower lateral lip
    p6 = lower medial eyelid / lower central lip
"""

from typing import Tuple

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  LANDMARKS — EYES (EAR)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Ref: Soukupová & Čech, "Real-Time Eye Blink Detection using Facial Landmarks" (2016)
#  Mapping for MediaPipe Face Mesh 478-point topology.

LEFT_EYE_IDX: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)
#  p1=33  (outer corner)       p4=133 (inner corner)
#  p2=160 (upper medial)       p5=153 (lower lateral)
#  p3=158 (upper lateral)      p6=144 (lower medial)

RIGHT_EYE_IDX: Tuple[int, ...] = (263, 387, 385, 362, 380, 373)
#  p1=263 (outer corner)       p4=362 (inner corner)
#  p2=387 (upper medial)       p5=380 (lower lateral)
#  p3=385 (upper lateral)      p6=373 (lower medial)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  LANDMARKS — MOUTH (MAR)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MOUTH_IDX: Tuple[int, ...] = (61, 13, 312, 291, 317, 14)
#  p1=61  (left corner)        p4=291 (right corner)
#  p2=13  (upper lip center)   p5=317 (lower lip right)
#  p3=312 (upper lip right)    p6=14  (lower lip center)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  FULL CONTOURS (RENDERING / POLYLINES)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

LEFT_EYE_CONTOUR: Tuple[int, ...] = (
    33, 246, 161, 160, 159, 158, 157, 173,
    133, 155, 154, 153, 145, 144, 163, 7,
)
RIGHT_EYE_CONTOUR: Tuple[int, ...] = (
    263, 466, 388, 387, 386, 385, 384, 398,
    362, 382, 381, 380, 374, 373, 390, 249,
)
MOUTH_CONTOUR: Tuple[int, ...] = (
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  THRESHOLDS AND FRAME COUNTERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# EAR — static fallback (used ONLY if calibration fails)
EAR_THRESHOLD_DEFAULT: float = 0.20
# Consecutive frames with EAR < threshold → MICROSLEEP
EAR_CONSEC_FRAMES: int = 20

# Dynamic calibration: threshold = baseline_ear × multiplier
EAR_BASELINE_MULTIPLIER: float = 0.80

# MAR — static threshold (mouth has less anatomical variation than eyes)
MAR_THRESHOLD: float = 0.75
# Consecutive frames with MAR > threshold → YAWNING confirmed
MAR_CONSEC_FRAMES: int = 15

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DYNAMIC CALIBRATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Number of valid frames to calculate baseline EAR
CALIBRATION_FRAMES: int = 30
# Acceptable EAR range during calibration (rejects outliers)
CALIBRATION_EAR_MIN: float = 0.10
CALIBRATION_EAR_MAX: float = 0.50

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  EMA FILTER (Exponential Moving Average)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  S_t = α · X_t + (1 − α) · S_{t-1}
#  α = 0.3 → τ ≈ 93ms at 30fps (3 frames for 63% step response)

EMA_ALPHA: float = 0.3

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CAMERA AND PERFORMANCE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CAMERA_INDEX: int = 0
FRAME_WIDTH: int = 640
FRAME_HEIGHT: int = 480

# Rendering throttling: contours drawn every N frames.
# Inference and state logic run every frame (30fps).
# Textual HUD (EAR/MAR/FPS) renders every frame (negligible cost).
# Polylines (eye/mouth contours) render every HUD_FRAME_SKIP frames.
HUD_FRAME_SKIP: int = 2

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MEDIAPIPE FACE MESH
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MAX_NUM_FACES: int = 1
MIN_DETECTION_CONFIDENCE: float = 0.5
MIN_TRACKING_CONFIDENCE: float = 0.5
# 478 landmarks (includes iris) — required for periorbital precision
REFINE_LANDMARKS: bool = True

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ALERTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ALERT_WAV_PATH: str = "assets/alert.wav"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  FAULT TOLERANCE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Frames without a detected face before resetting state to AWAKE
MAX_NO_FACE_FRAMES: int = 10
# Camera reconnection delay (seconds)
CAMERA_RECONNECT_DELAY: float = 0.5
