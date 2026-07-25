"""
engine.state_machine — Finite State Machine for Fatigue Detection
=================================================================
States:
    AWAKE       → EAR ≥ threshold, normal operation.
    DROWSY      → EAR < threshold, frame count started.
    MICROSLEEP  → EAR < threshold for ≥ EAR_CONSEC_FRAMES → critical alert.

Parallel channel:
    YAWNING     → MAR > MAR_THRESHOLD for ≥ MAR_CONSEC_FRAMES.
    Independent boolean flag separate from EAR states.

Transitions:
    AWAKE ──(EAR < thresh)──→ DROWSY ──(frames ≥ N)──→ MICROSLEEP
      ↑                          │                          │
      └──(EAR ≥ thresh)─────────┴──────────────────────────┘
"""

from enum import Enum, auto

from config import EAR_CONSEC_FRAMES, MAR_THRESHOLD, MAR_CONSEC_FRAMES


class FatigueState(Enum):
    """States of the fatigue machine."""

    AWAKE = auto()
    DROWSY = auto()
    MICROSLEEP = auto()


class FatigueStateMachine:
    """
    Fatigue FSM with consecutive frame counters.

    The EAR threshold is injected externally (via set_threshold)
    after dynamic calibration. Until then, it uses the fallback from config.py.

    Attributes
    ----------
    _state : FatigueState
        Current state of the FSM.
    _ear_counter : int
        Consecutive frames with EAR < threshold.
    _mar_counter : int
        Consecutive frames with MAR > MAR_THRESHOLD.
    _yawn_total : int
        Accumulated total of yawns in the session.
    _is_yawning : bool
        Active yawn flag (to prevent double counting).
    _ear_threshold : float
        Active EAR threshold (updated by calibration).
    """

    __slots__ = (
        "_state",
        "_ear_counter",
        "_mar_counter",
        "_yawn_total",
        "_is_yawning",
        "_ear_threshold",
    )

    def __init__(self) -> None:
        self._state = FatigueState.AWAKE
        self._ear_counter: int = 0
        self._mar_counter: int = 0
        self._yawn_total: int = 0
        self._is_yawning: bool = False
        self._ear_threshold: float = 0.20  # Override via set_threshold()

    # ──────── Properties ────────

    @property
    def state(self) -> FatigueState:
        """Current state of the FSM."""
        return self._state

    @property
    def ear_counter(self) -> int:
        """Consecutive frames with EAR below threshold."""
        return self._ear_counter

    @property
    def mar_counter(self) -> int:
        """Consecutive frames with MAR above threshold."""
        return self._mar_counter

    @property
    def yawn_total(self) -> int:
        """Total yawns detected in the session."""
        return self._yawn_total

    @property
    def is_yawning(self) -> bool:
        """True if a yawn is in progress."""
        return self._is_yawning

    @property
    def ear_threshold(self) -> float:
        """Active EAR threshold."""
        return self._ear_threshold

    # ──────── Control ────────

    def set_threshold(self, threshold: float) -> None:
        """
        Updates the EAR threshold (called after dynamic calibration).

        Parameters
        ----------
        threshold : float
            New threshold derived from baseline × multiplier.
        """
        self._ear_threshold = threshold

    def update(self, ear: float, mar: float) -> FatigueState:
        """
        Updates the FSM with new EAR and MAR values.

        Parameters
        ----------
        ear : float
            Filtered average EAR (post-EMA).
        mar : float
            Filtered MAR (post-EMA).

        Returns
        -------
        FatigueState
            Resulting state after transition.
        """
        # ── EAR Channel: AWAKE → DROWSY → MICROSLEEP ──
        if ear < self._ear_threshold:
            self._ear_counter += 1
            if self._ear_counter >= EAR_CONSEC_FRAMES:
                self._state = FatigueState.MICROSLEEP
            else:
                self._state = FatigueState.DROWSY
        else:
            self._ear_counter = 0
            self._state = FatigueState.AWAKE

        # ── MAR Channel: yawn detection (parallel) ──
        if mar > MAR_THRESHOLD:
            self._mar_counter += 1
            if self._mar_counter >= MAR_CONSEC_FRAMES:
                if not self._is_yawning:
                    self._yawn_total += 1
                    self._is_yawning = True
        else:
            self._mar_counter = 0
            self._is_yawning = False

        return self._state
