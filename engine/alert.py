"""
engine.alert — Continuous Audio Alert System (Non-Blocking)
===========================================================
Primary platform: Windows (winsound.PlaySound with SND_ASYNC | SND_LOOP).
Fallback: terminal bell (\a) in loop via daemon thread for Linux/macOS.

Behavior:
    - trigger() starts playback in CONTINUOUS LOOP (intentionally annoying).
    - Sound repeats endlessly until stop() is called.
    - stop() is called by main.py when state EXITS MICROSLEEP.
    - Idempotent: repeated calls to trigger() while already active are no-ops.
"""

import platform
import threading

from config import ALERT_WAV_PATH


class AlertSystem:
    """
    Audio alert system with continuous repetition.

    The alert plays in an infinite loop while the MICROSLEEP state
    is active. The goal is to force the driver to wake up —
    the sound only stops when the eyes open (EAR ≥ threshold).

    Windows: winsound.PlaySound with SND_LOOP | SND_ASYNC.
    Fallback: daemon thread with fast looping beeps.

    Attributes
    ----------
    _is_windows : bool
        Platform detection flag.
    _active : bool
        True if the alert is playing (prevents re-triggering).
    _stop_event : threading.Event
        Signal to interrupt the cross-platform fallback loop.
    _fallback_thread : threading.Thread | None
        Fallback thread (Linux/macOS).
    """

    __slots__ = ("_is_windows", "_active", "_stop_event", "_fallback_thread")

    def __init__(self) -> None:
        self._is_windows = platform.system() == "Windows"
        self._active: bool = False
        self._stop_event = threading.Event()
        self._fallback_thread: threading.Thread | None = None

    @property
    def is_active(self) -> bool:
        """True if the alert is currently playing."""
        return self._active

    def trigger(self) -> None:
        """
        Starts audio alert in a continuous loop.

        Idempotent: if the alert is already active, does nothing.
        The sound repeats until stop() is explicitly called.
        """
        if self._active:
            return  # Already playing — no-op

        self._active = True

        if self._is_windows:
            self._play_windows_loop()
        else:
            self._play_fallback_loop()

    def _play_windows_loop(self) -> None:
        """Plays WAV in infinite loop via winsound (Windows-native)."""
        import winsound

        try:
            # SND_ASYNC: non-blocking (returns immediately)
            # SND_LOOP: repeats endlessly until PlaySound(None, SND_PURGE)
            # SND_FILENAME: reads from WAV file
            winsound.PlaySound(
                ALERT_WAV_PATH,
                winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
            )
        except Exception:
            # Fallback: system beep in loop via thread
            self._play_fallback_loop()

    def _play_fallback_loop(self) -> None:
        """Cross-platform fallback: fast beeps in daemon thread."""
        self._stop_event.clear()

        def _beep_loop() -> None:
            while not self._stop_event.is_set():
                print("\a", end="", flush=True)
                # Short interval between beeps to be annoying
                self._stop_event.wait(0.3)

        self._fallback_thread = threading.Thread(
            target=_beep_loop, daemon=True
        )
        self._fallback_thread.start()

    def stop(self) -> None:
        """
        Stops audio alert immediately.

        Called when the FSM state exits MICROSLEEP
        (driver opened their eyes).
        """
        if not self._active:
            return

        self._active = False

        # Stop winsound (Windows)
        if self._is_windows:
            try:
                import winsound

                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass

        # Stop fallback thread
        self._stop_event.set()
        if self._fallback_thread is not None:
            self._fallback_thread.join(timeout=1.0)
            self._fallback_thread = None
