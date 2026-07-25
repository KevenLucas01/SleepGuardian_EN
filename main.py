"""
Sleep Guardian — Main Orchestrator
==================================
Ties together video capture, landmark inference, calculation
of biometric metrics, state machine, alerts, and rendering.

Execution:
    python main.py
"""

import sys
import time

import cv2

from config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    HUD_FRAME_SKIP,
    MAX_NO_FACE_FRAMES,
    CAMERA_RECONNECT_DELAY,
)
from detector import FaceMeshDetector, EARCalculator, MARCalculator
from engine import (
    FatigueState,
    FatigueStateMachine,
    DynamicCalibrator,
    AlertSystem,
)
from utils import draw_hud, draw_calibration_overlay


def main() -> None:
    """Main execution loop."""
    print("[Sleep Guardian] Initializing system...")

    # ── 1. Component Initialization ──
    try:
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        if not cap.isOpened():
            print(
                f"[Error] Failed to open camera {CAMERA_INDEX}. "
                "Check connection and permissions.",
                file=sys.stderr,
            )
            return

        # Inference and logic modules
        face_mesh = FaceMeshDetector()
        ear_calc = EARCalculator()
        mar_calc = MARCalculator()

        # Engine modules
        calibrator = DynamicCalibrator()
        state_machine = FatigueStateMachine()
        alert_system = AlertSystem()

    except Exception as e:
        print(f"[Fatal] Failed to initialize components: {e}", file=sys.stderr)
        return

    # ── 2. Loop Variables ──
    frame_count: int = 0
    no_face_counter: int = 0

    # FPS Calculation (EMA)
    fps: float = 0.0
    prev_time: float = time.monotonic()
    fps_alpha: float = 0.1

    # HUD State (updated only when a face is detected)
    hud_ear: float = 0.0
    hud_mar: float = 0.0
    hud_state: FatigueState = FatigueState.AWAKE
    hud_yawn_count: int = 0
    hud_is_yawning: bool = False
    hud_ear_counter: int = 0
    hud_landmarks = None

    print("[Sleep Guardian] System active. Press 'q' to quit.")

    # ── 3. Main Loop ──
    try:
        while True:
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            #  CAPTURE & VALIDATION
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            ret, frame = cap.read()
            if not ret:
                print(
                    "[Warning] Frame lost. "
                    f"Attempting reconnection in {CAMERA_RECONNECT_DELAY}s...",
                    file=sys.stderr,
                )
                time.sleep(CAMERA_RECONNECT_DELAY)
                cap.release()
                cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
                # Reset EMA filters to prevent temporal jumps
                ear_calc.reset()
                mar_calc.reset()
                continue

            # Mirror frame for intuitive feedback
            frame = cv2.flip(frame, 1)
            frame_count += 1

            # ── FPS (EMA-smoothed) ──
            now = time.monotonic()
            dt = now - prev_time
            prev_time = now
            instant_fps = 1.0 / dt if dt > 0 else 0.0
            fps = fps_alpha * instant_fps + (1.0 - fps_alpha) * fps

            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            #  INFERENCE (every frame, no skip)
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            landmarks = face_mesh.process(frame)

            if landmarks is not None:
                no_face_counter = 0

                # Biometric metrics (post-EMA)
                _, _, ear_avg = ear_calc.compute(landmarks)
                mar_val = mar_calc.compute(landmarks)

                # ── Dynamic calibration ──
                if not calibrator.is_calibrated:
                    calibrator.feed(ear_avg)
                    if calibrator.is_calibrated:
                        state_machine.set_threshold(calibrator.threshold)
                        print(
                            f"[Sleep Guardian] Calibration complete. "
                            f"Baseline EAR={calibrator.baseline:.4f}, "
                            f"Threshold={calibrator.threshold:.4f}",
                            file=sys.stderr,
                        )
                    # During calibration, maintain AWAKE state
                    current_state = FatigueState.AWAKE
                else:
                    # ── FSM Update ──
                    current_state = state_machine.update(ear_avg, mar_val)

                    # ── Microsleep Alert ──
                    if current_state == FatigueState.MICROSLEEP:
                        alert_system.trigger()
                    else:
                        # Driver woke up → cut alarm immediately
                        alert_system.stop()

                # Update HUD data
                hud_ear = ear_avg
                hud_mar = mar_val
                hud_state = current_state
                hud_yawn_count = state_machine.yawn_total
                hud_is_yawning = state_machine.is_yawning
                hud_ear_counter = state_machine.ear_counter
                hud_landmarks = landmarks

            else:
                # ── Face not detected ──
                no_face_counter += 1
                hud_landmarks = None

                if no_face_counter > MAX_NO_FACE_FRAMES:
                    # Reset to AWAKE after prolonged loss of face
                    hud_state = FatigueState.AWAKE
                    hud_ear_counter = 0
                # Otherwise, maintain last valid state (brief occlusion)

            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            #  HUD RENDERING (throttled)
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            should_draw_contours = (frame_count % HUD_FRAME_SKIP == 0)

            if not calibrator.is_calibrated:
                # Calibration overlay
                draw_calibration_overlay(
                    frame,
                    progress=calibrator.progress,
                    total=calibrator.total_frames,
                )
                # FPS in the corner during calibration
                cv2.putText(
                    frame, f"FPS: {fps:.0f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180),
                    1, cv2.LINE_AA,
                )
            else:
                # Main HUD
                draw_hud(
                    frame=frame,
                    ear_avg=hud_ear,
                    mar=hud_mar,
                    state=hud_state,
                    fps=fps,
                    yawn_count=hud_yawn_count,
                    is_yawning=hud_is_yawning,
                    ear_counter=hud_ear_counter,
                    threshold=state_machine.ear_threshold,
                    landmarks=hud_landmarks,
                    draw_contours=should_draw_contours,
                )

            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            #  DISPLAY & CONTROLS
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            cv2.imshow("Sleep Guardian", frame)

            # Wait 1ms and check for 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[Sleep Guardian] User interrupted. Exiting...")
                break

    except KeyboardInterrupt:
        print("\n[Sleep Guardian] Interrupted by user (Ctrl+C).")
    finally:
        # ── 4. Cleanup ──
        print("[Sleep Guardian] Shutting down...")
        alert_system.stop()
        cap.release()
        face_mesh.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
