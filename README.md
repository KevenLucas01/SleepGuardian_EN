<div align="center">

# 🛡️ Sleep Guardian

### Real-Time Driver Drowsiness Detection System

[![Python](https://img.shields.io/badge/Python-3.10_a_3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-00897B?style=for-the-badge&logo=google&logoColor=white)](https://mediapipe.dev)
[![NumPy](https://img.shields.io/badge/NumPy-2.0+-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Status-MVP-brightgreen?style=for-the-badge)]()

*A non-intrusive vehicle fatigue monitoring system powered by computer vision, using topological facial landmark analysis to detect microsleep events and prevent drowsy driving accidents.*
<br>
*Developed as an academic project for the **Universidade de Brasília (UnB)**.*

---

[Features](#-features) •
[Architecture](#-architecture) •
[Math](#-mathematical-foundation) •
[Installation](#-installation) •
[Usage](#-usage) •
[Configuration](#-configuration)

</div>

---

## 🎥 Demo

<div align="center">
  <video src="https://github.com/KevenLucas01/SleepGuardian_EN/raw/main/assets/SleepGuardian.mp4" width="100%" controls="controls" muted="muted"></video>
</div>

---
## 📋 About

**Sleep Guardian** is an Advanced Driver Assistance System (ADAS) prototype that monitors driver alertness in real-time using a standard webcam. The system detects two primary fatigue indicators:

| Indicator | Metric | Detection |
|-----------|--------|-----------|
| 🔴 **Microsleep** | Eye Aspect Ratio (EAR) | Prolonged eye closure |
| 🟠 **Yawning** | Mouth Aspect Ratio (MAR) | Excessive mouth opening |

When a dangerous level of drowsiness is detected, the system triggers a **continuous, repeating audio alarm** that **only stops when the driver opens their eyes**.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎯 **Real-time face tracking** | 478 landmarks via MediaPipe Face Mesh |
| 👁️ **Eye Aspect Ratio (EAR)** | Blink and microsleep detection |
| 👄 **Mouth Aspect Ratio (MAR)** | Yawn detection and counting |
| 🧠 **Dynamic calibration** | Personal EAR baseline from first 30 valid frames |
| 📊 **EMA filter** | Exponential Moving Average for signal stabilization |
| 🚨 **Continuous alarm** | Loops endlessly until the driver wakes up — no snooze! |
| 📈 **Real-time HUD** | EAR/MAR bars, state badge, FPS counter, yawn counter |
| ⚡ **Optimized rendering** | Inference at 30fps, contour drawing throttled to 15fps |
| 🛡️ **Fault tolerance** | Graceful handling of face occlusion and camera disconnection |
| 🔧 **Modular architecture** | Clean separation of concerns across packages |

---

## 🏗️ Architecture

### Data Flow

```mermaid
flowchart LR
    CAM["📷 Webcam<br/>(DirectShow)"] --> FM["🧠 FaceMesh<br/>478 landmarks"]
    FM -->|"array (478,3)"| EAR["👁️ EAR<br/>+ EMA Filter"]
    FM -->|"array (478,3)"| MAR["👄 MAR<br/>+ EMA Filter"]
    EAR -->|"ear_avg"| CAL{"Calibrated?"}
    CAL -->|"No"| BUF["📊 Calibrator<br/>buffer → baseline"]
    CAL -->|"Yes"| FSM["⚙️ FSM<br/>State Machine"]
    MAR -->|"mar"| FSM
    FSM -->|"MICROSLEEP"| ALERT["🔊 Alarm<br/>Continuous Loop"]
    FSM -->|"state"| HUD["🖥️ HUD<br/>Visual Overlay"]
    BUF -->|"threshold"| FSM
```

### Finite State Machine

```mermaid
stateDiagram-v2
    [*] --> AWAKE

    AWAKE --> DROWSY : EAR < threshold
    DROWSY --> MICROSLEEP : frames ≥ 20
    DROWSY --> AWAKE : EAR ≥ threshold
    MICROSLEEP --> AWAKE : EAR ≥ threshold

    AWAKE --> AWAKE : EAR ≥ threshold

    state MICROSLEEP {
        [*] --> AlarmPlaying
        AlarmPlaying --> AlarmPlaying : Continuous loop
    }

    note right of DROWSY
        Consecutive frame
        counter started
    end note

    note right of MICROSLEEP
        🔊 SND_LOOP alarm
        Only stops when eyes open
    end note
```

---

## 🧮 Mathematical Foundation

### Eye Aspect Ratio (EAR)

Based on Soukupová & Čech (2016) — "*Real-Time Eye Blink Detection using Facial Landmarks*":

$$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$

Where $p_1 \ldots p_6$ are the eyelid landmarks from MediaPipe Face Mesh:

| Point | Left Eye | Right Eye | Location |
|:-----:|:--------:|:---------:|----------|
| $p_1$ | 33 | 263 | Outer corner |
| $p_2$ | 160 | 387 | Upper eyelid (medial) |
| $p_3$ | 158 | 385 | Upper eyelid (lateral) |
| $p_4$ | 133 | 362 | Inner corner |
| $p_5$ | 153 | 380 | Lower eyelid (lateral) |
| $p_6$ | 144 | 373 | Lower eyelid (medial) |

**Behavior:**
- 👁️ Eye open: EAR ≈ 0.25 – 0.35
- 😑 Eye closed: EAR < 0.20
- 🔴 Microsleep: EAR < threshold for ≥ 20 consecutive frames (~0.67s at 30fps)

### Mouth Aspect Ratio (MAR)

$$\text{MAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$

| Point | Index | Location |
|:-----:|:-----:|----------|
| $p_1$ | 61 | Left corner |
| $p_2$ | 13 | Upper lip (center) |
| $p_3$ | 312 | Upper lip (right) |
| $p_4$ | 291 | Right corner |
| $p_5$ | 317 | Lower lip (right) |
| $p_6$ | 14 | Lower lip (center) |

**Behavior:**
- 😐 Mouth closed: MAR ≈ 0.1 – 0.3
- 🥱 Yawning: MAR > 0.75 for ≥ 15 consecutive frames

### Exponential Moving Average (EMA)

Smooths stochastic micro-oscillations from MediaPipe before feeding the FSM:

$$S_t = \alpha \cdot X_t + (1 - \alpha) \cdot S_{t-1}$$

| Parameter | Value | Effect |
|-----------|-------|--------|
| $\alpha$ | 0.3 | Smoothing factor |
| $\tau$ | ~93ms (at 30fps) | Time constant |
| Step response | ~3 frames | 63% of change |

### Dynamic Calibration

The EAR threshold is personalized for each user:

$$\text{threshold}_{\text{EAR}} = \overline{\text{EAR}}_{\text{baseline}} \times 0.80$$

The baseline is computed from the first 30 valid frames with outlier rejection (EAR outside [0.10, 0.50] is discarded).

---

## 🚀 Installation

### Prerequisites

- Python 3.10 to 3.12 (Note: Versions 3.13+ are not natively supported by MediaPipe)
- USB or built-in webcam
- Windows 10/11 (for `winsound` alerts) or Linux/macOS (terminal bell fallback)

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/SleepGuardian.git
cd SleepGuardian

# 2. (Recommended) Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python main.py
```

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `opencv-python` | ≥ 4.8.0 | Video capture and matrix manipulation |
| `mediapipe` | ≥ 0.10.0 | 478-point facial landmark extraction |
| `numpy` | ≥ 1.24.0 | Vectorized operations and Euclidean distance |

---

## 💻 Usage

### Basic Execution

```bash
python main.py
```

### Operational Phases

1. **Calibration** (first ~1-2 seconds)
   - Semi-transparent overlay with progress bar
   - Keep your eyes open naturally
   - The system computes your personal EAR baseline

2. **Monitoring** (continuous)
   - HUD displays EAR, MAR, state, FPS, yawn count
   - Eye and mouth contours drawn on the frame
   - Color-coded state indicator (green/yellow/red)

3. **Alert** (when microsleep is detected)
   - Pulsating red border around the entire frame
   - Centered "ALERT: MICROSLEEP!" warning text
   - Continuous audio alarm (2500Hz staccato pattern)
   - **The alarm ONLY STOPS when the driver opens their eyes**

### Controls

| Key | Action |
|-----|--------|
| `q` | Quit the program |

---

## ⚙️ Configuration

All parameters are centralized in [`config.py`](config.py):

### Thresholds

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EAR_THRESHOLD_DEFAULT` | `0.20` | Fallback if calibration fails |
| `EAR_CONSEC_FRAMES` | `20` | Consecutive frames to confirm MICROSLEEP |
| `EAR_BASELINE_MULTIPLIER` | `0.80` | Multiplier over baseline for dynamic threshold |
| `MAR_THRESHOLD` | `0.75` | Threshold for yawn detection |
| `MAR_CONSEC_FRAMES` | `15` | Consecutive frames to confirm yawn |

### Calibration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CALIBRATION_FRAMES` | `30` | Frames to compute baseline |
| `CALIBRATION_EAR_MIN` | `0.10` | Minimum accepted EAR (outlier rejection) |
| `CALIBRATION_EAR_MAX` | `0.50` | Maximum accepted EAR (outlier rejection) |

### EMA Filter

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EMA_ALPHA` | `0.30` | Smoothing factor (↑ = less smooth, ↓ = smoother) |

### Camera & Performance

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CAMERA_INDEX` | `0` | Camera device index |
| `FRAME_WIDTH` | `640` | Frame width in pixels |
| `FRAME_HEIGHT` | `480` | Frame height in pixels |
| `HUD_FRAME_SKIP` | `2` | Draw contours every N frames |

### Fault Tolerance

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAX_NO_FACE_FRAMES` | `10` | Frames without face before resetting to AWAKE |
| `CAMERA_RECONNECT_DELAY` | `0.5s` | Camera reconnection delay |

---

## 📁 Project Structure

```
SleepGuardian/
│
├── 📄 config.py                  # Constants, landmarks, and parameters
├── 📄 main.py                    # Entry point — main loop
├── 📄 requirements.txt           # Python dependencies
├── 📄 README.md                  # This file
│
├── 📁 assets/
│   └── 🔊 alert.wav              # Alert sound (2500Hz staccato)
│
├── 📁 detector/                   # Acquisition and biometric metrics
│   ├── __init__.py
│   ├── 📄 face_mesh.py           # MediaPipe wrapper → (478,3) array
│   ├── 📄 ear.py                 # Vectorized EAR + EMA filter
│   └── 📄 mar.py                 # Vectorized MAR + EMA filter
│
├── 📁 engine/                     # Business logic
│   ├── __init__.py
│   ├── 📄 calibration.py         # Dynamic threshold calibration
│   ├── 📄 state_machine.py       # FSM: AWAKE → DROWSY → MICROSLEEP
│   └── 📄 alert.py               # Continuous alarm (winsound SND_LOOP)
│
└── 📁 utils/                      # Visual interface
    ├── __init__.py
    └── 📄 drawing.py             # HUD overlay with throttling
```

---

## 🔧 How It Works (Per-Frame Pipeline)

```
┌─────────────────────────────────────────────────────────────────┐
│                         MAIN LOOP                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. cv2.VideoCapture.read()          ← Capture BGR frame       │
│  2. cv2.flip(frame, 1)              ← Mirror for feedback      │
│  3. FaceMeshDetector.process()      ← 478 landmarks (x,y,z)   │
│  4. EARCalculator.compute()         ← EMA-filtered EAR        │
│  5. MARCalculator.compute()         ← EMA-filtered MAR        │
│  6. DynamicCalibrator.feed()        ← Baseline (30 frames)    │
│  7. FatigueStateMachine.update()    ← AWAKE/DROWSY/MICROSLEEP │
│  8. AlertSystem.trigger/stop()      ← SND_LOOP alarm          │
│  9. draw_hud() / draw_calibration() ← Visual overlay          │
│ 10. cv2.imshow()                    ← Display                  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🐛 Edge Cases & Failure Vectors

| Scenario | Impact | Mitigation |
|----------|--------|------------|
| Partial occlusion (hand, sunglasses) | Distorted landmarks | Maintains last valid state for 10 frames |
| Insufficient lighting | Detection failure | `min_detection_confidence = 0.5` + EMA |
| Anatomical variation | False positives | Dynamic calibration (personal baseline) |
| Camera disconnected | Crash | Automatic reconnection with delay |
| Multiple faces | Incorrect processing | `max_num_faces = 1` |
| Head pose rotation | Skewed EAR/MAR | 3D coordinates from Face Mesh |

---

## 🗺️ Roadmap

- [ ] Head pose estimation for attention tracking
- [ ] Web dashboard with session history
- [ ] Android port (ARM + front camera)
- [ ] OBD-II integration (vehicle telemetry)
- [ ] ML model for multimodal fatigue classification

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the project
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'feat: add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [MediaPipe](https://mediapipe.dev/) — Google, for the face mesh library
- [Soukupová & Čech (2016)](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf) — For the EAR formulation
- [OpenCV](https://opencv.org/) — For the computer vision infrastructure
- [NumPy](https://numpy.org/) — For vectorized computation

---

<div align="center">

**Built with ☕ and computer vision**

*If this project helped you, consider giving it a ⭐*

</div>
