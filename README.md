# Hand Gesture Mouse Control (MediaPipe + OpenCV)

This project implements a **real-time mouse controller using hand gestures**
captured from a webcam. It uses **MediaPipe Holistic** for hand landmark detection
and **PyAutoGUI** to control the system cursor.

The right hand controls cursor movement, while a **pinch gesture
(thumb + index finger)** triggers mouse clicks.

---

## Features

- Real-time hand tracking using MediaPipe Holistic
- Smooth and adjustable cursor movement
- Sensitivity gain control
- Pinch gesture support:
  - Single click
  - Double click
- No drag operation (click-only logic)
- FPS counter and visual feedback
- Supports physical and virtual cameras (e.g. ManyCam)

---

## How It Works

1. Webcam frames are captured using OpenCV  
2. MediaPipe detects right-hand landmarks  
3. Index fingertip coordinates are mapped to screen space  
4. Cursor motion is smoothed using interpolation  
5. Distance between thumb and index finger is used for click detection  

Short pinch → click  
Two quick pinches → double click  

---

## Requirements

- Python 3.8+
- OpenCV
- MediaPipe
- NumPy
- PyAutoGUI

Install dependencies:

```bash
pip install opencv-python mediapipe pyautogui numpy

MIRROR = False        # Mirror camera input
SMOOTHING = 2.0       # Lower = faster cursor movement
MOVE_GAIN = 1.4       # Higher = more sensitive movement
CLICK_DISTANCE = 40   # Pinch threshold (pixels)
CLICK_MAX_DURATION = 0.25
DOUBLE_CLICK_INTERVAL = 0.45

CAMERA_INDEX = 1
