import cv2
import mediapipe as mp
import pyautogui
import time
import math
import numpy as np

# ---------------- General Settings ----------------
pyautogui.FAILSAFE = False
CAMERA_INDEX = 1  # Change this if you want to use ManyCam or another virtual camera

# Global behavior tuning (adjust sensitivity here)
MIRROR = False
SMOOTHING = 2.0        # Lower = faster / more sensitive (e.g. 1.5 .. 3.5)
MOVE_GAIN = 1.4        # >1 increases sensitivity, <1 decreases sensitivity
CLICK_DISTANCE = 40    # Pinch distance threshold (pixels) for click detection
CLICK_MAX_DURATION = 0.25
DOUBLE_CLICK_INTERVAL = 0.45

# --------------- Helper Functions ----------------
def lm_to_pixel(lm, w, h):
    """Convert MediaPipe landmark to pixel coordinates."""
    return int(lm.x * w), int(lm.y * h)

def euclid(a, b):
    """Euclidean distance between two points."""
    return math.hypot(a[0]-b[0], a[1]-b[1])

def list_cameras(max_index=6, timeout=0.5):
    """Scan and preview available camera indices."""
    available = []
    for i in range(max_index + 1):
        cap_test = cv2.VideoCapture(i, cv2.CAP_DSHOW) if hasattr(cv2, 'CAP_DSHOW') else cv2.VideoCapture(i)
        ok, frame = False, None
        if cap_test.isOpened():
            t0 = time.time()
            while time.time() - t0 < timeout:
                ok, frame = cap_test.read()
                if ok:
                    break

        if ok and frame is not None:
            h, w = frame.shape[:2]
            print(f"[+] Camera index {i}: working (frame {w}x{h})")
            available.append(i)

            thumb = cv2.resize(frame, (320, int(320 * h / w)))
            cv2.putText(thumb, f"Index {i}", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            cv2.imshow(f"camera_preview_{i}", thumb)
            cv2.waitKey(300)
            cv2.destroyWindow(f"camera_preview_{i}")

        cap_test.release()

    if not available:
        print("[-] No cameras found in range 0..", max_index)

    return available

# --------------- MediaPipe Setup ----------------
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def open_camera(index):
    """Open camera safely with DirectShow if available."""
    if hasattr(cv2, 'CAP_DSHOW'):
        cap_local = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap_local = cv2.VideoCapture(index)

    if not cap_local.isOpened():
        raise RuntimeError(f"Cannot open camera index {index}")
    return cap_local

cap = None
try:
    cap = open_camera(CAMERA_INDEX)
except Exception as e:
    print("Cannot open chosen camera:", e)
    print("Trying default camera 0...")
    try:
        cap = open_camera(0)
    except Exception as e2:
        print("Failed to open camera 0 too:", e2)
        print("Call list_cameras() to inspect available devices.")
        raise SystemExit(1)

time.sleep(0.2)

screen_w, screen_h = pyautogui.size()
prev_x, prev_y = 0.0, 0.0

# State variables for click / double-click logic
pinch_active_r = False
pinch_start_r = None
last_click_time_r = 0.0

prev_time = time.time()

with mp_holistic.Holistic(
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
) as holistic:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame read failed — stopping")
            break

        if MIRROR:
            frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)

        # FPS calculation
        cur_time = time.time()
        fps = 1.0 / max(1e-6, (cur_time - prev_time))
        prev_time = cur_time

        right_hand = results.right_hand_landmarks

        if right_hand:
            rlm = right_hand.landmark
            ix_px, iy_px = lm_to_pixel(rlm[8], w, h)   # Index fingertip
            tx_px, ty_px = lm_to_pixel(rlm[4], w, h)   # Thumb fingertip

            # Simple visual feedback
            cv2.circle(frame, (ix_px, iy_px), 6, (0, 255, 0), -1)
            cv2.circle(frame, (tx_px, ty_px), 6, (0, 0, 255), -1)
            cv2.line(frame, (tx_px, ty_px), (ix_px, iy_px), (0, 200, 255), 2)

            # Map finger position to screen coordinates
            mapped_x = np.interp(ix_px, (0, w), (0, screen_w))
            mapped_y = np.interp(iy_px, (0, h), (0, screen_h))

            # Apply sensitivity gain relative to screen center
            center_x, center_y = screen_w / 2.0, screen_h / 2.0
            off_x = (mapped_x - center_x) * MOVE_GAIN
            off_y = (mapped_y - center_y) * MOVE_GAIN
            target_x = center_x + off_x
            target_y = center_y + off_y

            # Smooth cursor movement
            curr_x = prev_x + (target_x - prev_x) / SMOOTHING
            curr_y = prev_y + (target_y - prev_y) / SMOOTHING

            try:
                if MIRROR:
                    pyautogui.moveTo(curr_x, curr_y)
                else:
                    pyautogui.moveTo(screen_w - curr_x, curr_y)
            except Exception:
                pass

            prev_x, prev_y = curr_x, curr_y

            # Pinch gesture: click / double-click only (no drag)
            dist_thumb_index_r = math.hypot(ix_px - tx_px, iy_px - ty_px)
            if dist_thumb_index_r < CLICK_DISTANCE:
                if not pinch_active_r:
                    pinch_active_r = True
                    pinch_start_r = time.time()
            else:
                if pinch_active_r:
                    pinch_active_r = False
                    duration_r = time.time() - (pinch_start_r or time.time())
                    pinch_start_r = None

                    if duration_r <= CLICK_MAX_DURATION:
                        now = time.time()
                        if now - last_click_time_r <= DOUBLE_CLICK_INTERVAL:
                            try:
                                pyautogui.doubleClick()
                            except Exception:
                                pass
                            last_click_time_r = 0.0
                            cv2.putText(frame, "DoubleClick(R)", (10, 200),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        else:
                            try:
                                pyautogui.click()
                            except Exception:
                                pass
                            last_click_time_r = now
                            cv2.putText(frame, "Click(R)", (10, 200),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            mp_drawing.draw_landmarks(frame, right_hand, mp_holistic.HAND_CONNECTIONS)

        # Simple HUD
        cv2.putText(frame, f"FPS:{int(fps)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.putText(frame, f"SMOOTH:{SMOOTHING} GAIN:{MOVE_GAIN}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        cv2.putText(frame,
                    "Right hand: move + pinch -> click/double-click (no drag)",
                    (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("Simple Mouse Control (ESC to exit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

cap.release()
cv2.destroyAllWindows()
