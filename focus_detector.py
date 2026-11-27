"""
AI Focus Detector
-----------------
Webcam attention tracker using OpenCV + MediaPipe Face Mesh.

- Facing the screen  -> green bar fills, "FOCUSED"
- Turned away / face lost -> red tint, floating pulsing warning, bar drains

Keys:  C = calibrate (look at your screen normally, then press C)
       Q or ESC = quit

Install:  pip install opencv-python mediapipe numpy
"""

import math
import sys
import time
import cv2
import mediapipe as mp
import numpy as np

CAMERA_INDEX = 0
YAW_LIMIT = 0.14      
PITCH_LIMIT = 0.13      
FILL_RATE = 0.9         
DRAIN_RATE = 1.6        
WARN_BELOW = 0.55      
BEEP = True             

GREEN = (0, 255, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)

try:
    import winsound
except ImportError:
    winsound = None


def face_ratios(lm):
    """Return (yaw_ratio, pitch_ratio) from normalized face landmarks."""
    left, right = lm[234].x, lm[454].x          # cheek edges
    nose = lm[1]
    top, chin = lm[10].y, lm[152].y             # forehead / chin
    yaw = (nose.x - left) / max(right - left, 1e-6)
    pitch = (nose.y - top) / max(chin - top, 1e-6)
    return yaw, pitch


def draw_text_shadow(img, text, org, scale, color, thick=2):
    x, y = org
    cv2.putText(img, text, (x + 3, y + 3), cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)


def draw_warning_triangle(img, cx, cy, size, color):
    pts = np.array([[cx, cy - size], [cx - size, cy + size], [cx + size, cy + size]], np.int32)
    cv2.polylines(img, [pts], True, color, 5, cv2.LINE_AA)
    cv2.line(img, (cx, cy - size // 3), (cx, cy + size // 3), color, 6, cv2.LINE_AA)
    cv2.circle(img, (cx, cy + int(size * 0.62)), 5, color, -1, cv2.LINE_AA)


def draw_bar(img, level, focused):
    h = img.shape[0]
    x1, x2 = 25, 70
    y_top, y_bot = int(h * 0.28), int(h * 0.88)
    color = GREEN if focused else RED
    cv2.rectangle(img, (x1, y_top), (x2, y_bot), WHITE, 2)
    fill_top = int(y_bot - (y_bot - y_top) * level)
    cv2.rectangle(img, (x1 + 2, fill_top), (x2 - 2, y_bot - 2), color, -1)
    pct = f"{int(level * 100)}%"
    draw_text_shadow(img, pct, (x1 - 2, y_bot + 30), 0.7, WHITE, 1)


def floating_warning(img, t):
    """Bobbing, pulsing warning in the middle of the frame."""
    h, w = img.shape[:2]
    bob = int(math.sin(t * 4) * 14)
    pulse = 0.5 + 0.5 * math.sin(t * 8)
    color = (int(40 + 60 * pulse), int(40 + 60 * pulse), 255)

    cx, cy = w // 2, h // 2 + bob
    draw_warning_triangle(img, cx, cy - 70, 38 + int(6 * pulse), color)

    text = "LOOK AT THE SCREEN!"
    scale = 1.1 + 0.08 * pulse
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 3)
    draw_text_shadow(img, text, (cx - tw // 2, cy + 30), scale, color, 3)

    sub = "NOT PAYING ATTENTION"
    (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)
    draw_text_shadow(img, sub, (cx - sw // 2, cy + 70), 0.7, WHITE, 2)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit("Could not open webcam.")

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )

    base_yaw, base_pitch = 0.5, 0.55
    yaw_s = pitch_s = None
    level = 1.0
    tint = 0.0                      # 0 = normal, 1 = full red
    last_t = time.time()
    last_beep = 0.0
    start = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        now = time.time()
        dt, last_t = now - last_t, now

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        looking = False
        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0].landmark
            yaw, pitch = face_ratios(lm)
            # smooth to avoid flicker
            yaw_s = yaw if yaw_s is None else 0.7 * yaw_s + 0.3 * yaw
            pitch_s = pitch if pitch_s is None else 0.7 * pitch_s + 0.3 * pitch
            looking = (abs(yaw_s - base_yaw) < YAW_LIMIT and
                       abs(pitch_s - base_pitch) < PITCH_LIMIT)

            # small dot on the nose, like the original
            h, w = frame.shape[:2]
            cv2.circle(frame, (int(lm[1].x * w), int(lm[1].y * h)), 5, WHITE, -1, cv2.LINE_AA)

        # update attention level
        level += (FILL_RATE if looking else -DRAIN_RATE) * dt
        level = min(1.0, max(0.0, level))
        distracted = level < WARN_BELOW

        # smooth red tint transition
        tint += ((1.0 if distracted else 0.0) - tint) * min(1.0, dt * 8)
        if tint > 0.02:
            red_layer = np.full_like(frame, (0, 0, 255))
            frame = cv2.addWeighted(red_layer, 0.38 * tint, frame, 1 - 0.38 * tint, 0)

        draw_bar(frame, level, not distracted)

        if distracted:
            draw_text_shadow(frame, "NOT PAYING ATTENTION!", (25, 50), 0.95, RED, 2)
            floating_warning(frame, now - start)
            if BEEP and winsound and now - last_beep > 1.2:
                winsound.Beep(900, 120)
                last_beep = now
        else:
            draw_text_shadow(frame, "FOCUSED", (25, 50), 1.1, GREEN, 2)

        draw_text_shadow(frame, "C: calibrate   Q: quit", (25, frame.shape[0] - 15), 0.5, WHITE, 1)
        cv2.imshow("AI Attention Tracker", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("c") and yaw_s is not None:
            base_yaw, base_pitch = yaw_s, pitch_s
            print(f"Calibrated: yaw={base_yaw:.3f} pitch={base_pitch:.3f}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
