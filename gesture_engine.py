import cv2
import mediapipe as mp
import numpy as np
import math
import pyautogui
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = None
running = False
prev_volume = 0


def start_camera():
    global cap, running
    if not running:
        cap = cv2.VideoCapture(0)
        time.sleep(0.6)   # camera warm-up
        running = True


def stop_camera():
    global cap, running
    running = False
    if cap:
        cap.release()
        cap = None


def stop_frame():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (30, 80, 150)
    cv2.putText(frame, "DETECTION STOPPED",
                (110, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 255, 255), 3)
    return frame


def get_frame():
    global prev_volume

    if not running or cap is None:
        return stop_frame(), prev_volume

    ret, frame = cap.read()
    if not ret:
        return stop_frame(), prev_volume

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Blur background
    blurred = cv2.GaussianBlur(frame, (35, 35), 0)
    output = blurred.copy()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        lm = hand.landmark

        xs = [int(p.x * w) for p in lm]
        ys = [int(p.y * h) for p in lm]
        min_x, max_x = max(min(xs)-20, 0), min(max(xs)+20, w)
        min_y, max_y = max(min(ys)-20, 0), min(max(ys)+20, h)

        # Show clear hand only
        output[min_y:max_y, min_x:max_x] = frame[min_y:max_y, min_x:max_x]

        x1, y1 = int(lm[4].x * w), int(lm[4].y * h)
        x2, y2 = int(lm[8].x * w), int(lm[8].y * h)

        dist = math.hypot(x2 - x1, y2 - y1)
        target = int(np.interp(dist, [30, 200], [0, 100]))
        target = max(0, min(100, target))

        smooth = int(prev_volume * 0.7 + target * 0.3)
        diff = smooth - prev_volume

        if abs(diff) >= 2:
            key = "volumeup" if diff > 0 else "volumedown"
            for _ in range(min(3, abs(diff)//5 + 1)):
                pyautogui.press(key)

        prev_volume = smooth

        cv2.circle(output, (x1, y1), 8, (255, 0, 0), -1)
        cv2.circle(output, (x2, y2), 8, (255, 0, 0), -1)
        cv2.line(output, (x1, y1), (x2, y2), (0, 255, 0), 3)

        mp_draw.draw_landmarks(output, hand, mp_hands.HAND_CONNECTIONS)

    cv2.putText(output, f"Volume: {prev_volume}%",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 3)

    return output, prev_volume
