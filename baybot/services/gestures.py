from __future__ import annotations

import threading
from collections.abc import Callable


class GestureController:
    def __init__(self, on_gesture: Callable[[str, float], None]) -> None:
        self.on_gesture = on_gesture
        self.running = False
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        try:
            import cv2  # type: ignore  # noqa: F401
            import mediapipe  # type: ignore  # noqa: F401
        except Exception as exc:
            raise RuntimeError("Install opencv-python and mediapipe to enable gestures.") from exc
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)

    def _loop(self) -> None:
        import cv2  # type: ignore
        import mediapipe as mp  # type: ignore

        hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.65)
        cap = cv2.VideoCapture(0)
        try:
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)
                if not results.multi_hand_landmarks:
                    continue
                gesture = self._classify(results.multi_hand_landmarks[0])
                if gesture:
                    self.on_gesture(gesture, 0.7)
        finally:
            cap.release()
            hands.close()

    def _classify(self, hand_landmarks: object) -> str | None:
        points = hand_landmarks.landmark  # type: ignore[attr-defined]
        tips = [4, 8, 12, 16, 20]
        extended = sum(1 for tip in tips[1:] if points[tip].y < points[tip - 2].y)
        if extended >= 4:
            return "open_palm_up"
        if extended == 0:
            return "closed_fist"
        if extended == 2:
            return "two_fingers_right"
        return None
