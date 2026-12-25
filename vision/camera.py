"""Threaded webcam capture and real-time vision pipeline coordinator."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Iterator

import cv2
import numpy as np

from config import (
    AUTO_PREDICT_DELAY_SECONDS,
    CAMERA_FPS,
    CAMERA_INDEX,
    FIST_CLEAR_HOLD_SECONDS,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    JPEG_QUALITY,
    MIN_CANVAS_INK_PIXELS,
    MOUSE_ACTIVE_MARGIN,
)
from vision.air_drawing import AirCanvas
from vision.air_mouse import AirMouseController
from vision.gestures import Gesture, GestureStabilizer, INDEX_TIP, classify_gesture
from vision.hand_tracking import HandTracker

logger = logging.getLogger(__name__)


class CameraPipeline:
    """Runs webcam capture + MediaPipe tracking in a background thread.

    Prevents Flask request threads from blocking on camera I/O and cleanly separates
    Air Writing mode from Air Mouse mode so they never interfere with each other.
    """

    def __init__(
        self,
        canvas: AirCanvas,
        air_mouse: AirMouseController,
        camera_index: int = CAMERA_INDEX,
    ) -> None:
        self.canvas = canvas
        self.air_mouse = air_mouse
        self.camera_index = camera_index

        self.tracker = HandTracker()
        self.stabilizer = GestureStabilizer()

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()

        # Mode: "air_write" or "air_mouse"
        self._mode: str = "air_write"
        self._camera_running: bool = False
        self._camera_error: str | None = None
        self._fps: float = 0.0
        self._hand_detected: bool = False
        self._current_gesture: Gesture = Gesture.NONE
        self._raw_gesture: Gesture = Gesture.NONE
        self._finger_states: dict[str, bool] = {}
        self._fist_hold_progress: float = 0.0
        self._fist_start_time: float | None = None
        self._fist_cleared: bool = False
        self._overlay_drawing: bool = True
        self._clear_event_count: int = 0
        self._air_ink_pending: bool = False
        self._pause_start_time: float | None = None
        self._auto_predict_progress: float = 0.0
        self._auto_predict_seq: int = 0
        self._latest_jpeg: bytes = self._make_placeholder_jpeg("Camera Off", "Click Start Camera to begin")

    # ------------------------------------------------------------------
    # Placeholder frame generator (graceful error/idle display)
    # ------------------------------------------------------------------
    def _make_placeholder_jpeg(self, title: str, subtitle: str) -> bytes:
        img = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), (245, 242, 238), dtype=np.uint8)
        # Subtle grid lines matching the light whiteboard UI
        for x in range(0, FRAME_WIDTH, 40):
            cv2.line(img, (x, 0), (x, FRAME_HEIGHT), (233, 229, 224), 1)
        for y in range(0, FRAME_HEIGHT, 40):
            cv2.line(img, (0, y), (FRAME_WIDTH, y), (233, 229, 224), 1)

        # Clean camera icon circle
        cv2.circle(img, (FRAME_WIDTH // 2, FRAME_HEIGHT // 2 - 42), 28, (203, 130, 50), 2, cv2.LINE_AA)
        cv2.circle(img, (FRAME_WIDTH // 2, FRAME_HEIGHT // 2 - 42), 8, (203, 130, 50), -1, cv2.LINE_AA)

        t_size = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)[0]
        cv2.putText(
            img,
            title,
            ((FRAME_WIDTH - t_size[0]) // 2, FRAME_HEIGHT // 2 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (51, 41, 30),
            2,
            cv2.LINE_AA,
        )
        s_size = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0]
        cv2.putText(
            img,
            subtitle,
            ((FRAME_WIDTH - s_size[0]) // 2, FRAME_HEIGHT // 2 + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (115, 102, 90),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        return buf.tobytes() if ok else b""

    # ------------------------------------------------------------------
    # Camera lifecycle
    # ------------------------------------------------------------------
    def start(self) -> dict[str, Any]:
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return self._status_locked()
            self._stop_event.clear()
            self._camera_error = None
            self._thread = threading.Thread(target=self._run_loop, name="AgentWriterCamera", daemon=True)
            self._thread.start()
        # Give thread brief moment to open camera so UI receives accurate initial error if any
        time.sleep(0.35)
        return self.get_status()

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        self.canvas.end_air_stroke()
        self.air_mouse.emergency_stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._state_lock:
            self._camera_running = False
            self._hand_detected = False
            self._current_gesture = Gesture.NONE
            self._raw_gesture = Gesture.NONE
            self._fps = 0.0
            self._fist_hold_progress = 0.0
            self._fist_start_time = None
        with self._frame_lock:
            self._latest_jpeg = self._make_placeholder_jpeg("Camera Paused", "Click Start Camera to resume")
            self._frame_event.set()
        return self.get_status()

    def set_mode(self, mode: str) -> dict[str, Any]:
        if mode not in ("air_write", "air_mouse"):
            raise ValueError("Mode must be 'air_write' or 'air_mouse'.")
        with self._state_lock:
            if self._mode != mode:
                # Ensure complete isolation between modes
                self.canvas.end_air_stroke()
                self.air_mouse.set_enabled(False)
                self.stabilizer.reset()
                self._fist_start_time = None
                self._fist_hold_progress = 0.0
                self._fist_cleared = False
                self._mode = mode
            return self._status_locked()

    def set_overlay_drawing(self, enabled: bool) -> bool:
        with self._state_lock:
            self._overlay_drawing = bool(enabled)
            return self._overlay_drawing

    def notify_canvas_cleared(self) -> None:
        """Reset pending auto-predict state when canvas is cleared externally."""
        with self._state_lock:
            self._air_ink_pending = False
            self._pause_start_time = None
            self._auto_predict_progress = 0.0

    def _status_locked(self) -> dict[str, Any]:
        return {
            "running": self._camera_running,
            "error": self._camera_error,
            "mediapipe_available": self.tracker.is_available,
            "mediapipe_error": self.tracker.error,
            "mode": self._mode,
            "fps": round(self._fps, 1),
            "hand_detected": self._hand_detected,
            "low_light": self.tracker.low_light,
            "gesture": self._current_gesture.value,
            "raw_gesture": self._raw_gesture.value,
            "fingers": dict(self._finger_states),
            "fist_hold_progress": round(self._fist_hold_progress, 2),
            "auto_predict_progress": round(self._auto_predict_progress, 2),
            "auto_predict_seq": self._auto_predict_seq,
            "clear_event_count": self._clear_event_count,
            "overlay_drawing": self._overlay_drawing,
        }

    def get_status(self) -> dict[str, Any]:
        with self._state_lock:
            return self._status_locked()

    def get_latest_jpeg(self) -> bytes:
        with self._frame_lock:
            return self._latest_jpeg

    def mjpeg_stream(self) -> Iterator[bytes]:
        """Yield multipart JPEG frames for Flask Streaming Response."""
        # Send the current frame immediately (so the placeholder renders instantly)
        initial = self.get_latest_jpeg()
        if initial:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + initial + b"\r\n"
            )
        while True:
            self._frame_event.wait(timeout=0.5)
            self._frame_event.clear()
            frame_bytes = self.get_latest_jpeg()
            if frame_bytes:
                try:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                    )
                except GeneratorExit:
                    break

    # ------------------------------------------------------------------
    # Main vision thread loop
    # ------------------------------------------------------------------
    def _open_camera(self) -> cv2.VideoCapture | None:
        """Open webcam using Windows-friendly DirectShow backend first, then fallback."""
        for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            cap = cv2.VideoCapture(self.camera_index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
                cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            cap.release()
        return None

    def _draw_hud(
        self,
        frame: np.ndarray,
        mode: str,
        gesture: Gesture,
        fingers: dict[str, bool],
        fist_progress: float,
        auto_predict_progress: float,
        fps: float,
    ) -> None:
        h, w = frame.shape[:2]

        # In Air Mouse mode, draw the active coordinate-mapping box so users know where corners map
        if mode == "air_mouse":
            m = self.air_mouse.margin
            x1, y1 = int(w * m), int(h * m)
            x2, y2 = int(w * (1.0 - m)), int(h * (1.0 - m))
            box_color = (52, 211, 153) if self.air_mouse.enabled and not self.air_mouse.paused else (100, 116, 139)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)
            cv2.putText(
                frame,
                "ACTIVE SCREEN ZONE",
                (x1 + 8, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                box_color,
                1,
                cv2.LINE_AA,
            )

        # Compact translucent top badge for gesture + FPS
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (235, 42), (15, 23, 42), -1)
        if fingers:
            cv2.rectangle(overlay, (10, 46), (175, 70), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        label_map = {
            Gesture.NONE: "No Hand",
            Gesture.INDEX_UP: "DRAW" if mode == "air_write" else "CURSOR MOVE",
            Gesture.TWO_FINGERS: "ERASE" if mode == "air_write" else "RIGHT CLICK",
            Gesture.OPEN_PALM: "PAUSED",
            Gesture.FIST: "HOLD TO CLEAR" if mode == "air_write" else "TOGGLE",
            Gesture.PINCH: "PINCH / CLICK",
            Gesture.UNKNOWN: "DETECTING",
        }
        badge_text = f"{label_map.get(gesture, 'IDLE')}  |  {fps:.0f} FPS"
        dot_color = (
            (56, 189, 248) if gesture == Gesture.INDEX_UP
            else (113, 113, 251) if gesture == Gesture.TWO_FINGERS
            else (153, 211, 52) if gesture == Gesture.PINCH
            else (36, 191, 251) if gesture == Gesture.FIST
            else (148, 163, 184)
        )
        cv2.circle(frame, (24, 26), 5, dot_color, -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            badge_text,
            (38, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

        # Live finger indicator strip (T I M R P) for instant visual feedback
        if fingers:
            for idx, (short, key) in enumerate(
                (("T", "thumb"), ("I", "index"), ("M", "middle"), ("R", "ring"), ("P", "pinky"))
            ):
                active = bool(fingers.get(key, False))
                fx = 22 + idx * 30
                color = (248, 189, 56) if active else (71, 85, 105)
                cv2.circle(frame, (fx, 58), 9, color, -1 if active else 1, cv2.LINE_AA)
                cv2.putText(
                    frame,
                    short,
                    (fx - 4, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.34,
                    (15, 23, 42) if active else (148, 163, 184),
                    1,
                    cv2.LINE_AA,
                )

        # Low-light hint pill (top right)
        if self.tracker.low_light:
            cv2.rectangle(frame, (w - 132, 10), (w - 10, 36), (30, 41, 59), -1)
            cv2.putText(
                frame,
                "LOW LIGHT BOOST",
                (w - 124, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (36, 191, 251),
                1,
                cv2.LINE_AA,
            )

        # Fist hold progress bar (accidental clear protection)
        if mode == "air_write" and fist_progress > 0.02:
            bar_w = int(w * 0.44)
            bx1 = (w - bar_w) // 2
            by1 = h - 38
            cv2.rectangle(frame, (bx1, by1), (bx1 + bar_w, by1 + 12), (30, 41, 59), -1)
            fill_w = int(bar_w * min(1.0, fist_progress))
            cv2.rectangle(frame, (bx1, by1), (bx1 + fill_w, by1 + 12), (113, 113, 251), -1)
            cv2.rectangle(frame, (bx1, by1), (bx1 + bar_w, by1 + 12), (226, 232, 240), 1)
            cv2.putText(
                frame,
                "Hold Fist to Clear Canvas",
                (bx1 + 18, by1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (248, 250, 252),
                1,
                cv2.LINE_AA,
            )
        elif mode == "air_write" and auto_predict_progress > 0.08:
            bar_w = int(w * 0.44)
            bx1 = (w - bar_w) // 2
            by1 = h - 38
            cv2.rectangle(frame, (bx1, by1), (bx1 + bar_w, by1 + 10), (30, 41, 59), -1)
            fill_w = int(bar_w * min(1.0, auto_predict_progress))
            cv2.rectangle(frame, (bx1, by1), (bx1 + fill_w, by1 + 10), (248, 189, 56), -1)
            cv2.rectangle(frame, (bx1, by1), (bx1 + bar_w, by1 + 10), (226, 232, 240), 1)
            cv2.putText(
                frame,
                "Auto-Recognizing…",
                (bx1 + 42, by1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (248, 250, 252),
                1,
                cv2.LINE_AA,
            )

    def _run_loop(self) -> None:
        cap = self._open_camera()
        if cap is None:
            msg = "Unable to open webcam. Check permissions or close other camera apps."
            logger.error(msg)
            with self._state_lock:
                self._camera_running = False
                self._camera_error = msg
            with self._frame_lock:
                self._latest_jpeg = self._make_placeholder_jpeg("Camera Unavailable", msg)
                self._frame_event.set()
            return

        with self._state_lock:
            self._camera_running = True
            self._camera_error = None

        prev_time = time.monotonic()
        fps_smooth = 0.0

        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    with self._state_lock:
                        self._camera_error = "Lost frame from webcam."
                    time.sleep(0.05)
                    continue

                # Mirror frame horizontally for intuitive natural writing & cursor control
                frame = cv2.flip(frame, 1)
                if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

                now_mono = time.monotonic()
                dt = max(now_mono - prev_time, 1e-4)
                prev_time = now_mono
                fps_smooth = 0.88 * fps_smooth + 0.12 * (1.0 / dt)

                with self._state_lock:
                    mode = self._mode
                    overlay_enabled = self._overlay_drawing

                # Hand landmark detection
                landmarks = self.tracker.detect(frame)
                currently_pinching = self.air_mouse.is_pinching() if mode == "air_mouse" else False
                raw_gesture, fingers, _ = classify_gesture(
                    landmarks, mode=mode, currently_pinching=currently_pinching
                )

                # In Air Mouse mode, pinch responds immediately without stabilizer lag
                if mode == "air_mouse" and raw_gesture == Gesture.PINCH:
                    stable_gesture = Gesture.PINCH
                    self.stabilizer.update(raw_gesture)
                else:
                    stable_gesture = self.stabilizer.update(raw_gesture)

                fist_progress = 0.0
                auto_predict_progress = 0.0
                if mode == "air_write":
                    # Handle Air Writing gestures
                    if landmarks and stable_gesture == Gesture.INDEX_UP:
                        self._fist_start_time = None
                        self._fist_cleared = False
                        self._pause_start_time = None
                        self._air_ink_pending = True
                        ix, iy = landmarks[INDEX_TIP][0], landmarks[INDEX_TIP][1]
                        self.canvas.add_air_point(ix, iy, is_eraser=False)
                    elif landmarks and stable_gesture == Gesture.TWO_FINGERS:
                        self._fist_start_time = None
                        self._fist_cleared = False
                        self._pause_start_time = None
                        ix, iy = landmarks[INDEX_TIP][0], landmarks[INDEX_TIP][1]
                        self.canvas.add_air_point(ix, iy, is_eraser=True)
                    elif landmarks and stable_gesture == Gesture.FIST:
                        self.canvas.end_air_stroke()
                        self._pause_start_time = None
                        now_wall = time.time()
                        if self._fist_start_time is None:
                            self._fist_start_time = now_wall
                            self._fist_cleared = False
                        held = now_wall - self._fist_start_time
                        fist_progress = min(1.0, held / FIST_CLEAR_HOLD_SECONDS)
                        if held >= FIST_CLEAR_HOLD_SECONDS and not self._fist_cleared:
                            self.canvas.clear()
                            self._fist_cleared = True
                            self._air_ink_pending = False
                            with self._state_lock:
                                self._clear_event_count += 1
                    else:
                        # Open palm, hand lowered, or unknown -> cleanly break stroke
                        self.canvas.end_air_stroke()
                        self._fist_start_time = None
                        self._fist_cleared = False

                        # Auto-predict after a short pause once air-writing ink is present
                        if self._air_ink_pending and self.canvas.has_ink(MIN_CANVAS_INK_PIXELS):
                            now_wall = time.time()
                            if self._pause_start_time is None:
                                self._pause_start_time = now_wall
                            paused_for = now_wall - self._pause_start_time
                            auto_predict_progress = min(1.0, paused_for / AUTO_PREDICT_DELAY_SECONDS)
                            if paused_for >= AUTO_PREDICT_DELAY_SECONDS:
                                self._air_ink_pending = False
                                self._pause_start_time = None
                                auto_predict_progress = 0.0
                                with self._state_lock:
                                    self._auto_predict_seq += 1
                        else:
                            self._pause_start_time = None

                    if overlay_enabled:
                        frame = self.canvas.overlay_on_frame(frame, alpha=0.72)
                else:
                    # Air Mouse mode: never draw on canvas
                    self.canvas.end_air_stroke()
                    self._pause_start_time = None
                    self._air_ink_pending = False
                    self.air_mouse.process_frame(landmarks, stable_gesture)

                # Draw landmarks & HUD
                tip_hex = self.canvas.brush_color.lstrip("#")
                try:
                    tip_bgr = (int(tip_hex[4:6], 16), int(tip_hex[2:4], 16), int(tip_hex[0:2], 16))
                except Exception:
                    tip_bgr = (248, 189, 56)

                self.tracker.draw_landmarks(
                    frame,
                    landmarks,
                    highlight_tip=True,
                    tip_color=tip_bgr,
                    is_drawing=(mode == "air_write" and stable_gesture == Gesture.INDEX_UP),
                    is_erasing=(mode == "air_write" and stable_gesture == Gesture.TWO_FINGERS),
                    is_pinching=(mode == "air_mouse" and stable_gesture == Gesture.PINCH),
                )
                self._draw_hud(
                    frame,
                    mode,
                    stable_gesture,
                    fingers,
                    fist_progress,
                    auto_predict_progress,
                    fps_smooth,
                )

                # Encode JPEG for MJPEG stream
                ok_enc, buf = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
                )
                if ok_enc:
                    with self._frame_lock:
                        self._latest_jpeg = buf.tobytes()
                        self._frame_event.set()

                with self._state_lock:
                    self._fps = fps_smooth
                    self._hand_detected = landmarks is not None
                    self._current_gesture = stable_gesture
                    self._raw_gesture = raw_gesture
                    self._finger_states = fingers
                    self._fist_hold_progress = fist_progress
                    self._auto_predict_progress = auto_predict_progress
        finally:
            self.canvas.end_air_stroke()
            self.air_mouse.emergency_stop()
            cap.release()
            with self._state_lock:
                self._camera_running = False

