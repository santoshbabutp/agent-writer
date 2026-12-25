"""MediaPipe real-time hand tracking wrapper.

Automatically supports BOTH:
1. Classic `mp.solutions.hands` API (MediaPipe 0.10.x legacy)
2. Modern `mp.tasks.vision.HandLandmarker` API (MediaPipe 0.10.30+ / 1.x)
"""

from __future__ import annotations

import logging
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import (
    HAND_LANDMARKER_TASK_PATH,
    MP_LOW_LIGHT_THRESHOLD,
    MP_MAX_NUM_HANDS,
    MP_MIN_DETECTION_CONFIDENCE,
    MP_MIN_PRESENCE_CONFIDENCE,
    MP_MIN_TRACKING_CONFIDENCE,
)

logger = logging.getLogger(__name__)

# Official Google MediaPipe Hand Landmarker model URL (used only if modern Tasks API is installed)
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Standard 21-point hand skeleton connections
HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky & palm base
]


def ensure_hand_landmarker_model(path: Path = HAND_LANDMARKER_TASK_PATH) -> Path | None:
    """Download the official MediaPipe hand_landmarker.task file if missing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 100_000:
        return path
    try:
        logger.info("Downloading MediaPipe hand_landmarker.task to %s ...", path)
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(path))
        return path
    except Exception as exc:
        logger.error("Failed to download hand_landmarker.task: %s", exc)
        return None


class HandTracker:
    """Real-time single-hand landmark tracker built on MediaPipe."""

    def __init__(
        self,
        max_num_hands: int = MP_MAX_NUM_HANDS,
        min_detection_confidence: float = MP_MIN_DETECTION_CONFIDENCE,
        min_presence_confidence: float = MP_MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = MP_MIN_TRACKING_CONFIDENCE,
    ) -> None:
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_presence_confidence = min_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self._api_mode: str | None = None  # "solutions" or "tasks"
        self._detector: Any = None
        self._last_timestamp_ms: int = 0
        self.last_brightness: float = 128.0
        self.low_light: bool = False
        self.error: str | None = None

        self._init_mediapipe()

    @property
    def is_available(self) -> bool:
        return self._detector is not None

    def _init_mediapipe(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            self.error = f"MediaPipe is not installed: {exc}. Run: pip install mediapipe"
            logger.error(self.error)
            return

        # 1) Try classic mp.solutions.hands
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            try:
                self._detector = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=self.max_num_hands,
                    min_detection_confidence=self.min_detection_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
                self._api_mode = "solutions"
                logger.info("HandTracker initialized using MediaPipe solutions.hands API.")
                return
            except Exception as exc:
                logger.warning("solutions.hands init failed (%s); trying tasks API.", exc)

        # 2) Use modern MediaPipe Tasks HandLandmarker API
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            model_path = ensure_hand_landmarker_model()
            if model_path is None:
                self.error = (
                    "Could not locate or download models/hand_landmarker.task "
                    "required by MediaPipe Tasks API."
                )
                return

            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=self.max_num_hands,
                min_hand_detection_confidence=self.min_detection_confidence,
                min_hand_presence_confidence=self.min_presence_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._detector = mp_vision.HandLandmarker.create_from_options(options)
            self._api_mode = "tasks"
            self._mp = mp
            logger.info("HandTracker initialized using MediaPipe Tasks HandLandmarker API.")
        except Exception as exc:
            self.error = f"Failed to initialize MediaPipe HandLandmarker: {exc}"
            logger.error(self.error)

    def detect(
        self, frame_bgr: np.ndarray
    ) -> list[tuple[float, float, float]] | None:
        """Detect the primary hand in a BGR frame.

        Applies lightweight automatic brightness lift for dim indoor webcams
        without modifying the caller's display frame.

        Returns:
            List of 21 normalized (x, y, z) landmarks, or None if no hand detected.
        """
        if not self.is_available:
            return None

        # Fast brightness sample (every 8th pixel) to detect dim rooms cheaply
        mean_luma = float(frame_bgr[::8, ::8].mean())
        self.last_brightness = mean_luma
        self.low_light = mean_luma < MP_LOW_LIGHT_THRESHOLD

        if self.low_light:
            # Gentle linear brightness/contrast boost strictly for detector input
            gain = min(2.2, max(1.25, 95.0 / max(mean_luma, 20.0)))
            work_bgr = cv2.convertScaleAbs(frame_bgr, alpha=gain, beta=14)
        else:
            work_bgr = frame_bgr

        rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)

        if self._api_mode == "solutions":
            results = self._detector.process(rgb)
            if not results.multi_hand_landmarks:
                return None
            hand = results.multi_hand_landmarks[0]
            return [(float(lm.x), float(lm.y), float(lm.z)) for lm in hand.landmark]

        # Tasks API requires strictly monotonically increasing timestamp in milliseconds
        ts_ms = int(time.monotonic() * 1000)
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts_ms

        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        results = self._detector.detect_for_video(mp_image, ts_ms)
        if not results.hand_landmarks:
            return None
        hand = results.hand_landmarks[0]
        return [(float(lm.x), float(lm.y), float(lm.z)) for lm in hand]

    def draw_landmarks(
        self,
        frame_bgr: np.ndarray,
        landmarks: list[tuple[float, float, float]] | None,
        highlight_tip: bool = True,
        tip_color: tuple[int, int, int] = (248, 189, 56),
        is_drawing: bool = False,
        is_erasing: bool = False,
        is_pinching: bool = False,
    ) -> np.ndarray:
        """Render clean, modern hand skeleton and fingertip cursor onto the frame."""
        if not landmarks:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]

        # Draw subtle translucent connections
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame_bgr, pts[start], pts[end], (148, 163, 184), 2, cv2.LINE_AA)

        # Draw joints
        for idx, pt in enumerate(pts):
            if idx in (4, 8, 12, 16, 20):
                color = (248, 250, 252)
                radius = 5
            else:
                color = (100, 116, 139)
                radius = 3
            cv2.circle(frame_bgr, pt, radius, color, -1, cv2.LINE_AA)

        # Highlight index fingertip (landmark 8) with mode-specific ring
        if highlight_tip:
            ix, iy = pts[8]
            if is_erasing:
                ring_color = (113, 113, 251)  # Rose BGR
                cv2.circle(frame_bgr, (ix, iy), 16, ring_color, 2, cv2.LINE_AA)
                cv2.circle(frame_bgr, (ix, iy), 5, ring_color, -1, cv2.LINE_AA)
            elif is_pinching:
                tx, ty = pts[4]
                mx, my = (ix + tx) // 2, (iy + ty) // 2
                cv2.line(frame_bgr, (ix, iy), (tx, ty), (153, 211, 52), 3, cv2.LINE_AA)
                cv2.circle(frame_bgr, (mx, my), 14, (153, 211, 52), 2, cv2.LINE_AA)
                cv2.circle(frame_bgr, (mx, my), 5, (153, 211, 52), -1, cv2.LINE_AA)
            elif is_drawing:
                cv2.circle(frame_bgr, (ix, iy), 12, tip_color, 2, cv2.LINE_AA)
                cv2.circle(frame_bgr, (ix, iy), 6, tip_color, -1, cv2.LINE_AA)
            else:
                cv2.circle(frame_bgr, (ix, iy), 10, (226, 232, 240), 2, cv2.LINE_AA)

        return frame_bgr

    def close(self) -> None:
        if self._detector is not None:
            try:
                self._detector.close()
            except Exception:
                pass
            self._detector = None

