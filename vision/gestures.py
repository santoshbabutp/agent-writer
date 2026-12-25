"""Gesture classification and temporal stabilization from MediaPipe hand landmarks."""

from __future__ import annotations

import math
from collections import Counter, deque
from enum import Enum
from typing import Sequence

from config import (
    GESTURE_HISTORY_SIZE,
    GESTURE_MIN_CONSENSUS,
    GESTURE_NONE_GRACE_FRAMES,
    MOUSE_PINCH_RELEASE_THRESHOLD,
    MOUSE_PINCH_THRESHOLD,
)


class Gesture(str, Enum):
    """Supported hand gestures for both Air Writing and Air Mouse modes."""

    NONE = "none"
    INDEX_UP = "draw"         # Only index finger raised -> draw / move cursor
    TWO_FINGERS = "erase"     # Index + middle raised -> erase / right click
    OPEN_PALM = "pause"       # 4 or 5 fingers raised -> pause
    FIST = "fist"             # All fingers folded -> clear (hold) / toggle air mouse
    PINCH = "pinch"           # Thumb tip close to index tip -> click / drag (Air Mouse)
    UNKNOWN = "unknown"


# MediaPipe 21-landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _cos_angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Cosine of angle at joint b between vectors (b->a) and (b->c); -1 is straight, +1 is folded."""
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return (v1x * v2x + v1y * v2y) / (n1 * n2)


def detect_finger_states(landmarks: Sequence[tuple[float, float, float]]) -> dict[str, bool]:
    """Determine which fingers are extended using distance ratios + joint straightness.

    Combines rotation-invariant wrist-distance ratios with PIP joint angle so fingers
    stay reliably detected even when tilted, slightly curved, or foreshortened toward
    a laptop webcam (both left/right hands, mirrored feed).
    """
    wrist = landmarks[WRIST]
    palm_scale = max(_distance(wrist, landmarks[MIDDLE_MCP]), 1e-4)

    def _is_extended(tip_idx: int, dip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
        tip = landmarks[tip_idx]
        dip = landmarks[dip_idx]
        pip = landmarks[pip_idx]
        mcp = landmarks[mcp_idx]

        tip_dist = _distance(wrist, tip)
        dip_dist = _distance(wrist, dip)
        pip_dist = _distance(wrist, pip)
        mcp_dist = _distance(wrist, mcp)

        # Standard rotation-invariant ratio (slightly relaxed for angled webcams)
        ratio_ok = (tip_dist > pip_dist * 1.07) and (tip_dist > mcp_dist * 1.18)
        # Straightness check at PIP joint (cos <= -0.55 means joint angle >= ~123 deg)
        # Helps foreshortened fingers pointing slightly toward the camera stay "open"
        pip_cos = _cos_angle(mcp, pip, tip)
        straight_ok = (pip_cos <= -0.55) and (tip_dist > dip_dist * 0.96) and (tip_dist > mcp_dist * 1.08)
        # Prevent curled knuckles from passing either check
        not_curled = tip_dist > pip_dist * 1.02
        return (ratio_ok or straight_ok) and not_curled

    # Thumb extension: tip is significantly farther from pinky MCP than thumb IP/MCP
    thumb_tip_to_pinky = _distance(landmarks[THUMB_TIP], landmarks[PINKY_MCP])
    thumb_ip_to_pinky = _distance(landmarks[THUMB_IP], landmarks[PINKY_MCP])
    thumb_to_index_mcp = _distance(landmarks[THUMB_TIP], landmarks[INDEX_MCP])
    thumb_extended = (
        thumb_tip_to_pinky > thumb_ip_to_pinky * 1.07
        and thumb_to_index_mcp > palm_scale * 0.40
    )

    return {
        "thumb": thumb_extended,
        "index": _is_extended(INDEX_TIP, INDEX_DIP, INDEX_PIP, INDEX_MCP),
        "middle": _is_extended(MIDDLE_TIP, MIDDLE_DIP, MIDDLE_PIP, MIDDLE_MCP),
        "ring": _is_extended(RING_TIP, RING_DIP, RING_PIP, RING_MCP),
        "pinky": _is_extended(PINKY_TIP, PINKY_DIP, PINKY_PIP, PINKY_MCP),
    }


def get_pinch_distance(landmarks: Sequence[tuple[float, float, float]]) -> float:
    """Return normalized Euclidean distance between thumb tip and index fingertip."""
    return _distance(landmarks[THUMB_TIP], landmarks[INDEX_TIP])


def classify_gesture(
    landmarks: Sequence[tuple[float, float, float]] | None,
    mode: str = "air_write",
    currently_pinching: bool = False,
) -> tuple[Gesture, dict[str, bool], float]:
    """Classify the raw gesture for the current frame.

    Returns:
        (gesture, finger_states, pinch_distance)
    """
    if not landmarks or len(landmarks) < 21:
        return Gesture.NONE, {}, 1.0

    fingers = detect_finger_states(landmarks)
    pinch_dist = get_pinch_distance(landmarks)

    # Scale pinch threshold slightly by hand size so distance from camera feels consistent
    palm_size = max(_distance(landmarks[WRIST], landmarks[MIDDLE_MCP]), 0.08)
    norm_factor = palm_size / 0.22
    pinch_thresh = MOUSE_PINCH_THRESHOLD * norm_factor
    release_thresh = MOUSE_PINCH_RELEASE_THRESHOLD * norm_factor

    idx = fingers["index"]
    mid = fingers["middle"]
    ring = fingers["ring"]
    pinky = fingers["pinky"]
    thumb = fingers["thumb"]

    extended_non_thumb = sum((idx, mid, ring, pinky))

    # In Air Mouse mode, pinch takes high priority (with hysteresis to avoid flicker)
    if mode == "air_mouse":
        active_thresh = release_thresh if currently_pinching else pinch_thresh
        if pinch_dist < active_thresh and extended_non_thumb <= 3:
            # Make sure it's not a tight fist (middle/ring/pinky all tightly curled inside palm)
            wrist_to_index_tip = _distance(landmarks[WRIST], landmarks[INDEX_TIP])
            if wrist_to_index_tip > palm_size * 0.95:
                return Gesture.PINCH, fingers, pinch_dist

    # Fist: no non-thumb fingers extended
    if extended_non_thumb == 0 and not thumb:
        return Gesture.FIST, fingers, pinch_dist

    # Open palm: all 4 main fingers extended (thumb optional because angle varies)
    if extended_non_thumb == 4:
        return Gesture.OPEN_PALM, fingers, pinch_dist

    # Index finger raised alone: draw / cursor move
    if idx and not mid and not ring and not pinky:
        return Gesture.INDEX_UP, fingers, pinch_dist

    # Two fingers (peace / V sign): index + middle extended -> erase / right click
    if idx and mid and not ring and not pinky:
        return Gesture.TWO_FINGERS, fingers, pinch_dist

    # Tight fist fallback when thumb is tucked slightly outward
    if extended_non_thumb == 0:
        return Gesture.FIST, fingers, pinch_dist

    return Gesture.UNKNOWN, fingers, pinch_dist


class GestureStabilizer:
    """Majority-vote temporal filter with grace frames to avoid motion-blur flicker."""

    def __init__(
        self,
        history_size: int = GESTURE_HISTORY_SIZE,
        min_consensus: int = GESTURE_MIN_CONSENSUS,
        none_grace_frames: int = GESTURE_NONE_GRACE_FRAMES,
    ) -> None:
        self.history: deque[Gesture] = deque(maxlen=history_size)
        self.min_consensus = min_consensus
        self.none_grace_frames = max(1, int(none_grace_frames))
        self._consecutive_none: int = 0
        self.stable_gesture: Gesture = Gesture.NONE

    def update(self, raw_gesture: Gesture) -> Gesture:
        """Push a new raw gesture and return the stabilized gesture."""
        if raw_gesture == Gesture.NONE:
            self._consecutive_none += 1
            if self._consecutive_none >= self.none_grace_frames:
                self.history.clear()
                self.stable_gesture = Gesture.NONE
            return self.stable_gesture

        self._consecutive_none = 0
        self.history.append(raw_gesture)
        counts = Counter(self.history)
        top_gesture, top_count = counts.most_common(1)[0]
        if top_count >= self.min_consensus:
            self.stable_gesture = top_gesture
        return self.stable_gesture

    def reset(self) -> None:
        self.history.clear()
        self._consecutive_none = 0
        self.stable_gesture = Gesture.NONE

