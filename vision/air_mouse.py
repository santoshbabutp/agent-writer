"""Air Mouse virtual cursor controller using PyAutoGUI with safety protections."""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any

import numpy as np

from config import (
    FIST_TOGGLE_COOLDOWN,
    MOUSE_ACTIVE_MARGIN,
    MOUSE_CLICK_COOLDOWN,
    MOUSE_DEFAULT_SENSITIVITY,
    MOUSE_DEFAULT_SMOOTHING,
    MOUSE_DRAG_HOLD_SECONDS,
    MOUSE_FAILSAFE,
    MOUSE_MAX_JUMP_NORM,
    MOUSE_RIGHT_CLICK_COOLDOWN,
)
from vision.gestures import Gesture, INDEX_TIP, THUMB_TIP

logger = logging.getLogger(__name__)


class AirMouseController:
    """Maps MediaPipe hand landmarks to real OS cursor control safely on Windows.

    Safety guarantees:
    - Never enabled automatically on startup.
    - Emergency stop immediately releases any held drag button and disables control.
    - Click cooldown + pinch hysteresis prevents accidental repeated clicks.
    - Large sudden landmark jumps (e.g. hand re-entry) are absorbed instead of flinging cursor.
    - PyAutoGUI corner failsafe remains enabled.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pyautogui = None
        self.available: bool = False
        self.error: str | None = None

        self.screen_width = 1920
        self.screen_height = 1080
        self._init_pyautogui()

        # User-controlled settings
        self.enabled: bool = False
        self.paused: bool = False
        self.sensitivity: float = MOUSE_DEFAULT_SENSITIVITY
        self.smoothing: float = MOUSE_DEFAULT_SMOOTHING
        self.margin: float = MOUSE_ACTIVE_MARGIN

        # Cursor state
        self._smooth_x: float | None = None
        self._smooth_y: float | None = None
        self._last_norm_x: float | None = None
        self._last_norm_y: float | None = None
        self._cursor_x: int = self.screen_width // 2
        self._cursor_y: int = self.screen_height // 2

        # Gesture action state
        self._pinch_start_time: float | None = None
        self._is_dragging: bool = False
        self._last_click_time: float = 0.0
        self._last_right_click_time: float = 0.0
        self._last_fist_toggle_time: float = 0.0
        self._fist_was_active: bool = False
        self._last_action: str = "idle"
        self._last_action_time: float = 0.0
        self._click_counter: int = 0

    def _init_pyautogui(self) -> None:
        try:
            import pyautogui

            pyautogui.FAILSAFE = MOUSE_FAILSAFE
            pyautogui.PAUSE = 0.0  # Keep real-time tracking responsive
            size = pyautogui.size()
            self.screen_width = int(size.width)
            self.screen_height = int(size.height)
            self._pyautogui = pyautogui
            self.available = True
            logger.info("AirMouse initialized (%dx%d).", self.screen_width, self.screen_height)
        except Exception as exc:
            self.available = False
            self.error = f"PyAutoGUI unavailable: {exc}"
            logger.warning(self.error)

    # ------------------------------------------------------------------
    # Public controls (called from Flask endpoints)
    # ------------------------------------------------------------------
    def set_enabled(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            if enabled and not self.available:
                raise RuntimeError(self.error or "PyAutoGUI is not available.")
            if not enabled:
                self._release_drag_locked()
                self._smooth_x = None
                self._smooth_y = None
                self._last_norm_x = None
                self._last_norm_y = None
                self._pinch_start_time = None
                self.paused = False
                self._last_action = "disabled"
            else:
                self._last_action = "enabled"
            self.enabled = bool(enabled)
            self._last_action_time = time.time()
            return self._status_locked()

    def emergency_stop(self) -> dict[str, Any]:
        """Immediately stop cursor control and release mouse buttons."""
        with self._lock:
            self._release_drag_locked()
            self.enabled = False
            self.paused = False
            self._smooth_x = None
            self._smooth_y = None
            self._last_norm_x = None
            self._last_norm_y = None
            self._pinch_start_time = None
            self._last_action = "emergency_stop"
            self._last_action_time = time.time()
            return self._status_locked()

    def configure(
        self,
        sensitivity: float | None = None,
        smoothing: float | None = None,
        margin: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if sensitivity is not None:
                self.sensitivity = max(0.5, min(2.5, float(sensitivity)))
            if smoothing is not None:
                # 0.08 (very smooth) -> 0.85 (very snappy)
                self.smoothing = max(0.08, min(0.85, float(smoothing)))
            if margin is not None:
                self.margin = max(0.05, min(0.30, float(margin)))
            return self._status_locked()

    def is_pinching(self) -> bool:
        with self._lock:
            return self._pinch_start_time is not None or self._is_dragging

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_locked()

    def _status_locked(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "error": self.error,
            "enabled": self.enabled,
            "paused": self.paused,
            "is_dragging": self._is_dragging,
            "sensitivity": round(self.sensitivity, 2),
            "smoothing": round(self.smoothing, 2),
            "margin": round(self.margin, 2),
            "screen_width": self.screen_width,
            "screen_height": self.screen_height,
            "cursor_x": self._cursor_x,
            "cursor_y": self._cursor_y,
            "cursor_norm_x": round(self._cursor_x / max(1, self.screen_width), 3),
            "cursor_norm_y": round(self._cursor_y / max(1, self.screen_height), 3),
            "last_action": self._last_action,
            "last_action_time": self._last_action_time,
            "click_count": self._click_counter,
        }

    # ------------------------------------------------------------------
    # Internal mouse helpers
    # ------------------------------------------------------------------
    def _release_drag_locked(self) -> None:
        if self._is_dragging and self._pyautogui is not None:
            try:
                self._pyautogui.mouseUp()
            except Exception as exc:
                logger.warning("mouseUp failed: %s", exc)
        self._is_dragging = False

    def _map_to_screen_locked(self, norm_x: float, norm_y: float) -> tuple[float, float]:
        """Map inner active webcam region to full screen corners with sensitivity scaling."""
        m = self.margin
        # Linear remap [m, 1 - m] -> [0, 1]
        u = (norm_x - m) / max(0.1, 1.0 - 2.0 * m)
        v = (norm_y - m) / max(0.1, 1.0 - 2.0 * m)
        # Apply sensitivity around center (0.5, 0.5) so corners remain easy to reach
        u = 0.5 + (u - 0.5) * self.sensitivity
        v = 0.5 + (v - 0.5) * self.sensitivity
        u = float(np.clip(u, 0.0, 1.0))
        v = float(np.clip(v, 0.0, 1.0))
        # Stay 2px inside screen borders so normal air movement doesn't trigger
        # PyAutoGUI's physical (0, 0) corner emergency failsafe unintentionally.
        x = max(2.0, min(self.screen_width - 3.0, u * (self.screen_width - 1)))
        y = max(2.0, min(self.screen_height - 3.0, v * (self.screen_height - 1)))
        return x, y

    def _move_cursor_locked(self, norm_x: float, norm_y: float) -> None:
        if self._pyautogui is None:
            return

        # Guard against sudden hand re-entry jumps
        if self._last_norm_x is not None and self._last_norm_y is not None:
            jump = math.hypot(norm_x - self._last_norm_x, norm_y - self._last_norm_y)
            if jump > MOUSE_MAX_JUMP_NORM:
                self._last_norm_x = norm_x
                self._last_norm_y = norm_y
                return

        self._last_norm_x = norm_x
        self._last_norm_y = norm_y

        target_x, target_y = self._map_to_screen_locked(norm_x, norm_y)
        if self._smooth_x is None or self._smooth_y is None:
            self._smooth_x = target_x
            self._smooth_y = target_y
        else:
            alpha = self.smoothing
            self._smooth_x = alpha * target_x + (1.0 - alpha) * self._smooth_x
            self._smooth_y = alpha * target_y + (1.0 - alpha) * self._smooth_y

        sx = int(round(self._smooth_x))
        sy = int(round(self._smooth_y))
        self._cursor_x = sx
        self._cursor_y = sy

        try:
            self._pyautogui.moveTo(sx, sy)
        except self._pyautogui.FailSafeException:
            # Corner failsafe triggered by user — safely turn off Air Mouse!
            self._release_drag_locked()
            self.enabled = False
            self._last_action = "failsafe_stop"
            self._last_action_time = time.time()
            logger.warning("PyAutoGUI corner failsafe triggered; Air Mouse disabled.")
        except Exception as exc:
            logger.warning("moveTo error: %s", exc)

    # ------------------------------------------------------------------
    # Per-frame update (called from CameraPipeline in air_mouse mode)
    # ------------------------------------------------------------------
    def process_frame(
        self,
        landmarks: list[tuple[float, float, float]] | None,
        gesture: Gesture,
    ) -> dict[str, Any]:
        """Execute Air Mouse cursor/click behavior for the current frame."""
        now = time.time()
        with self._lock:
            if not self.available or self._pyautogui is None:
                return self._status_locked()

            # When hand disappears, release any active drag and reset jump tracking
            if not landmarks or gesture == Gesture.NONE:
                if self._is_dragging:
                    self._release_drag_locked()
                self._pinch_start_time = None
                self._last_norm_x = None
                self._last_norm_y = None
                self._fist_was_active = False
                return self._status_locked()

            # Fist gesture toggles Air Mouse pause/active state (only when user already enabled mode)
            if gesture == Gesture.FIST:
                if not self._fist_was_active and (now - self._last_fist_toggle_time) > FIST_TOGGLE_COOLDOWN:
                    self._fist_was_active = True
                    self._last_fist_toggle_time = now
                    if self.enabled:
                        self._release_drag_locked()
                        self.paused = not self.paused
                        self._last_action = "paused" if self.paused else "resumed"
                        self._last_action_time = now
                return self._status_locked()
            else:
                self._fist_was_active = False

            # Do NOT move cursor if user hasn't explicitly enabled Air Mouse
            if not self.enabled:
                self._release_drag_locked()
                self._pinch_start_time = None
                return self._status_locked()

            # Open palm pauses movement safely
            if gesture == Gesture.OPEN_PALM:
                self._release_drag_locked()
                self._pinch_start_time = None
                self._last_norm_x = None
                self._last_norm_y = None
                self._last_action = "palm_pause"
                return self._status_locked()

            if self.paused:
                return self._status_locked()

            index_x, index_y = landmarks[INDEX_TIP][0], landmarks[INDEX_TIP][1]

            # Pinch -> left click or click-and-drag
            if gesture == Gesture.PINCH:
                # Track midpoint between thumb and index for natural dragging
                mid_x = (index_x + landmarks[THUMB_TIP][0]) * 0.5
                mid_y = (index_y + landmarks[THUMB_TIP][1]) * 0.5

                if self._pinch_start_time is None:
                    self._pinch_start_time = now
                    self._last_action = "pinch_start"
                    self._last_action_time = now
                elif (not self._is_dragging) and (now - self._pinch_start_time) >= MOUSE_DRAG_HOLD_SECONDS:
                    try:
                        self._pyautogui.mouseDown()
                        self._is_dragging = True
                        self._last_action = "drag_start"
                        self._last_action_time = now
                    except Exception as exc:
                        logger.warning("mouseDown error: %s", exc)
                if self._is_dragging:
                    self._move_cursor_locked(mid_x, mid_y)
                return self._status_locked()

            # Released pinch -> either finish drag OR fire single left click
            if self._pinch_start_time is not None:
                if self._is_dragging:
                    self._release_drag_locked()
                    self._last_action = "drag_end"
                    self._last_action_time = now
                elif (now - self._last_click_time) >= MOUSE_CLICK_COOLDOWN:
                    try:
                        self._pyautogui.click(button="left")
                        self._last_click_time = now
                        self._click_counter += 1
                        self._last_action = "left_click"
                        self._last_action_time = now
                    except Exception as exc:
                        logger.warning("left click error: %s", exc)
                self._pinch_start_time = None

            # Two fingers -> right click (with cooldown)
            if gesture == Gesture.TWO_FINGERS:
                if (now - self._last_right_click_time) >= MOUSE_RIGHT_CLICK_COOLDOWN:
                    try:
                        self._pyautogui.click(button="right")
                        self._last_right_click_time = now
                        self._click_counter += 1
                        self._last_action = "right_click"
                        self._last_action_time = now
                    except Exception as exc:
                        logger.warning("right click error: %s", exc)
                return self._status_locked()

            # Index finger raised -> move cursor smoothly
            if gesture == Gesture.INDEX_UP:
                self._move_cursor_locked(index_x, index_y)
                if self.enabled:
                    self._last_action = "move"

            return self._status_locked()

