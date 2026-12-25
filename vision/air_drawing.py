"""Virtual air-writing canvas with smooth strokes, undo history, eraser, and PNG export."""

from __future__ import annotations

import copy
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    DEFAULT_BRUSH_COLOR,
    DEFAULT_BRUSH_THICKNESS,
    DRAW_MAX_JUMP,
    DRAW_MIN_DISTANCE,
    DRAW_SMOOTHING_ALPHA,
    ERASER_THICKNESS_MULTIPLIER,
    MAX_BRUSH_THICKNESS,
    MAX_UNDO_HISTORY,
    MIN_BRUSH_THICKNESS,
    SAVED_DRAWINGS_DIR,
)


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' hex string to OpenCV BGR tuple."""
    clean = hex_color.lstrip("#")
    if len(clean) != 6:
        clean = DEFAULT_BRUSH_COLOR.lstrip("#")
    try:
        r = int(clean[0:2], 16)
        g = int(clean[2:4], 16)
        b = int(clean[4:6], 16)
        return (b, g, r)
    except ValueError:
        return (248, 189, 56)


@dataclass
class Stroke:
    """Represents a single continuous line segment sequence."""

    color: str
    thickness: int
    is_eraser: bool = False
    points: list[tuple[int, int]] = field(default_factory=list)


class AirCanvas:
    """Thread-safe virtual drawing canvas supporting smooth air writing and manual UI strokes."""

    def __init__(self, width: int = CANVAS_WIDTH, height: int = CANVAS_HEIGHT) -> None:
        self.width = width
        self.height = height
        self._lock = threading.Lock()

        # Pure white-on-black ink mask isn't needed separately because we store vector strokes,
        # which makes undo, color changes, and clean ML mask rendering instant and lossless!
        self._strokes: list[Stroke] = []
        self._active_stroke: Stroke | None = None
        self._active_source: str | None = None  # "air" or "ui"

        # Raster caches
        self._canvas_bgr = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self._ink_mask = np.zeros((self.height, self.width), dtype=np.uint8)

        # Tool settings
        self.brush_color: str = DEFAULT_BRUSH_COLOR
        self.brush_thickness: int = DEFAULT_BRUSH_THICKNESS
        self.eraser_mode: bool = False

        # Smoothing state for air drawing
        self._smooth_x: float | None = None
        self._smooth_y: float | None = None
        self._version: int = 0

    # ------------------------------------------------------------------
    # Tool settings
    # ------------------------------------------------------------------
    def set_color(self, hex_color: str) -> str:
        clean = str(hex_color).strip()
        if not clean.startswith("#"):
            clean = "#" + clean
        if len(clean) == 7:
            try:
                int(clean[1:], 16)
                with self._lock:
                    self.brush_color = clean.lower()
                    self.eraser_mode = False
                return self.brush_color
            except ValueError:
                pass
        raise ValueError(f"Invalid hex color: {hex_color}")

    def set_thickness(self, thickness: int) -> int:
        val = max(MIN_BRUSH_THICKNESS, min(MAX_BRUSH_THICKNESS, int(thickness)))
        with self._lock:
            self.brush_thickness = val
        return val

    def set_eraser(self, enabled: bool) -> bool:
        with self._lock:
            self.eraser_mode = bool(enabled)
        return self.eraser_mode

    def get_settings(self) -> dict[str, Any]:
        with self._lock:
            return {
                "color": self.brush_color,
                "thickness": self.brush_thickness,
                "eraser": self.eraser_mode,
                "stroke_count": len(self._strokes) + (1 if self._active_stroke else 0),
                "version": self._version,
                "width": self.width,
                "height": self.height,
            }

    # ------------------------------------------------------------------
    # Internal raster helpers
    # ------------------------------------------------------------------
    def _draw_segment(
        self,
        p1: tuple[int, int],
        p2: tuple[int, int],
        color_hex: str,
        thickness: int,
        is_eraser: bool,
    ) -> None:
        if is_eraser:
            cv2.line(self._canvas_bgr, p1, p2, (0, 0, 0), thickness, cv2.LINE_AA)
            cv2.line(self._ink_mask, p1, p2, 0, thickness, cv2.LINE_AA)
        else:
            bgr = _hex_to_bgr(color_hex)
            cv2.line(self._canvas_bgr, p1, p2, bgr, thickness, cv2.LINE_AA)
            cv2.line(self._ink_mask, p1, p2, 255, thickness, cv2.LINE_AA)

    def _rebuild_rasters(self) -> None:
        self._canvas_bgr.fill(0)
        self._ink_mask.fill(0)
        all_strokes = list(self._strokes)
        if self._active_stroke:
            all_strokes.append(self._active_stroke)
        for stroke in all_strokes:
            pts = stroke.points
            if not pts:
                continue
            if len(pts) == 1:
                self._draw_segment(
                    pts[0], pts[0], stroke.color, stroke.thickness, stroke.is_eraser
                )
            else:
                for i in range(1, len(pts)):
                    self._draw_segment(
                        pts[i - 1],
                        pts[i],
                        stroke.color,
                        stroke.thickness,
                        stroke.is_eraser,
                    )
        self._version += 1

    def _commit_active_stroke(self) -> None:
        if self._active_stroke and self._active_stroke.points:
            self._strokes.append(self._active_stroke)
            if len(self._strokes) > MAX_UNDO_HISTORY:
                self._strokes = self._strokes[-MAX_UNDO_HISTORY:]
            self._version += 1
        self._active_stroke = None
        self._active_source = None
        self._smooth_x = None
        self._smooth_y = None

    # ------------------------------------------------------------------
    # Air drawing (called from vision thread)
    # ------------------------------------------------------------------
    def add_air_point(
        self,
        norm_x: float,
        norm_y: float,
        is_eraser: bool | None = None,
    ) -> tuple[int, int]:
        """Add a normalized fingertip coordinate (0..1) using EMA smoothing."""
        raw_x = max(0.0, min(self.width - 1.0, float(norm_x) * self.width))
        raw_y = max(0.0, min(self.height - 1.0, float(norm_y) * self.height))

        with self._lock:
            use_eraser = self.eraser_mode if is_eraser is None else bool(is_eraser)
            thickness = (
                int(round(self.brush_thickness * ERASER_THICKNESS_MULTIPLIER))
                if use_eraser
                else self.brush_thickness
            )

            # Start a fresh stroke if none active or mode/source changed
            if (
                self._active_stroke is None
                or self._active_source != "air"
                or self._active_stroke.is_eraser != use_eraser
            ):
                self._commit_active_stroke()
                self._smooth_x = raw_x
                self._smooth_y = raw_y
                pt = (int(round(raw_x)), int(round(raw_y)))
                self._active_stroke = Stroke(
                    color=self.brush_color,
                    thickness=thickness,
                    is_eraser=use_eraser,
                    points=[pt],
                )
                self._active_source = "air"
                self._draw_segment(pt, pt, self.brush_color, thickness, use_eraser)
                self._version += 1
                return pt

            # Smooth coordinate
            assert self._smooth_x is not None and self._smooth_y is not None
            jump = math.hypot(raw_x - self._smooth_x, raw_y - self._smooth_y)

            # If finger jumped suddenly (tracking glitch or re-entry), start a new stroke
            if jump > DRAW_MAX_JUMP:
                self._commit_active_stroke()
                self._smooth_x = raw_x
                self._smooth_y = raw_y
                pt = (int(round(raw_x)), int(round(raw_y)))
                self._active_stroke = Stroke(
                    color=self.brush_color,
                    thickness=thickness,
                    is_eraser=use_eraser,
                    points=[pt],
                )
                self._active_source = "air"
                self._draw_segment(pt, pt, self.brush_color, thickness, use_eraser)
                self._version += 1
                return pt

            alpha = DRAW_SMOOTHING_ALPHA
            self._smooth_x = alpha * raw_x + (1.0 - alpha) * self._smooth_x
            self._smooth_y = alpha * raw_y + (1.0 - alpha) * self._smooth_y
            pt = (int(round(self._smooth_x)), int(round(self._smooth_y)))

            prev_pt = self._active_stroke.points[-1]
            if math.hypot(pt[0] - prev_pt[0], pt[1] - prev_pt[1]) >= DRAW_MIN_DISTANCE:
                self._active_stroke.points.append(pt)
                self._draw_segment(
                    prev_pt,
                    pt,
                    self._active_stroke.color,
                    self._active_stroke.thickness,
                    self._active_stroke.is_eraser,
                )
                self._version += 1
            return pt

    def end_air_stroke(self) -> None:
        """Stop the current air stroke cleanly so separate strokes never connect."""
        with self._lock:
            if self._active_source == "air":
                self._commit_active_stroke()

    # ------------------------------------------------------------------
    # Manual UI drawing (mouse/touch on frontend canvas)
    # ------------------------------------------------------------------
    def add_ui_stroke(
        self,
        points: list[dict[str, float]],
        color: str | None = None,
        thickness: int | None = None,
        is_eraser: bool | None = None,
    ) -> int:
        """Commit a stroke drawn directly on the web canvas."""
        if not points:
            return self._version
        with self._lock:
            use_eraser = self.eraser_mode if is_eraser is None else bool(is_eraser)
            stroke_color = color if color else self.brush_color
            base_thick = self.brush_thickness if thickness is None else int(thickness)
            base_thick = max(MIN_BRUSH_THICKNESS, min(MAX_BRUSH_THICKNESS, base_thick))
            stroke_thick = (
                int(round(base_thick * ERASER_THICKNESS_MULTIPLIER))
                if use_eraser
                else base_thick
            )

            pts: list[tuple[int, int]] = []
            for p in points:
                x = max(0, min(self.width - 1, int(round(float(p["x"])))))
                y = max(0, min(self.height - 1, int(round(float(p["y"])))))
                pts.append((x, y))

            if self._active_stroke:
                self._commit_active_stroke()

            stroke = Stroke(
                color=stroke_color,
                thickness=stroke_thick,
                is_eraser=use_eraser,
                points=pts,
            )
            self._strokes.append(stroke)
            if len(self._strokes) > MAX_UNDO_HISTORY:
                self._strokes = self._strokes[-MAX_UNDO_HISTORY:]

            if len(pts) == 1:
                self._draw_segment(pts[0], pts[0], stroke_color, stroke_thick, use_eraser)
            else:
                for i in range(1, len(pts)):
                    self._draw_segment(
                        pts[i - 1], pts[i], stroke_color, stroke_thick, use_eraser
                    )
            self._version += 1
            return self._version

    # ------------------------------------------------------------------
    # Undo / Clear
    # ------------------------------------------------------------------
    def undo(self) -> bool:
        """Remove the most recent stroke."""
        with self._lock:
            if self._active_stroke:
                self._active_stroke = None
                self._active_source = None
                self._smooth_x = None
                self._smooth_y = None
                self._rebuild_rasters()
                return True
            if self._strokes:
                self._strokes.pop()
                self._rebuild_rasters()
                return True
            return False

    def clear(self) -> None:
        """Erase the entire canvas and reset stroke state."""
        with self._lock:
            self._strokes.clear()
            self._active_stroke = None
            self._active_source = None
            self._smooth_x = None
            self._smooth_y = None
            self._canvas_bgr.fill(0)
            self._ink_mask.fill(0)
            self._version += 1

    # ------------------------------------------------------------------
    # Export & rendering helpers
    # ------------------------------------------------------------------
    def get_canvas_bgr(self) -> np.ndarray:
        """Return a thread-safe copy of the color drawing canvas."""
        with self._lock:
            return self._canvas_bgr.copy()

    def get_ink_mask(self) -> np.ndarray:
        """Return a thread-safe copy of the grayscale white-on-black ink mask."""
        with self._lock:
            return self._ink_mask.copy()

    def get_strokes_snapshot(self) -> dict[str, Any]:
        """Return vector stroke data so the frontend canvas stays perfectly in sync."""
        with self._lock:
            strokes = copy.deepcopy(self._strokes)
            if self._active_stroke:
                strokes.append(copy.deepcopy(self._active_stroke))
            return {
                "version": self._version,
                "width": self.width,
                "height": self.height,
                "strokes": [
                    {
                        "color": s.color,
                        "thickness": s.thickness,
                        "is_eraser": s.is_eraser,
                        "points": s.points,
                    }
                    for s in strokes
                ],
            }

    def overlay_on_frame(self, frame_bgr: np.ndarray, alpha: float = 0.72) -> np.ndarray:
        """Blend the virtual canvas strokes cleanly onto the live webcam frame."""
        with self._lock:
            mask = self._ink_mask > 10
            if not np.any(mask):
                return frame_bgr
            out = frame_bgr.copy()
            out[mask] = (
                (1.0 - alpha) * frame_bgr[mask].astype(np.float32)
                + alpha * self._canvas_bgr[mask].astype(np.float32)
            ).astype(np.uint8)
            return out

    def has_ink(self, min_pixels: int = 1) -> bool:
        with self._lock:
            return int(np.count_nonzero(self._ink_mask > 20)) >= min_pixels

    def save_png(self, directory: Path = SAVED_DRAWINGS_DIR, prefix: str = "agent_writer") -> Path:
        """Save the current virtual canvas as a clean white-background PNG image on disk."""
        directory.mkdir(parents=True, exist_ok=True)
        filename = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.png"
        path = directory / filename
        with self._lock:
            export = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
            mask = self._ink_mask > 10
            export[mask] = self._canvas_bgr[mask]
        cv2.imwrite(str(path), export)
        return path

    def encode_png_bytes(self) -> bytes:
        """Encode the current canvas as clean white-background PNG bytes for HTTP download."""
        with self._lock:
            export = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
            mask = self._ink_mask > 10
            export[mask] = self._canvas_bgr[mask]
        ok, buffer = cv2.imencode(".png", export)
        if not ok:
            raise RuntimeError("Failed to encode canvas as PNG.")
        return buffer.tobytes()

