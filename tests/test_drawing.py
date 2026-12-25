"""Unit tests for AirCanvas smooth drawing, undo, clear, and PNG export."""

from vision.air_drawing import AirCanvas


def test_air_stroke_smoothing_and_separation():
    c = AirCanvas(width=640, height=480)
    c.add_air_point(0.2, 0.2)
    c.add_air_point(0.25, 0.22)
    c.add_air_point(0.3, 0.25)
    c.end_air_stroke()

    c.add_air_point(0.7, 0.7)
    c.add_air_point(0.75, 0.72)
    c.end_air_stroke()

    snap = c.get_strokes_snapshot()
    assert len(snap["strokes"]) == 2
    assert c.has_ink(min_pixels=10)


def test_undo_and_clear():
    c = AirCanvas()
    c.add_ui_stroke([{"x": 100, "y": 100}, {"x": 200, "y": 200}])
    c.add_ui_stroke([{"x": 300, "y": 100}, {"x": 350, "y": 250}])
    assert len(c.get_strokes_snapshot()["strokes"]) == 2

    assert c.undo() is True
    assert len(c.get_strokes_snapshot()["strokes"]) == 1

    c.clear()
    assert len(c.get_strokes_snapshot()["strokes"]) == 0
    assert c.has_ink(min_pixels=1) is False


def test_encode_png_bytes():
    c = AirCanvas()
    c.add_ui_stroke([{"x": 100, "y": 100}, {"x": 220, "y": 220}])
    png = c.encode_png_bytes()
    assert png.startswith(b"\x89PNG")
    assert len(png) > 500

