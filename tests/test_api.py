"""Integration tests for Agent Writer Flask API endpoints."""

from app import app, canvas, air_mouse


def test_index_page_renders():
    client = app.test_client()
    res = client.get("/")
    assert res.status_code == 200
    assert b"Agent Writer" in res.data


def test_status_endpoint():
    client = app.test_client()
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True
    assert "camera" in data
    assert "model" in data
    assert "air_mouse" in data
    # Safety check: Air Mouse must NEVER be enabled by default
    assert data["air_mouse"]["enabled"] is False


def test_canvas_api_lifecycle():
    client = app.test_client()
    canvas.clear()

    res = client.post(
        "/api/canvas/stroke",
        json={"points": [{"x": 50, "y": 50}, {"x": 150, "y": 150}]},
    )
    assert res.status_code == 200

    res = client.get("/api/canvas/strokes?since=-1")
    data = res.get_json()
    assert len(data["strokes"]) == 1

    res = client.post("/api/canvas/undo")
    assert res.status_code == 200
    assert res.get_json()["undone"] is True

    res = client.post("/api/canvas/clear")
    assert res.status_code == 200


def test_mode_switch_and_emergency_stop():
    client = app.test_client()
    res = client.post("/api/mode", json={"mode": "air_mouse"})
    assert res.status_code == 200
    assert res.get_json()["mode"] == "air_mouse"

    res = client.post("/api/mouse/emergency_stop")
    assert res.status_code == 200
    assert air_mouse.enabled is False

    # Restore default air_write mode
    res = client.post("/api/mode", json={"mode": "air_write"})
    assert res.status_code == 200


def test_invalid_mode_rejected():
    client = app.test_client()
    res = client.post("/api/mode", json={"mode": "invalid_mode"})
    assert res.status_code == 400


def test_history_save_and_delete():
    client = app.test_client()
    res = client.post("/api/history", json={"text": "HELLO2026"})
    assert res.status_code == 200
    sid = res.get_json()["session"]["id"]

    res = client.get("/api/history")
    assert any(s["id"] == sid for s in res.get_json()["sessions"])

    res = client.delete(f"/api/history/{sid}")
    assert res.status_code == 200


def test_recognize_backend_mask_and_filters():
    import base64
    import cv2
    import numpy as np
    from app import db, recognizer

    if not recognizer.is_ready:
        return

    client = app.test_client()
    canvas.clear()

    # Empty canvas must return 400
    res = client.post("/api/recognize", json={"filter": "all"})
    assert res.status_code == 400

    # Draw a clean '7' on backend canvas via stroke API and predict without image payload
    pts = [{"x": 220, "y": 140}, {"x": 400, "y": 140}, {"x": 290, "y": 350}]
    res = client.post("/api/canvas/stroke", json={"points": pts, "thickness": 18})
    assert res.status_code == 200

    res = client.post("/api/recognize", json={"filter": "digits"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True
    assert data["char"] == "7"
    assert data["confidence"] > 0.5
    assert data["preview_image"].startswith("data:image/png;base64,")

    # Clean up test prediction log row
    with db._lock, db._connect() as conn:
        conn.execute("DELETE FROM recognition_log WHERE id = ?", (data["log_id"],))
        conn.commit()

    # Transparent RGBA canvas drawn in violet (#a78bfa) must retain full crisp ink
    rgba = np.zeros((480, 640, 4), dtype=np.uint8)
    cv2.putText(rgba, "A", (230, 340), cv2.FONT_HERSHEY_SIMPLEX, 8.0, (250, 139, 167, 255), 24, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", rgba)
    assert ok
    data_url = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    res = client.post("/api/recognize", json={"image": data_url, "filter": "letters"})
    assert res.status_code == 200
    data2 = res.get_json()
    assert data2["ok"] is True
    assert data2["char"] == "A"

    with db._lock, db._connect() as conn:
        conn.execute("DELETE FROM recognition_log WHERE id = ?", (data2["log_id"],))
        conn.commit()

    canvas.clear()

