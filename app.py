"""Agent Writer - Flask Backend Server.

Run with:
    python app.py
Then open:
    http://127.0.0.1:5000
"""

from __future__ import annotations

import atexit
import io
import logging
import time
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, send_file
from flask_cors import CORS

import config
from database.db import HistoryDB
from recognition.predict import CharacterRecognizer
from recognition.preprocess import decode_canvas_data_url
from vision.air_drawing import AirCanvas
from vision.air_mouse import AirMouseController
from vision.camera import CameraPipeline

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("agent_writer")

# ---------------------------------------------------------------------------
# App & Core Component Initialization
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
CORS(app, resources={r"/api/*": {"origins": "*"}})

db = HistoryDB()
canvas = AirCanvas(width=config.CANVAS_WIDTH, height=config.CANVAS_HEIGHT)
air_mouse = AirMouseController()
recognizer = CharacterRecognizer()
camera = CameraPipeline(canvas=canvas, air_mouse=air_mouse, camera_index=config.CAMERA_INDEX)


def _shutdown() -> None:
    """Release webcam, stop Air Mouse safely, and close MediaPipe on exit."""
    logger.info("Shutting down Agent Writer ...")
    air_mouse.emergency_stop()
    camera.stop()
    camera.tracker.close()


atexit.register(_shutdown)


def _json_error(message: str, status_code: int = 400):
    return jsonify({"ok": False, "error": message}), status_code


# ---------------------------------------------------------------------------
# Page Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template(
        "index.html",
        palette=config.PALETTE_COLORS,
        default_color=config.DEFAULT_BRUSH_COLOR,
        default_thickness=config.DEFAULT_BRUSH_THICKNESS,
        min_thickness=config.MIN_BRUSH_THICKNESS,
        max_thickness=config.MAX_BRUSH_THICKNESS,
    )


# ---------------------------------------------------------------------------
# Health & Live Status
# ---------------------------------------------------------------------------
@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(
        {
            "ok": True,
            "camera": camera.get_status(),
            "canvas": canvas.get_settings(),
            "model": recognizer.get_status(),
            "air_mouse": air_mouse.get_status(),
            "stats": db.get_stats(),
        }
    )


# ---------------------------------------------------------------------------
# Webcam Streaming & Mode Control
# ---------------------------------------------------------------------------
@app.route("/video_feed")
def video_feed():
    return Response(
        camera.mjpeg_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/camera/start", methods=["POST"])
def api_camera_start():
    status = camera.start()
    return jsonify({"ok": True, "camera": status})


@app.route("/api/camera/stop", methods=["POST"])
def api_camera_stop():
    status = camera.stop()
    return jsonify({"ok": True, "camera": status})


@app.route("/api/camera/overlay", methods=["POST"])
def api_camera_overlay():
    payload = request.get_json(silent=True) or {}
    enabled = bool(payload.get("enabled", True))
    camera.set_overlay_drawing(enabled)
    return jsonify({"ok": True, "overlay_drawing": enabled})


@app.route("/api/mode", methods=["POST"])
def api_set_mode():
    payload = request.get_json(silent=True) or {}
    mode = str(payload.get("mode", "")).strip()
    try:
        cam_status = camera.set_mode(mode)
    except ValueError as exc:
        return _json_error(str(exc), 400)
    return jsonify(
        {
            "ok": True,
            "mode": mode,
            "camera": cam_status,
            "air_mouse": air_mouse.get_status(),
        }
    )


# ---------------------------------------------------------------------------
# Virtual Canvas & Drawing Controls
# ---------------------------------------------------------------------------
@app.route("/api/canvas/strokes", methods=["GET"])
def api_canvas_strokes():
    since = request.args.get("since", default=-1, type=int)
    settings = canvas.get_settings()
    if since == settings["version"]:
        return jsonify({"ok": True, "unchanged": True, "version": settings["version"]})
    snapshot = canvas.get_strokes_snapshot()
    snapshot["ok"] = True
    snapshot["unchanged"] = False
    return jsonify(snapshot)


@app.route("/api/canvas/stroke", methods=["POST"])
def api_canvas_add_stroke():
    payload = request.get_json(silent=True) or {}
    points = payload.get("points")
    if not isinstance(points, list) or len(points) == 0:
        return _json_error("Missing or invalid 'points' array.", 400)
    if len(points) > 10000:
        return _json_error("Stroke contains too many points.", 400)
    try:
        version = canvas.add_ui_stroke(
            points=points,
            color=payload.get("color"),
            thickness=payload.get("thickness"),
            is_eraser=payload.get("is_eraser"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return _json_error(f"Invalid stroke payload: {exc}", 400)
    return jsonify({"ok": True, "version": version, "canvas": canvas.get_settings()})


@app.route("/api/canvas/settings", methods=["POST"])
def api_canvas_settings():
    payload = request.get_json(silent=True) or {}
    try:
        if "color" in payload:
            canvas.set_color(payload["color"])
        if "thickness" in payload:
            canvas.set_thickness(int(payload["thickness"]))
        if "eraser" in payload:
            canvas.set_eraser(bool(payload["eraser"]))
    except (TypeError, ValueError) as exc:
        return _json_error(str(exc), 400)
    return jsonify({"ok": True, "canvas": canvas.get_settings()})


@app.route("/api/canvas/undo", methods=["POST"])
def api_canvas_undo():
    undone = canvas.undo()
    return jsonify({"ok": True, "undone": undone, "canvas": canvas.get_settings()})


@app.route("/api/canvas/clear", methods=["POST"])
def api_canvas_clear():
    canvas.clear()
    camera.notify_canvas_cleared()
    return jsonify({"ok": True, "canvas": canvas.get_settings()})


@app.route("/api/canvas/save_png", methods=["POST"])
def api_canvas_save_png():
    try:
        saved_path = canvas.save_png()
    except Exception as exc:
        return _json_error(f"Failed to save PNG: {exc}", 500)
    return jsonify(
        {
            "ok": True,
            "filename": saved_path.name,
            "path": str(saved_path),
        }
    )


@app.route("/api/canvas/download_png", methods=["GET"])
def api_canvas_download_png():
    try:
        png_bytes = canvas.encode_png_bytes()
    except Exception as exc:
        return _json_error(f"Failed to export PNG: {exc}", 500)
    filename = f"agent_writer_{time.strftime('%Y%m%d_%H%M%S')}.png"
    return send_file(
        io.BytesIO(png_bytes),
        mimetype="image/png",
        as_attachment=True,
        download_name=filename,
    )


# ---------------------------------------------------------------------------
# Character Recognition
# ---------------------------------------------------------------------------
@app.route("/api/recognize", methods=["POST"])
def api_recognize():
    # Auto-reload if model files were added/trained after server started
    if not recognizer.is_ready and (config.ONNX_MODEL_PATH.exists() or config.PT_MODEL_PATH.exists()):
        recognizer.reload()

    if not recognizer.is_ready:
        return _json_error(
            "No trained character model found. Run `python -m recognition.train` to train the EMNIST CNN model.",
            503,
        )

    payload: dict[str, Any] = request.get_json(silent=True) or {}
    char_filter = str(payload.get("filter", "all")).lower().strip()
    if char_filter not in ("all", "uppercase", "lowercase", "letters", "digits"):
        char_filter = "all"

    try:
        if payload.get("image"):
            ink_mask = decode_canvas_data_url(str(payload["image"]))
        else:
            ink_mask = canvas.get_ink_mask()

        result = recognizer.predict(ink_mask, char_filter=char_filter)
    except ValueError as exc:
        return _json_error(str(exc), 400)
    except RuntimeError as exc:
        return _json_error(str(exc), 503)
    except Exception as exc:
        logger.exception("Recognition error")
        return _json_error(f"Recognition failed: {exc}", 500)

    log_id = db.log_prediction(
        predicted_char=result["char"],
        confidence=result["confidence"],
    )
    result["ok"] = True
    result["log_id"] = log_id
    return jsonify(result)


@app.route("/api/recognize/correct", methods=["POST"])
def api_recognize_correct():
    payload = request.get_json(silent=True) or {}
    log_id = payload.get("log_id")
    # Preserve exact case so lowercase corrections (a-z) are recorded accurately
    corrected = str(payload.get("corrected_char", "")).strip()
    if log_id is None or not corrected:
        return _json_error("Both 'log_id' and 'corrected_char' are required.", 400)
    if len(corrected) > 1 or not corrected.isalnum():
        return _json_error("Correction must be a single letter or digit.", 400)
    try:
        log_id_int = int(log_id)
    except (TypeError, ValueError):
        return _json_error("Invalid 'log_id' value.", 400)
    updated = db.update_correction(log_id_int, corrected)
    return jsonify({"ok": True, "updated": updated, "corrected_char": corrected})


@app.route("/api/model/reload", methods=["POST"])
def api_model_reload():
    loaded = recognizer.reload()
    return jsonify({"ok": loaded, "model": recognizer.get_status()})


# ---------------------------------------------------------------------------
# Text History (SQLite) & Export
# ---------------------------------------------------------------------------
@app.route("/api/history", methods=["GET"])
def api_history_list():
    limit = request.args.get("limit", default=30, type=int)
    return jsonify(
        {
            "ok": True,
            "sessions": db.list_sessions(limit=limit),
            "stats": db.get_stats(),
        }
    )


@app.route("/api/history", methods=["POST"])
def api_history_save():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return _json_error("Cannot save empty text.", 400)
    if len(text) > 10000:
        return _json_error("Text is too long (max 10,000 characters).", 400)
    session = db.save_session(text_content=text, mode=str(payload.get("mode", "air_write")))
    return jsonify({"ok": True, "session": session, "stats": db.get_stats()})


@app.route("/api/history/<int:session_id>", methods=["DELETE"])
def api_history_delete(session_id: int):
    deleted = db.delete_session(session_id)
    if not deleted:
        return _json_error("Session not found.", 404)
    return jsonify({"ok": True, "deleted_id": session_id, "stats": db.get_stats()})


@app.route("/api/text/download", methods=["POST"])
def api_text_download():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", ""))
    if not text.strip():
        return _json_error("No text available to export.", 400)
    filename = f"agent_writer_text_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    return send_file(
        io.BytesIO(text.encode("utf-8")),
        mimetype="text/plain; charset=utf-8",
        as_attachment=True,
        download_name=filename,
    )


# ---------------------------------------------------------------------------
# Air Mouse Controls (Explicitly User-Activated Only)
# ---------------------------------------------------------------------------
@app.route("/api/mouse/status", methods=["GET"])
def api_mouse_status():
    return jsonify({"ok": True, "air_mouse": air_mouse.get_status()})


@app.route("/api/mouse/toggle", methods=["POST"])
def api_mouse_toggle():
    payload = request.get_json(silent=True) or {}
    enabled = bool(payload.get("enabled", False))
    try:
        if enabled:
            camera.set_mode("air_mouse")
        status = air_mouse.set_enabled(enabled)
    except RuntimeError as exc:
        return _json_error(str(exc), 503)
    return jsonify({"ok": True, "air_mouse": status, "camera": camera.get_status()})


@app.route("/api/mouse/emergency_stop", methods=["POST"])
def api_mouse_emergency_stop():
    status = air_mouse.emergency_stop()
    return jsonify({"ok": True, "air_mouse": status})


@app.route("/api/mouse/settings", methods=["POST"])
def api_mouse_settings():
    payload = request.get_json(silent=True) or {}
    try:
        status = air_mouse.configure(
            sensitivity=payload.get("sensitivity"),
            smoothing=payload.get("smoothing"),
            margin=payload.get("margin"),
        )
    except (TypeError, ValueError) as exc:
        return _json_error(str(exc), 400)
    return jsonify({"ok": True, "air_mouse": status})


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logger.info("Starting Agent Writer on http://%s:%s", config.HOST, config.PORT)
    app.run(
        host=config.HOST,
        port=config.PORT,
        debug=config.DEBUG,
        threaded=True,
        use_reloader=False,
    )

