"""Standalone test runner for Agent Writer (works with or without pytest)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _load(rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    # Avoid hard dependency on pytest in test_preprocess if not installed
    tg = _load("tests/test_gestures.py")
    td = _load("tests/test_drawing.py")
    ta = _load("tests/test_api.py")

    from recognition.preprocess import preprocess_for_emnist
    import cv2
    import numpy as np

    def test_preprocess_valid():
        mask = np.zeros((480, 640), dtype=np.uint8)
        cv2.putText(mask, "A", (240, 320), cv2.FONT_HERSHEY_SIMPLEX, 6.0, 255, 18, cv2.LINE_AA)
        tensor, preview = preprocess_for_emnist(mask)
        assert tensor.shape == (1, 1, 28, 28)
        assert tensor.dtype == np.float32
        assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0
        assert preview.shape == (28, 28)
        assert int(preview.max()) == 255

    def test_preprocess_blank():
        blank = np.zeros((480, 640), dtype=np.uint8)
        try:
            preprocess_for_emnist(blank)
            raise AssertionError("Expected ValueError for blank canvas")
        except ValueError:
            pass

    def test_preprocess_removes_stray_speck():
        mask = np.zeros((480, 640), dtype=np.uint8)
        cv2.putText(mask, "B", (240, 320), cv2.FONT_HERSHEY_SIMPLEX, 6.0, 255, 18, cv2.LINE_AA)
        # Add an isolated stray tracking-glitch speck far from the character
        cv2.circle(mask, (40, 40), 4, 255, -1)
        tensor, preview = preprocess_for_emnist(mask)
        assert tensor.shape == (1, 1, 28, 28)
        # Character should still fill the inner box tightly (not shrunk by corner speck)
        nonzero_rows = np.nonzero(preview.max(axis=1))[0]
        assert (nonzero_rows[-1] - nonzero_rows[0]) >= 14

    def test_rgba_transparent_palette_colors():
        import base64
        from recognition.preprocess import decode_canvas_data_url

        # Violet (#a78bfa in BGR) on transparent canvas
        rgba = np.zeros((200, 200, 4), dtype=np.uint8)
        cv2.line(rgba, (60, 40), (140, 160), (250, 139, 167, 255), 14)
        ok, buf = cv2.imencode(".png", rgba)
        assert ok
        url = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        decoded = decode_canvas_data_url(url)
        assert int(decoded.max()) == 255

    tests = [
        ("gestures.index_up", tg.test_index_up_draws),
        ("gestures.two_fingers", tg.test_two_fingers_erases),
        ("gestures.open_palm", tg.test_open_palm_pauses),
        ("gestures.fist", tg.test_fist_detected),
        ("gestures.pinch_air_mouse", tg.test_pinch_detected_in_air_mouse_mode),
        ("gestures.no_hand", tg.test_no_hand_returns_none),
        ("gestures.stabilizer", tg.test_stabilizer_filters_single_frame_noise),
        ("gestures.foreshortened_index", tg.test_foreshortened_index_finger_still_detected),
        ("gestures.tilted_hand", tg.test_tilted_hand_index_up),
        ("drawing.smoothing_and_separation", td.test_air_stroke_smoothing_and_separation),
        ("drawing.undo_and_clear", td.test_undo_and_clear),
        ("drawing.encode_png", td.test_encode_png_bytes),
        ("preprocess.valid_shape", test_preprocess_valid),
        ("preprocess.blank_rejected", test_preprocess_blank),
        ("preprocess.stray_speck_removed", test_preprocess_removes_stray_speck),
        ("preprocess.rgba_alpha_preserved", test_rgba_transparent_palette_colors),
        ("api.index_page", ta.test_index_page_renders),
        ("api.status_and_safety", ta.test_status_endpoint),
        ("api.canvas_lifecycle", ta.test_canvas_api_lifecycle),
        ("api.mode_and_emergency_stop", ta.test_mode_switch_and_emergency_stop),
        ("api.invalid_mode", ta.test_invalid_mode_rejected),
        ("api.history_crud", ta.test_history_save_and_delete),
        ("api.recognize_mask_and_rgba", ta.test_recognize_backend_mask_and_filters),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as exc:
            print(f"  [FAIL] {name}: {exc}")
            return 1

    print(f"\nAll {passed}/{len(tests)} tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

