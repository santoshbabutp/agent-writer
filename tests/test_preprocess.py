"""Unit tests for EMNIST character preprocessing."""

import cv2
import numpy as np
import pytest

from recognition.preprocess import preprocess_for_emnist


def test_preprocess_valid_drawing_shape_and_range():
    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.putText(mask, "A", (240, 320), cv2.FONT_HERSHEY_SIMPLEX, 6.0, 255, 18, cv2.LINE_AA)

    tensor, preview = preprocess_for_emnist(mask)
    assert tensor.shape == (1, 1, 28, 28)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0
    assert preview.shape == (28, 28)
    assert int(preview.max()) == 255


def test_preprocess_blank_canvas_raises():
    blank = np.zeros((480, 640), dtype=np.uint8)
    with pytest.raises(ValueError, match="empty"):
        preprocess_for_emnist(blank)

