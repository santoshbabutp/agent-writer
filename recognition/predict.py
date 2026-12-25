"""Inference wrapper for Agent Writer character recognition (ONNX Runtime / PyTorch)."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import (
    CHARACTER_CLASSES,
    CLASSES_PATH,
    METRICS_PATH,
    ONNX_MODEL_PATH,
    PT_MODEL_PATH,
    TOP_K_PREDICTIONS,
)
from recognition.preprocess import preprocess_for_emnist

logger = logging.getLogger(__name__)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _encode_preview_png(preview_28x28: np.ndarray) -> str:
    """Upscale the 28x28 CNN input to 112x112 with nearest neighbor for crisp UI display."""
    upscaled = cv2.resize(preview_28x28, (112, 112), interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", upscaled)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class CharacterRecognizer:
    """Loads the trained EMNIST CNN (ONNX preferred, PyTorch fallback) for inference."""

    def __init__(
        self,
        onnx_path: Path = ONNX_MODEL_PATH,
        pt_path: Path = PT_MODEL_PATH,
        classes_path: Path = CLASSES_PATH,
        metrics_path: Path = METRICS_PATH,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.pt_path = Path(pt_path)
        self.classes_path = Path(classes_path)
        self.metrics_path = Path(metrics_path)

        self.classes: list[str] = list(CHARACTER_CLASSES)
        self.metrics: dict[str, Any] = {}
        self.backend: str | None = None
        self._ort_session = None
        self._torch_model = None
        self._load_error: str | None = None

        self.reload()

    @property
    def is_ready(self) -> bool:
        return self._ort_session is not None or self._torch_model is not None

    def get_status(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready,
            "backend": self.backend,
            "num_classes": len(self.classes),
            "classes": "".join(self.classes),
            "test_accuracy": self.metrics.get("best_test_accuracy"),
            "dataset": self.metrics.get("dataset"),
            "error": self._load_error,
        }

    def reload(self) -> bool:
        """Attempt to load the trained model from disk without crashing if missing."""
        self._ort_session = None
        self._torch_model = None
        self.backend = None
        self._load_error = None

        if self.classes_path.exists():
            try:
                with open(self.classes_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, list) and len(loaded) > 0:
                        self.classes = [str(c) for c in loaded]
            except Exception as exc:
                logger.warning("Failed to read classes.json: %s", exc)

        if self.metrics_path.exists():
            try:
                with open(self.metrics_path, "r", encoding="utf-8") as f:
                    self.metrics = json.load(f)
            except Exception as exc:
                logger.warning("Failed to read metrics.json: %s", exc)

        # 1) Try ONNX Runtime first (fastest, lightest CPU inference)
        if self.onnx_path.exists():
            try:
                import onnxruntime as ort

                self._ort_session = ort.InferenceSession(
                    str(self.onnx_path),
                    providers=["CPUExecutionProvider"],
                )
                self.backend = "onnxruntime"
                logger.info("Loaded Agent Writer CNN via ONNX Runtime: %s", self.onnx_path)
                return True
            except Exception as exc:
                logger.warning("ONNX load failed (%s); trying PyTorch fallback.", exc)

        # 2) Fallback to PyTorch checkpoint
        if self.pt_path.exists():
            try:
                import torch
                from recognition.model import AirWriteCNN

                ckpt = torch.load(self.pt_path, map_location="cpu", weights_only=True)
                model = AirWriteCNN(num_classes=len(self.classes))
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()
                self._torch_model = model
                self.backend = "pytorch"
                logger.info("Loaded Agent Writer CNN via PyTorch: %s", self.pt_path)
                return True
            except Exception as exc:
                self._load_error = f"Failed to load PyTorch checkpoint: {exc}"
                logger.error(self._load_error)
                return False

        self._load_error = (
            "Character recognition model not found. "
            "Run `python -m recognition.train` to train the genuine EMNIST CNN model."
        )
        return False

    def predict(
        self,
        ink_mask: np.ndarray,
        char_filter: str = "all",
        top_k: int = TOP_K_PREDICTIONS,
    ) -> dict[str, Any]:
        """Predict the drawn character from a white-on-black ink mask.

        Args:
            ink_mask: Grayscale numpy array (white strokes on black background).
            char_filter: 'all' (0-9, A-Z), 'letters' (A-Z only), or 'digits' (0-9 only).
            top_k: Number of top candidate predictions to return.
        """
        if not self.is_ready:
            raise RuntimeError(
                self._load_error
                or "Model is not loaded. Run `python -m recognition.train` first."
            )

        tensor, preview_28 = preprocess_for_emnist(ink_mask)

        if self._ort_session is not None:
            input_name = self._ort_session.get_inputs()[0].name
            logits = self._ort_session.run(None, {input_name: tensor})[0][0]
        else:
            import torch

            with torch.no_grad():
                logits = (
                    self._torch_model(torch.from_numpy(tensor)).cpu().numpy()[0]
                )

        # Optional mode filter helps distinguish visually identical pairs (0/O/o, 1/I/l, 5/S/s, C/c, etc.)
        probs = _softmax(logits.astype(np.float64))
        if char_filter == "uppercase":
            mask = np.array([c.isupper() for c in self.classes], dtype=bool)
            probs = probs * mask
            if probs.sum() > 0:
                probs /= probs.sum()
        elif char_filter == "lowercase":
            mask = np.array([c.islower() for c in self.classes], dtype=bool)
            probs = probs * mask
            if probs.sum() > 0:
                probs /= probs.sum()
        elif char_filter == "letters":
            mask = np.array([c.isalpha() for c in self.classes], dtype=bool)
            probs = probs * mask
            if probs.sum() > 0:
                probs /= probs.sum()
        elif char_filter == "digits":
            mask = np.array([c.isdigit() for c in self.classes], dtype=bool)
            probs = probs * mask
            if probs.sum() > 0:
                probs /= probs.sum()

        top_indices = np.argsort(probs)[::-1][: max(1, min(top_k, len(self.classes)))]
        top_predictions = [
            {
                "char": self.classes[int(i)],
                "confidence": round(float(probs[int(i)]), 4),
            }
            for i in top_indices
        ]

        best = top_predictions[0]
        return {
            "char": best["char"],
            "confidence": best["confidence"],
            "top_predictions": top_predictions,
            "preview_image": _encode_preview_png(preview_28),
            "backend": self.backend,
            "filter": char_filter,
        }

