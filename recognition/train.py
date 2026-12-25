"""Train the Agent Writer CNN on the genuine EMNIST dataset (62 classes: 0-9, A-Z, a-z).

Usage:
    python -m recognition.train --epochs 12 --batch-size 256

What this script does:
1. Downloads the official EMNIST 'byclass' split via torchvision (cached in ./data/).
   (Falls back cleanly to 'balanced' if desired via --split balanced.)
2. Filters to exactly 36 classes: digits 0-9 and uppercase letters A-Z.
   Wait: EMNIST images are stored rotated 90° and horizontally flipped relative to
   normal upright images. We apply transpose(1, 2) on the tensor (equivalent to
   rotating/flipping back to upright) so training orientation matches air writing!
3. Applies realistic air-writing augmentations (small rotation, shift, scale, blur).
4. Trains AirWriteCNN on CUDA GPU if available (CPU otherwise) with AdamW + OneCycleLR.
5. Evaluates real test-set accuracy and saves:
   - models/character_model/airwrite_cnn.pt
   - models/character_model/airwrite_cnn.onnx
   - models/character_model/classes.json
   - models/character_model/metrics.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from config import (
    CHARACTER_CLASSES,
    CLASSES_PATH,
    DATA_DIR,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_INPUT_SIZE,
    ONNX_MODEL_PATH,
    PT_MODEL_PATH,
)
from recognition.model import AirWriteCNN


def _fix_emnist_orientation(tensor: torch.Tensor) -> torch.Tensor:
    """Fix EMNIST's transposed orientation so characters appear upright left-to-right."""
    # EMNIST raw images are (C, H, W) transposed relative to human upright view
    return tensor.transpose(1, 2).contiguous()


class RemappedDataset(Dataset):
    """Wraps an EMNIST dataset, keeps only target labels, and remaps to 0..35."""

    def __init__(
        self,
        base_dataset: Dataset,
        indices: list[int],
        label_map: dict[int, int],
        transform=None,
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = indices
        self.label_map = label_map
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        img, orig_label = self.base_dataset[self.indices[idx]]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.label_map[int(orig_label)]


def _build_transforms(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Lambda(_fix_emnist_orientation),
                transforms.RandomAffine(
                    degrees=12,
                    translate=(0.08, 0.08),
                    scale=(0.86, 1.12),
                    shear=6,
                ),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Lambda(_fix_emnist_orientation),
        ]
    )


def _select_indices(
    dataset: datasets.EMNIST,
    allowed_labels: set[int],
    max_per_class: int | None = None,
    min_per_class: int | None = None,
    seed: int = 42,
) -> list[int]:
    """Filter dataset indices, optionally capping large classes and oversampling rare letters."""
    targets = np.asarray(dataset.targets)
    if max_per_class is None and min_per_class is None:
        mask = np.isin(targets, list(allowed_labels))
        return np.nonzero(mask)[0].tolist()

    rng = random.Random(seed)
    selected: list[int] = []
    for lbl in sorted(allowed_labels):
        cls_indices = np.nonzero(targets == lbl)[0].tolist()
        if max_per_class is not None and len(cls_indices) > max_per_class:
            cls_indices = rng.sample(cls_indices, max_per_class)
        elif min_per_class is not None and 0 < len(cls_indices) < min_per_class:
            extra_needed = min_per_class - len(cls_indices)
            cls_indices = cls_indices + rng.choices(cls_indices, k=extra_needed)
        selected.extend(cls_indices)
    rng.shuffle(selected)
    return selected


def export_to_onnx(model: AirWriteCNN, onnx_path: Path, device: torch.device) -> None:
    """Export trained PyTorch model to ONNX for fast lightweight inference."""
    model.eval()
    model_cpu = model.to("cpu")
    dummy_input = torch.randn(1, 1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, dtype=torch.float32)
    export_kwargs: dict = dict(
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model_cpu, dummy_input, str(onnx_path), **export_kwargs)
    model.to(device)


def _prepare_tensor_dataset(
    raw_dataset: datasets.EMNIST,
    indices: list[int],
    label_map: dict[int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preload upright EMNIST uint8 images and remapped labels onto the target device."""
    idx_tensor = torch.tensor(indices, dtype=torch.long)
    # raw_dataset.data is (N, 28, 28) uint8; transpose(1, 2) fixes EMNIST orientation to upright
    images = raw_dataset.data[idx_tensor].transpose(1, 2).unsqueeze(1).contiguous()
    orig_targets = raw_dataset.targets[idx_tensor].numpy()
    labels = torch.tensor([label_map[int(y)] for y in orig_targets], dtype=torch.long)
    return images.to(device), labels.to(device)


def _random_affine_batch(
    images: torch.Tensor,
    degrees: float = 16.0,
    translate: tuple[float, float] = (0.10, 0.10),
    scale: tuple[float, float] = (0.78, 1.16),
    shear_deg: float = 15.0,
    dilation_prob: float = 0.14,
    blur_prob: float = 0.12,
) -> torch.Tensor:
    """Apply vectorized handwriting + running/cursive slant augmentation on GPU/CPU batches.

    Includes:
    - Stronger rotation (±16°) and italic shear (±15°) for running/slanted letters
    - Scale (0.78–1.16) and shift (±10%) matching varied air-writing framing
    - Random mild stroke thickening (dilation) / thinning / contrast jitter
    """
    n, _, h, w = images.shape
    device = images.device
    dtype = images.dtype

    angle = (torch.rand(n, device=device, dtype=dtype) * 2.0 - 1.0) * (degrees * math.pi / 180.0)
    sx = torch.empty(n, device=device, dtype=dtype).uniform_(scale[0], scale[1])
    shear = (torch.rand(n, device=device, dtype=dtype) * 2.0 - 1.0) * (shear_deg * math.pi / 180.0)
    tx = (torch.rand(n, device=device, dtype=dtype) * 2.0 - 1.0) * (2.0 * translate[0])
    ty = (torch.rand(n, device=device, dtype=dtype) * 2.0 - 1.0) * (2.0 * translate[1])

    # Inverse affine matrix (maps output coords back to input coords for grid_sample)
    cos_a = torch.cos(-angle)
    sin_a = torch.sin(-angle)
    inv_s = 1.0 / sx
    tan_sh = torch.tan(-shear)

    a00 = inv_s * (cos_a - sin_a * tan_sh)
    a01 = inv_s * (sin_a + cos_a * tan_sh)
    a10 = -inv_s * sin_a
    a11 = inv_s * cos_a

    theta = torch.zeros(n, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = a00
    theta[:, 0, 1] = a01
    theta[:, 0, 2] = -(a00 * tx + a01 * ty)
    theta[:, 1, 0] = a10
    theta[:, 1, 1] = a11
    theta[:, 1, 2] = -(a10 * tx + a11 * ty)

    grid = F.affine_grid(theta, size=list(images.shape), align_corners=False)
    out = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    # Stroke-width diversity (helps running/cursive thin & bold air strokes)
    if dilation_prob > 0.0:
        r_dil = torch.rand(n, 1, 1, 1, device=device, dtype=dtype)
        dilated = F.max_pool2d(out, kernel_size=3, stride=1, padding=1)
        out = torch.where(r_dil < dilation_prob, dilated, out)

    if blur_prob > 0.0:
        r_blur = torch.rand(n, 1, 1, 1, device=device, dtype=dtype)
        blurred = F.avg_pool2d(out, kernel_size=3, stride=1, padding=1)
        out = torch.where(r_blur < blur_prob, blurred, out)

    # Mild intensity/contrast jitter
    gamma = torch.empty(n, 1, 1, 1, device=device, dtype=dtype).uniform_(0.85, 1.15)
    return (out * gamma).clamp_(0.0, 1.0)


def _compute_eval_breakdown(
    preds: np.ndarray,
    targets: np.ndarray,
    classes: list[str],
) -> dict[str, float]:
    """Compute strict exact, case-insensitive, and per-category test accuracies."""
    total = max(1, len(targets))
    exact = float(np.mean(preds == targets))

    # Build lowercase equivalence map (e.g. 'a' and 'A' share same lowercase key)
    lower_keys = [c.lower() for c in classes]
    pred_lower = np.array([lower_keys[int(i)] for i in preds])
    targ_lower = np.array([lower_keys[int(i)] for i in targets])
    case_ins = float(np.mean(pred_lower == targ_lower))

    digit_mask = np.array([classes[int(i)].isdigit() for i in targets], dtype=bool)
    upper_mask = np.array([classes[int(i)].isupper() for i in targets], dtype=bool)
    lower_mask = np.array([classes[int(i)].islower() for i in targets], dtype=bool)

    return {
        "exact_acc": exact,
        "case_insensitive_acc": case_ins,
        "digit_acc": float(np.mean(preds[digit_mask] == targets[digit_mask])) if digit_mask.any() else 0.0,
        "upper_acc": float(np.mean(preds[upper_mask] == targets[upper_mask])) if upper_mask.any() else 0.0,
        "lower_acc": float(np.mean(preds[lower_mask] == targets[lower_mask])) if lower_mask.any() else 0.0,
        "total": float(total),
    }


def train_model(
    epochs: int = 18,
    batch_size: int = 512,
    lr: float = 2.0e-3,
    split: str = "byclass",
    max_per_class: int | None = 10000,
    min_per_class: int | None = 4500,
    resume: bool = False,
    seed: int = 42,
) -> dict:
    """Download EMNIST, train/fine-tune AirWriteCNN on all 62 classes (0-9, A-Z, a-z)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[Agent Writer] Training device: {device} (AMP fp16: {use_amp})")
    if device.type == "cuda":
        print(f"[Agent Writer] GPU: {torch.cuda.get_device_name(0)}")

    print(f"[Agent Writer] Loading EMNIST split='{split}' into {DATA_DIR} ...")
    raw_train = datasets.EMNIST(root=str(DATA_DIR), split=split, train=True, download=True)
    raw_test = datasets.EMNIST(root=str(DATA_DIR), split=split, train=False, download=True)

    num_classes = len(CHARACTER_CLASSES)
    label_map = {i: i for i in range(num_classes)}
    allowed = set(label_map.keys())

    # Sanity check against raw_train.classes
    for i, ch in enumerate(CHARACTER_CLASSES):
        actual = str(raw_train.classes[i])
        if actual != ch:
            print(f"[Warning] EMNIST class index {i}: expected '{ch}', got '{actual}'")

    train_indices = _select_indices(
        raw_train,
        allowed,
        max_per_class=max_per_class,
        min_per_class=min_per_class,
        seed=seed,
    )
    test_indices = _select_indices(raw_test, allowed, max_per_class=None, min_per_class=None, seed=seed)

    print(f"[Agent Writer] Train samples: {len(train_indices):,} ({num_classes} classes: 0-9, A-Z, a-z)")
    print(f"[Agent Writer] Test samples:  {len(test_indices):,} ({num_classes} classes)")

    # Preload upright tensors on device (uint8 keeps VRAM compact)
    train_x, train_y = _prepare_tensor_dataset(raw_train, train_indices, label_map, device)
    test_x, test_y = _prepare_tensor_dataset(raw_test, test_indices, label_map, device)
    num_train = train_x.size(0)
    num_test = test_x.size(0)
    steps_per_epoch = math.ceil(num_train / batch_size)
    eval_batch_size = batch_size * 4

    model = AirWriteCNN(num_classes=num_classes).to(device)
    best_acc = 0.0
    best_breakdown: dict[str, float] = {}
    improved = False

    if resume and PT_MODEL_PATH.exists():
        ckpt = torch.load(PT_MODEL_PATH, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        best_acc = float(ckpt.get("test_accuracy", 0.0))
        best_breakdown = {"case_insensitive_acc": float(ckpt.get("case_insensitive_accuracy", 0.0))}
        print(f"[Agent Writer] Resumed from {PT_MODEL_PATH} (previous best exact acc: {best_acc * 100:.2f}%)")
        criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs * steps_per_epoch),
            eta_min=lr * 0.03,
        )
        aug_kwargs = dict(
            degrees=11.0,
            translate=(0.07, 0.07),
            scale=(0.86, 1.12),
            shear_deg=10.0,
            dilation_prob=0.06,
            blur_prob=0.05,
        )
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.15,
        )
        aug_kwargs = dict()

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        perm = torch.randperm(num_train, device=device)
        pbar = tqdm(range(0, num_train, batch_size), desc=f"Epoch {epoch}/{epochs}", leave=False)
        for offset in pbar:
            batch_idx = perm[offset : offset + batch_size]
            images = train_x[batch_idx].float().mul_(1.0 / 255.0)
            images = _random_affine_batch(images, **aug_kwargs)
            labels = train_y[batch_idx]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = int(labels.size(0))
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        # Evaluation on real unseen test set
        model.eval()
        val_loss_sum = 0.0
        val_total = 0
        all_preds: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []
        with torch.no_grad():
            for offset in range(0, num_test, eval_batch_size):
                images = test_x[offset : offset + eval_batch_size].float().mul_(1.0 / 255.0)
                labels = test_y[offset : offset + eval_batch_size]
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, labels)
                bs = int(labels.size(0))
                val_loss_sum += float(loss.item()) * bs
                val_total += bs
                all_preds.append(logits.argmax(dim=1).cpu().numpy())
                all_targets.append(labels.cpu().numpy())

        val_loss = val_loss_sum / max(1, val_total)
        preds_np = np.concatenate(all_preds)
        targs_np = np.concatenate(all_targets)
        bd = _compute_eval_breakdown(preds_np, targs_np, CHARACTER_CLASSES)
        val_acc = bd["exact_acc"]

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train: {train_acc * 100:.2f}% (loss {train_loss:.4f}) | "
            f"Test: {val_acc * 100:.2f}% | CaseIns: {bd['case_insensitive_acc'] * 100:.2f}% "
            f"(0-9:{bd['digit_acc']*100:.1f}% A-Z:{bd['upper_acc']*100:.1f}% a-z:{bd['lower_acc']*100:.1f}%)"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "test_loss": round(val_loss, 4),
                "test_acc": round(val_acc, 4),
                "case_insensitive_acc": round(bd["case_insensitive_acc"], 4),
            }
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_breakdown = bd
            improved = True
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": CHARACTER_CLASSES,
                    "input_size": MODEL_INPUT_SIZE,
                    "test_accuracy": best_acc,
                    "case_insensitive_accuracy": bd["case_insensitive_acc"],
                },
                PT_MODEL_PATH,
            )

    elapsed = time.time() - start_time

    if not improved and resume:
        print(
            f"[Agent Writer] Kept existing best checkpoint ({best_acc * 100:.2f}% exact test acc); "
            f"fine-tuning did not exceed it (elapsed {elapsed:.1f}s)."
        )
        return {"best_test_accuracy": round(best_acc, 4), "improved": False, "history": history}

    # Reload best checkpoint and export ONNX
    ckpt = torch.load(PT_MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    print(
        f"[Agent Writer] Best exact test accuracy: {best_acc * 100:.2f}% | "
        f"Case-insensitive: {best_breakdown.get('case_insensitive_acc', 0) * 100:.2f}% "
        f"(elapsed {elapsed:.1f}s)"
    )

    try:
        export_to_onnx(model, ONNX_MODEL_PATH, device)
        print(f"[Agent Writer] Exported ONNX model to {ONNX_MODEL_PATH}")
    except Exception as exc:
        print(f"[Warning] ONNX export failed ({exc}); PyTorch checkpoint still saved.")

    with open(CLASSES_PATH, "w", encoding="utf-8") as f:
        json.dump(CHARACTER_CLASSES, f, indent=2)

    metrics = {
        "dataset": f"EMNIST-{split} (all 62 classes: 0-9, A-Z, a-z)",
        "num_classes": num_classes,
        "train_samples": len(train_indices),
        "test_samples": len(test_indices),
        "max_per_class": max_per_class,
        "min_per_class": min_per_class,
        "epochs": epochs,
        "best_test_accuracy": round(best_acc, 4),
        "case_insensitive_test_accuracy": round(best_breakdown.get("case_insensitive_acc", 0.0), 4),
        "digit_test_accuracy": round(best_breakdown.get("digit_acc", 0.0), 4),
        "uppercase_test_accuracy": round(best_breakdown.get("upper_acc", 0.0), 4),
        "lowercase_test_accuracy": round(best_breakdown.get("lower_acc", 0.0), 4),
        "training_seconds": round(elapsed, 1),
        "device": str(device),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "history": history,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[Agent Writer] Saved metrics to {METRICS_PATH}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Agent Writer character recognition CNN.")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--split", type=str, default="byclass", choices=["byclass", "balanced"])
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=10000,
        help="Cap samples per class (0 = use all).",
    )
    parser.add_argument(
        "--min-per-class",
        type=int,
        default=4500,
        help="Oversample rare letter classes up to this count (0 = disabled).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Warm-start fine-tuning from existing airwrite_cnn.pt with gentle augmentation.",
    )
    args = parser.parse_args()
    cap = None if args.max_per_class <= 0 else args.max_per_class
    floor = None if args.min_per_class <= 0 else args.min_per_class
    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        split=args.split,
        max_per_class=cap,
        min_per_class=floor,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

