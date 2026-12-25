"""End-to-end verification of the trained Agent Writer CNN across all 62 classes (0-9, A-Z, a-z)."""

from __future__ import annotations

import cv2
import numpy as np

from config import CHARACTER_CLASSES
from recognition.predict import CharacterRecognizer


def main() -> int:
    rec = CharacterRecognizer()
    status = rec.get_status()
    print("Model status:", status)
    if not rec.is_ready:
        print("Model is not trained yet.")
        return 1

    font = cv2.FONT_HERSHEY_SIMPLEX
    total = len(CHARACTER_CLASSES)
    correct_exact = 0
    correct_top3 = 0
    correct_case_ins = 0
    correct_filtered = 0
    mismatches = []

    for ch in CHARACTER_CLASSES:
        canvas = np.zeros((480, 640), dtype=np.uint8)
        size = cv2.getTextSize(ch, font, 7.5, 20)[0]
        x = (640 - size[0]) // 2
        y = (480 + size[1]) // 2
        cv2.putText(canvas, ch, (x, y), font, 7.5, 255, 20, cv2.LINE_AA)

        result = rec.predict(canvas, char_filter="all", top_k=3)
        top_chars = [p["char"] for p in result["top_predictions"]]
        if result["char"] == ch:
            correct_exact += 1
        else:
            mismatches.append((ch, result["char"], result["confidence"], top_chars))
        if result["char"].lower() == ch.lower():
            correct_case_ins += 1
        if ch in top_chars:
            correct_top3 += 1

        flt = "digits" if ch.isdigit() else ("uppercase" if ch.isupper() else "lowercase")
        rf = rec.predict(canvas, char_filter=flt, top_k=3)
        if rf["char"] == ch:
            correct_filtered += 1

    print(f"\nClean Rendered Character Check ({total} classes: 0-9, A-Z, a-z):")
    print(f"  Unfiltered Top-1 Exact:   {correct_exact}/{total} ({correct_exact / total * 100:.1f}%)")
    print(f"  Unfiltered Case-Insens.:  {correct_case_ins}/{total} ({correct_case_ins / total * 100:.1f}%)")
    print(f"  Unfiltered Top-3 Hit:     {correct_top3}/{total} ({correct_top3 / total * 100:.1f}%)")
    print(f"  Mode-Filtered Exact:      {correct_filtered}/{total} ({correct_filtered / total * 100:.1f}%)")

    # Also test slanted / italic "running" style uppercase + lowercase letters
    slant_hits = 0
    slant_total = 0
    M = np.float32([[1, -0.24, 58], [0, 1, 0]])
    for ch in "ABCDEFGHKMNPRSTWabdefghijmnqrt":
        canvas = np.zeros((480, 640), dtype=np.uint8)
        size = cv2.getTextSize(ch, font, 7.0, 18)[0]
        x = (640 - size[0]) // 2
        y = (480 + size[1]) // 2
        cv2.putText(canvas, ch, (x, y), font, 7.0, 255, 18, cv2.LINE_AA)
        slanted = cv2.warpAffine(canvas, M, (640, 480))
        flt = "uppercase" if ch.isupper() else "lowercase"
        rs = rec.predict(slanted, char_filter=flt, top_k=3)
        slant_total += 1
        if rs["char"] == ch:
            slant_hits += 1
    print(f"  Slanted/Italic Check:     {slant_hits}/{slant_total} ({slant_hits / slant_total * 100:.1f}%)")

    if mismatches:
        print("\nUnfiltered mismatches (case-identical pairs like C/c, O/o, S/s, V/v, W/w, 0/O, 1/I/l are expected):")
        for exp, pred, conf, top3 in mismatches:
            print(f"  expected={exp} predicted={pred} ({conf * 100:.1f}%) top3={top3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
