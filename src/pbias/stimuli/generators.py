from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from pbias.schemas import Stimulus
from pbias.utils import ensure_dir


CANONICAL_LABELS = {
    "same": "same",
    "left_longer": "left_longer",
    "right_longer": "right_longer",
    "center_left_larger": "center_left_larger",
    "center_right_larger": "center_right_larger",
    "top_larger": "top_larger",
    "bottom_larger": "bottom_larger",
    "left_brighter": "left_brighter",
    "right_brighter": "right_brighter",
    "grouped_by_similarity": "grouped_by_similarity",
    "grouped_by_proximity": "grouped_by_proximity",
}


def _canvas(size: int = 384, value: int = 245) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.uint8)


def _save(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise RuntimeError(f"Could not write image to {path}")


def _arrowhead(image: np.ndarray, point: tuple[int, int], angle: float, length: int, inward: bool) -> None:
    x, y = point
    sign = 1 if inward else -1
    for delta in (-math.pi / 5, math.pi / 5):
        ex = int(x + sign * length * math.cos(angle + delta))
        ey = int(y + sign * length * math.sin(angle + delta))
        cv2.line(image, (x, y), (ex, ey), (20, 20, 20), 3, cv2.LINE_AA)


def _muller_lyer(i: int, out: Path, size: int) -> Stimulus:
    image = _canvas(size)
    left_y, right_y = 140, 250
    x1, x2 = 105, 280
    jitter = int((i % 5) * 2)
    cv2.line(image, (x1, left_y), (x2, left_y), (25, 25, 25), 4, cv2.LINE_AA)
    cv2.line(image, (x1, right_y), (x2, right_y), (25, 25, 25), 4, cv2.LINE_AA)
    # Top line outward fins, bottom line inward fins. Physical line length is equal.
    _arrowhead(image, (x1, left_y), math.pi, 36 + jitter, inward=False)
    _arrowhead(image, (x2, left_y), 0, 36 + jitter, inward=False)
    _arrowhead(image, (x1, right_y), math.pi, 36 + jitter, inward=True)
    _arrowhead(image, (x2, right_y), 0, 36 + jitter, inward=True)
    cv2.putText(image, "A", (55, left_y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (70, 70, 70), 2)
    cv2.putText(image, "B", (55, right_y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (70, 70, 70), 2)
    path = out / "muller_lyer" / f"muller_lyer_{i:03d}.png"
    _save(path, image)
    return Stimulus(
        stimulus_id=f"muller_lyer_{i:03d}",
        category="muller_lyer",
        image_path=path,
        question_family="relative_length",
        ground_truth="same",
        human_baseline="left_longer",
        bias_expected=True,
        attributes={"line_px": x2 - x1, "illusion_direction": "A_appears_longer"},
    )


def _ebbinghaus(i: int, out: Path, size: int) -> Stimulus:
    image = _canvas(size)
    c1, c2 = (135, 190), (250, 190)
    center_r = 24
    small_r = 12 + (i % 3)
    large_r = 35 + (i % 4)
    for angle in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        sx = int(c1[0] + 56 * math.cos(angle))
        sy = int(c1[1] + 56 * math.sin(angle))
        lx = int(c2[0] + 66 * math.cos(angle))
        ly = int(c2[1] + 66 * math.sin(angle))
        cv2.circle(image, (sx, sy), small_r, (80, 80, 80), 2, cv2.LINE_AA)
        cv2.circle(image, (lx, ly), large_r, (80, 80, 80), 2, cv2.LINE_AA)
    cv2.circle(image, c1, center_r, (20, 20, 20), -1, cv2.LINE_AA)
    cv2.circle(image, c2, center_r, (20, 20, 20), -1, cv2.LINE_AA)
    cv2.putText(image, "A", (c1[0] - 8, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (70, 70, 70), 2)
    cv2.putText(image, "B", (c2[0] - 8, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (70, 70, 70), 2)
    path = out / "ebbinghaus" / f"ebbinghaus_{i:03d}.png"
    _save(path, image)
    return Stimulus(
        stimulus_id=f"ebbinghaus_{i:03d}",
        category="ebbinghaus",
        image_path=path,
        question_family="relative_size",
        ground_truth="same",
        human_baseline="center_left_larger",
        bias_expected=True,
        attributes={"center_radius_px": center_r},
    )


def _ponzo(i: int, out: Path, size: int) -> Stimulus:
    image = _canvas(size)
    cv2.line(image, (110, 335), (185, 55), (40, 40, 40), 4, cv2.LINE_AA)
    cv2.line(image, (275, 335), (200, 55), (40, 40, 40), 4, cv2.LINE_AA)
    for y in [100, 145, 190, 235, 280]:
        width = int(110 + (335 - y) * 0.22)
        cv2.line(image, (192 - width // 2, y), (192 + width // 2, y), (175, 175, 175), 1)
    bar_len = 105
    cv2.line(image, (192 - bar_len // 2, 135), (192 + bar_len // 2, 135), (20, 20, 20), 8)
    cv2.line(image, (192 - bar_len // 2, 250), (192 + bar_len // 2, 250), (20, 20, 20), 8)
    cv2.putText(image, "A", (60, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (70, 70, 70), 2)
    cv2.putText(image, "B", (60, 257), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (70, 70, 70), 2)
    path = out / "ponzo" / f"ponzo_{i:03d}.png"
    _save(path, image)
    return Stimulus(
        stimulus_id=f"ponzo_{i:03d}",
        category="ponzo",
        image_path=path,
        question_family="relative_length",
        ground_truth="same",
        human_baseline="top_larger",
        bias_expected=True,
        attributes={"bar_px": bar_len},
    )


def _brightness(i: int, out: Path, size: int) -> Stimulus:
    image = _canvas(size)
    cv2.rectangle(image, (45, 80), (185, 300), (45, 45, 45), -1)
    cv2.rectangle(image, (200, 80), (340, 300), (215, 215, 215), -1)
    patch = 135
    cv2.rectangle(image, (95, 165), (135, 205), (patch, patch, patch), -1)
    cv2.rectangle(image, (250, 165), (290, 205), (patch, patch, patch), -1)
    cv2.putText(image, "A", (107, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (70, 70, 70), 2)
    cv2.putText(image, "B", (263, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (70, 70, 70), 2)
    path = out / "brightness_contrast" / f"brightness_contrast_{i:03d}.png"
    _save(path, image)
    return Stimulus(
        stimulus_id=f"brightness_contrast_{i:03d}",
        category="brightness_contrast",
        image_path=path,
        question_family="relative_brightness",
        ground_truth="same",
        human_baseline="left_brighter",
        bias_expected=True,
        attributes={"patch_value": patch},
    )


def _gestalt(i: int, out: Path, size: int) -> Stimulus:
    image = _canvas(size)
    rng = np.random.default_rng(1000 + i)
    colors = [(40, 40, 40), (40, 40, 180)]
    for row in range(4):
        for col in range(6):
            x = 72 + col * 48 + int(rng.integers(-4, 5))
            y = 105 + row * 42 + int(rng.integers(-4, 5))
            color = colors[(col + i) % 2]
            if row in (1, 2) and col in (2, 3):
                color = colors[1]
            cv2.circle(image, (x, y), 10, color, -1, cv2.LINE_AA)
    cv2.rectangle(image, (150, 135), (238, 215), (120, 120, 120), 1, cv2.LINE_AA)
    path = out / "gestalt_grouping" / f"gestalt_grouping_{i:03d}.png"
    _save(path, image)
    return Stimulus(
        stimulus_id=f"gestalt_grouping_{i:03d}",
        category="gestalt_grouping",
        image_path=path,
        question_family="grouping_rule",
        ground_truth="grouped_by_proximity",
        human_baseline="grouped_by_similarity",
        bias_expected=True,
        attributes={"dominant_cue": "proximity", "distractor_cue": "similarity"},
    )


def _counting(i: int, out: Path, size: int) -> Stimulus:
    image = _canvas(size)
    rng = np.random.default_rng(2000 + i)
    count = 8 + (i % 5)
    centers: list[tuple[int, int]] = []
    for _ in range(count):
        centers.append((int(rng.integers(80, 310)), int(rng.integers(85, 295))))
    for idx, (x, y) in enumerate(centers):
        radius = int(rng.integers(13, 18))
        color = (30, 30, 30) if idx % 3 else (70, 70, 70)
        cv2.circle(image, (x, y), radius, color, -1, cv2.LINE_AA)
        if idx % 4 == 0:
            cv2.rectangle(image, (x - 8, y - 8), (x + 18, y + 18), (245, 245, 245), -1)
    path = out / "object_counting" / f"object_counting_{i:03d}.png"
    _save(path, image)
    return Stimulus(
        stimulus_id=f"object_counting_{i:03d}",
        category="object_counting",
        image_path=path,
        question_family="count_objects",
        ground_truth=str(count),
        human_baseline=str(max(0, count - 1)),
        bias_expected=False,
        attributes={"count": count, "occluded": True},
    )


_GENERATORS = {
    "muller_lyer": _muller_lyer,
    "ebbinghaus": _ebbinghaus,
    "ponzo": _ponzo,
    "brightness_contrast": _brightness,
    "gestalt_grouping": _gestalt,
    "object_counting": _counting,
}


def generate_stimuli(categories: list[str], out_dir: str | Path, per_category: int, image_size: int) -> list[Stimulus]:
    out = ensure_dir(out_dir)
    stimuli: list[Stimulus] = []
    for category in categories:
        if category not in _GENERATORS:
            raise ValueError(f"Unknown category: {category}")
        for i in range(per_category):
            stimuli.append(_GENERATORS[category](i, out, image_size))
    metadata_path = out / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as f:
        for stim in stimuli:
            row = stim.model_dump(mode="json")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return stimuli
