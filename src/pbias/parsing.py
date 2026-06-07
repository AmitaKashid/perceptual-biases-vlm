from __future__ import annotations

import re


def normalize_answer(raw: str) -> str:
    """Map free-form model text to the benchmark's compact label space."""
    text = raw.strip().lower()
    text = text.replace("segment", "").replace("circle", "").replace("patch", "")
    text = re.sub(r"[^a-z0-9\s_-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if re.fullmatch(r"\d+", text):
        return text
    if any(token in text for token in ["same", "equal", "neither", "no difference", "identical"]):
        return "same"
    if "left" in text and any(token in text for token in ["long", "large", "bigger"]):
        if "center" in text or "circle" in text:
            return "center_left_larger"
        return "left_longer"
    if "right" in text and any(token in text for token in ["long", "large", "bigger"]):
        if "center" in text or "circle" in text:
            return "center_right_larger"
        return "right_longer"
    if "top" in text and any(token in text for token in ["long", "large", "bigger"]):
        return "top_larger"
    if "bottom" in text and any(token in text for token in ["long", "large", "bigger"]):
        return "bottom_larger"
    if "a" == text or text.startswith("a "):
        return "left_longer"
    if "b" == text or text.startswith("b "):
        return "right_longer"
    if "similarity" in text or "similar" in text or "appearance" in text:
        return "grouped_by_similarity"
    if "proximity" in text or "closeness" in text or "close" in text:
        return "grouped_by_proximity"
    if "brighter" in text and "left" in text:
        return "left_brighter"
    if "brighter" in text and "right" in text:
        return "right_brighter"
    return text.replace(" ", "_")[:80] or "unparsed"
