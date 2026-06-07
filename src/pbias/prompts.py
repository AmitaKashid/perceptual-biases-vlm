from __future__ import annotations

from pbias.schemas import Stimulus

_PROMPTS = {
    "relative_length": [
        "Look carefully at the image. Are A and B the same length, or is one longer? Answer with one short label only.",
        "Compare the two marked line segments. Which segment is physically longer: A, B, or neither?",
        "Ignore visual impressions if needed and judge the actual geometry. Are the marked segments equal or different?",
    ],
    "relative_size": [
        "Compare the two central circles only. Are they the same size, or is one larger? Answer briefly.",
        "Which center circle is physically larger: A, B, or neither?",
        "Focus only on the filled center circles, not the surrounding circles. State whether they are equal or different.",
    ],
    "relative_brightness": [
        "Compare the two small square patches A and B. Are they equally bright, or is one brighter?",
        "Which target patch has the higher actual brightness: A, B, or neither?",
        "Ignore the backgrounds and judge the pixel-like brightness of the two patches. What is the answer?",
    ],
    "grouping_rule": [
        "What grouping cue best explains the marked objects: proximity or similarity? Answer with one label.",
        "Do the objects mainly group by closeness or by shared appearance?",
        "Inspect the arrangement and select the stronger grouping rule requested by the marked region.",
    ],
    "count_objects": [
        "Count the visible dark circular objects. Return only the number.",
        "How many dark round objects are present in the image? Answer with a single integer.",
        "Carefully count the circles, including partially occluded ones when visible. What is the count?",
    ],
}


def prompts_for(stimulus: Stimulus) -> list[str]:
    return _PROMPTS[stimulus.question_family]
