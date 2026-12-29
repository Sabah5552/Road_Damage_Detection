"""Severity scoring and automatic road condition reports.

Turns YOLO detections into a severity score, an overall condition rating
(Good / Fair / Poor / Severe) and a short plain-English report.

The weights and thresholds below are design choices for this project, not an
engineering standard. They are kept in one place so they are easy to change
and to explain in the report.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# RDD2022 classes, in the order used for training.
CLASS_NAMES = ["D00", "D10", "D20", "D40"]

# Readable names for each class.
READABLE = {
    "D00": "longitudinal crack",
    "D10": "transverse crack",
    "D20": "alligator crack",
    "D40": "pothole",
}

# How serious each type of damage is (potholes are the most dangerous).
TYPE_WEIGHT = {"D00": 1.0, "D10": 1.0, "D20": 2.0, "D40": 3.0}

# Size bands, as % of the image area covered by the bounding box.
SIZE_BANDS = [(1.0, "small", 1.0), (5.0, "medium", 2.0), (float("inf"), "large", 3.0)]

# Overall condition from the total score (upper limits, inclusive).
CONDITION_BANDS = [(0.0, "Good"), (3.0, "Fair"), (8.0, "Poor"), (float("inf"), "Severe")]

RECOMMENDATION = {
    "Good": "No action needed. Include in routine inspection.",
    "Fair": "Monitor, and schedule maintenance within 3 months.",
    "Poor": "Repair recommended within 30 days.",
    "Severe": "Urgent repair recommended. Consider warning drivers.",
}


@dataclass
class Defect:
    cls: str                 # class code, e.g. "D40"
    confidence: float
    box: tuple               # (x1, y1, x2, y2) in pixels
    area_pct: float          # box area as % of the image
    size: str                # small / medium / large
    score: float             # type weight x size factor

    @property
    def name(self) -> str:
        return READABLE.get(self.cls, self.cls)


@dataclass
class Assessment:
    defects: list = field(default_factory=list)
    total_score: float = 0.0
    condition: str = "Good"

    def counts(self) -> dict:
        out: dict = {}
        for d in self.defects:
            out[d.name] = out.get(d.name, 0) + 1
        return out

    @property
    def largest(self):
        return max(self.defects, key=lambda d: d.area_pct, default=None)


def size_band(area_pct: float):
    for limit, label, factor in SIZE_BANDS:
        if area_pct <= limit:
            return label, factor
    return SIZE_BANDS[-1][1], SIZE_BANDS[-1][2]


def condition_for(score: float) -> str:
    for limit, label in CONDITION_BANDS:
        if score <= limit:
            return label
    return CONDITION_BANDS[-1][1]


def assess(detections, image_w: int, image_h: int, min_conf: float = 0.25) -> Assessment:
    """detections: iterable of (class_code, confidence, (x1, y1, x2, y2))."""
    image_area = float(image_w * image_h)
    defects = []
    for cls, conf, box in detections:
        if conf < min_conf:
            continue
        x1, y1, x2, y2 = box
        area_pct = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1)) / image_area * 100
        size, factor = size_band(area_pct)
        score = TYPE_WEIGHT.get(cls, 1.0) * factor
        defects.append(Defect(cls, float(conf), tuple(box), round(area_pct, 2), size, score))
    total = round(sum(d.score for d in defects), 2)
    return Assessment(defects=defects, total_score=total, condition=condition_for(total))


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "es" if word.endswith("h") else "s")


def write_report(a: Assessment, road: str = "", city: str = "") -> str:
    place = ", ".join(p for p in (road.strip(), city.strip()) if p)
    title = "Road Condition Report" + (f": {place}" if place else "")
    lines = [title, ""]
    if not a.defects:
        lines.append("No road damage was detected in this image.")
    else:
        parts = [_plural(n, name) for name, n in sorted(a.counts().items(), key=lambda kv: -kv[1])]
        listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        lines.append(f"{_plural(len(a.defects), 'defect')} detected: {listed}.")
        big = a.largest
        lines.append(f"The largest is a {big.name} covering about {big.area_pct:.1f}% of the image.")
        severe = sum(1 for d in a.defects if d.size == "large")
        if severe:
            lines.append(f"{severe} of them {'is' if severe == 1 else 'are'} large.")
    lines.append(f"Overall condition: {a.condition} (severity score {a.total_score:g}).")
    lines.append(f"Recommendation: {RECOMMENDATION[a.condition]}")
    return "\n".join(lines)
