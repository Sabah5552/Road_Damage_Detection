"""Convert RDD2022 (Pascal VOC XML) into YOLO format and make the splits.

RDD2022's own test images come without labels, so we split the labelled
training images into train / val / test ourselves (70 / 15 / 15).

Only the 4 main classes are kept: D00, D10, D20, D40. Other labels in the
XML files (e.g. D43, D44, Repair) are dropped.
"""
from __future__ import annotations

import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

CLASS_NAMES = ["D00", "D10", "D20", "D40"]
CLASS_ID = {c: i for i, c in enumerate(CLASS_NAMES)}


def find_pairs(country_dir: Path):
    """Return (image_path, xml_path) pairs for every labelled image."""
    images = {p.stem: p for p in Path(country_dir).rglob("*.jpg")}
    return [(images[x.stem], x) for x in sorted(Path(country_dir).rglob("*.xml")) if x.stem in images]


def voc_to_yolo(xml_path: Path):
    """Parse one VOC file. Returns (lines, Counter of classes kept)."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = float(size.find("width").text)
    h = float(size.find("height").text)
    lines, counts = [], Counter()
    if w <= 0 or h <= 0:
        return lines, counts
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in CLASS_ID:
            continue
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 2 or y2 - y1 < 2:      # drop broken, near-empty boxes
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{CLASS_ID[name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        counts[name] += 1
    return lines, counts


def _write(pairs, out_dir: Path, split: str, prefix: str):
    img_dir, lbl_dir = out_dir / split / "images", out_dir / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    for img, xml in pairs:
        lines, c = voc_to_yolo(xml)
        counts.update(c)
        name = f"{prefix}_{img.stem}"
        shutil.copy2(img, img_dir / f"{name}.jpg")
        (lbl_dir / f"{name}.txt").write_text("\n".join(lines))
    return counts


def build(country_dir: Path, out_dir: Path, prefix: str, splits=(0.70, 0.15, 0.15),
          max_images: int | None = None, only_train: bool = False, seed: int = 42):
    """Convert one country. Returns a dict of per-split class counts."""
    pairs = find_pairs(Path(country_dir))
    random.Random(seed).shuffle(pairs)
    if max_images:
        pairs = pairs[:max_images]
    if only_train:  # extra data (e.g. Japan for Model C) goes into train only
        return {"train": _write(pairs, out_dir, "train", prefix), "n_images": len(pairs)}
    n = len(pairs)
    n_tr, n_va = int(n * splits[0]), int(n * splits[1])
    parts = {"train": pairs[:n_tr], "val": pairs[n_tr:n_tr + n_va], "test": pairs[n_tr + n_va:]}
    stats = {k: _write(v, out_dir, k, prefix) for k, v in parts.items()}
    stats["n_images"] = n
    return stats


def write_yaml(path: Path, train_dirs, val_dir, test_dir):
    train = "\n".join(f"  - {d}" for d in train_dirs)
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASS_NAMES))
    path.write_text(f"train:\n{train}\nval: {val_dir}\ntest: {test_dir}\nnames:\n{names}\n")
    return path
