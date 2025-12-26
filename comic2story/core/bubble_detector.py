from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
from ultralytics import YOLO

"""
Computer Vision module.
Responsible for detecting speech bubbles on comic pages.

This step is critical because OCR on the whole page
loses dialogue order and structure.
"""

@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

def _overlap(a: Box, b: Box, pad: int = 70) -> bool:
    ax1, ay1, ax2, ay2 = a.x1 - pad, a.y1 - pad, a.x2 + pad, a.y2 + pad
    bx1, by1, bx2, by2 = b.x1 - pad, b.y1 - pad, b.x2 + pad, b.y2 + pad
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)

def _panel_key(g: list[Box]) -> tuple[float, float]:
    return (min(b.y1 for b in g), min(b.x1 for b in g))

def _bubble_key(b: Box) -> tuple[float, float]:
    y_center = (b.y1 + b.y2) / 2
    return (y_center, b.x1)

# We use object detection instead of heuristics because
# speech bubbles vary significantly in shape and size.

class BubbleDetector:
    def __init__(self, weights_path: Path):
        self.model = YOLO(str(weights_path))

    def detect(self, image_bgr, conf: float = 0.55) -> list[Box]:
        h, w = image_bgr.shape[:2]
        res = self.model.predict(source=image_bgr, conf=conf, verbose=False)[0]
        boxes = res.boxes
        if boxes is None:
            return []

        out: list[Box] = []
        for b in boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            c = float(b.conf[0])

            bw = x2 - x1
            bh = y2 - y1
            area = bw * bh

            # same filter as your step7
            if area < 2500:
                continue
            if area > (w * h) * 0.20:
                continue

            out.append(Box(x1, y1, x2, y2, c))
        return out

    def order_boxes_reading(self, boxes: list[Box], pad: int = 70) -> list[Box]:
        # Union-Find grouping into panels
        n = len(boxes)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

        for i in range(n):
            for j in range(i + 1, n):
                if _overlap(boxes[i], boxes[j], pad=pad):
                    union(i, j)

        groups: dict[int, list[Box]] = {}
        for i, b in enumerate(boxes):
            r = find(i)
            groups.setdefault(r, []).append(b)

        panel_groups = list(groups.values())
        panel_groups.sort(key=_panel_key)
        for g in panel_groups:
            g.sort(key=_bubble_key)

        ordered = [b for g in panel_groups for b in g]
        return ordered

    def crop_boxes(self, image_bgr, boxes: list[Box], pad: int = 18):
        h, w = image_bgr.shape[:2]
        crops = []
        for b in boxes:
            x1i = max(0, int(b.x1) - pad)
            y1i = max(0, int(b.y1) - pad)
            x2i = min(w, int(b.x2) + pad)
            y2i = min(h, int(b.y2) + pad)
            crops.append(image_bgr[y1i:y2i, x1i:x2i])
        return crops
