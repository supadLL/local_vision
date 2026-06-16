"""
物体检测模块 —— 基于 YOLOv8

输出图中 80 类常见物体（人、车、猫、椅子、手机……）的：
    - 类别
    - 出现次数
    - 置信度
    - 在图中的相对位置（上/下、左/右）
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_model():
    """惰性加载 YOLOv8n（nano 版，6MB，CPU 也很快）。"""
    from ultralytics import YOLO

    logger.info("Loading YOLOv8n ...")
    # 首次使用会自动下载权重到 ~/.cache 或用户目录
    return YOLO("yolov8n.pt")


class ObjectDetector:
    """检测图中常见物体。"""

    def __init__(self, conf_threshold: float = 0.4):
        self.conf_threshold = conf_threshold

    def detect(self, image_path: str):
        """
        返回结构化检测结果：
            [
                {"class": "person", "count": 2, "avg_conf": 0.91,
                 "positions": ["左上", "右中"]},
                ...
            ]
        """
        import cv2

        model = _load_model()
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        h, w = img.shape[:2]

        results = model(
            image_path,
            conf=self.conf_threshold,
            verbose=False,
        )[0]

        # 聚合：同类物体统计数量
        from collections import defaultdict

        groups = defaultdict(list)
        names = results.names  # {0: 'person', 1: 'bicycle', ...}
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            pos = _bbox_to_position(x1, y1, x2, y2, w, h)
            groups[names[cls_id]].append({"conf": conf, "pos": pos})

        out = []
        for cls, items in groups.items():
            out.append(
                {
                    "class": cls,
                    "count": len(items),
                    "avg_conf": round(sum(i["conf"] for i in items) / len(items), 2),
                    "positions": [i["pos"] for i in items],
                }
            )
        # 出现多的排前面
        out.sort(key=lambda x: x["count"], reverse=True)
        logger.debug("Detected %d classes", len(out))
        return out


def _bbox_to_position(x1, y1, x2, y2, w, h):
    """把边界框中心点转成中文方位描述。"""
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    horiz = "左" if cx < 0.33 else ("右" if cx > 0.66 else "中")
    vert = "上" if cy < 0.33 else ("下" if cy > 0.66 else "中")
    if horiz == "中" and vert == "中":
        return "居中"
    if horiz == "中":
        return vert  # "上" / "下"
    if vert == "中":
        return horiz  # "左" / "右"
    return vert + horiz  # "左上" 等
