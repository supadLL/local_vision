"""
图像基础特征模块 —— 用 OpenCV 提取无需深度学习就能得到的稳定特征

    - 尺寸、宽高比
    - 平均亮度（白天/夜晚/暗光）
    - 主色调（前 3 种）
    - 是否疑似含人脸（haar 级联，可选）
    - 是否疑似图表（边缘密度启发式）
"""
from __future__ import annotations

import logging
from collections import Counter

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def extract(image_path: str) -> dict:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    h, w = img.shape[:2]
    ratio = round(w / h, 2) if h else 0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness = round(float(gray.mean()) / 255, 2)

    return {
        "size": f"{w}x{h}",
        "aspect_ratio": ratio,
        "orientation": "横版" if w > h else ("竖版" if h > w else "方形"),
        "avg_brightness": brightness,
        "brightness_label": _brightness_label(brightness),
        "top_colors": _top_colors(img),
        "is_likely_chart": _likely_chart(gray),
        "face_count": _count_faces(gray),
    }


def _brightness_label(b: float) -> str:
    if b < 0.2:
        return "很暗"
    if b < 0.4:
        return "偏暗"
    if b < 0.65:
        return "正常"
    if b < 0.85:
        return "明亮"
    return "极亮/白底"


def _top_colors(img, k: int = 3):
    """量化到 32 级后统计主色，返回 hex。"""
    data = img.reshape(-1, 3)
    # 量化
    quantized = (data // 32 * 32)
    hexs = ["#%02X%02X%02X" % (b, g, r) for b, g, r in quantized]
    common = Counter(hexs).most_common(k)
    return [{"color": c, "share": round(n / len(hexs), 2)} for c, n in common]


def _likely_chart(gray) -> bool:
    """边缘密度高 + 颜色少 → 可能是图表/示意图（启发式，不保证准确）。"""
    edges = cv2.Canny(gray, 50, 150)
    density = float(edges.mean()) / 255
    return density > 0.08


def _count_faces(gray) -> int:
    try:
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        return len(faces)
    except Exception:
        return 0
