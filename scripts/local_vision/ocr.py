"""
OCR 文字识别模块

优先用 PaddleOCR 3.x（中文最强），3.13 装不上时自动回退到 easyocr。
识别结果带每段文字在图中的位置，便于 LLM 理解布局。
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import List

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_paddle():
    try:
        from paddleocr import PaddleOCR

        logger.info("Loading PaddleOCR ...")
        # PaddleOCR 3.x API: 去掉 use_angle_cls / show_log（已移除）
        # enable_mkldnn=False 避免 oneDNN + PIR 兼容性 bug
        ocr = PaddleOCR(lang="ch", enable_mkldnn=False)
        logger.info("PaddleOCR ready.")
        return ("paddle", ocr)
    except Exception as e:
        logger.warning("PaddleOCR unavailable (%s), fallback to easyocr.", e)
        return None


@lru_cache(maxsize=1)
def _load_easy():
    try:
        import easyocr

        logger.info("Loading easyocr ...")
        reader = easyocr.Reader(["ch_sim", "en"], verbose=False)
        return reader
    except Exception as e:
        logger.error("easyocr also unavailable: %s", e)
        return None


class TextRecognizer:
    """识别图中的文字。"""

    def recognize(self, image_path: str) -> List[dict]:
        """
        返回：
            [
                {"text": "...", "conf": 0.97, "pos": "左上"},
                ...
            ]
        """
        paddle = _load_paddle()
        if paddle is not None:
            return self._run_paddle(paddle[1], image_path)

        easy = _load_easy()
        if easy is not None:
            return self._run_easy(easy, image_path)

        logger.warning("No OCR backend available, returning empty.")
        return []

    # ---- 各 backend 实现 ----
    def _run_paddle(self, ocr, image_path: str):
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        w, h = img.size

        # PaddleOCR 3.x: 使用 .predict() 替代 .ocr()
        result = ocr.predict(image_path)
        out = []
        if result:
            r0 = result[0]  # OCRResult, dict-like
            rec_texts = r0["rec_texts"]       # list[str]
            rec_scores = r0["rec_scores"]     # list[float]
            dt_polys = r0["dt_polys"]         # list[ndarray(4,2)]

            for text, conf, box in zip(rec_texts, rec_scores, dt_polys):
                if conf < 0.5 or not text.strip():
                    continue
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                pos = _pos_from_box(x1, y1, x2, y2, w, h)
                out.append({
                    "text": text.strip(),
                    "conf": round(float(conf), 2),
                    "pos": pos,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                })
        return out

    def _run_easy(self, reader, image_path: str):
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        result = reader.readtext(image_path)
        out = []
        for box, text, conf in result:
            if conf < 0.5 or not text.strip():
                continue
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            pos = _pos_from_box(x1, y1, x2, y2, w, h)
            out.append({
                "text": text.strip(),
                "conf": round(float(conf), 2),
                "pos": pos,
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
            })
        return out


def _pos_from_box(x1, y1, x2, y2, w, h):
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    horiz = "左" if cx < 0.33 else ("右" if cx > 0.66 else "中")
    vert = "上" if cy < 0.33 else ("下" if cy > 0.66 else "中")
    if horiz == "中" and vert == "中":
        return "居中"
    if horiz == "中":
        return vert
    if vert == "中":
        return horiz
    return vert + horiz
