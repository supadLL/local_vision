"""
图像描述模块 —— 基于 BLIP 的本地视觉-语言模型

BLIP 是一个「会看图的 CV 模型」（不是你调用的外部 LLM），
它把图片编码成一句话的语义描述，整个过程本地推理。

输出示例：
    "a dog is sitting on the grass near a tree"
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_model():
    """惰性加载 BLIP 模型（首次调用才下载，后续走缓存）。"""
    from transformers import (
        BlipForConditionalGeneration,
        BlipProcessor,
    )
    import torch

    name = "Salesforce/blip-image-captioning-base"
    logger.info("Loading BLIP model: %s ...", name)
    processor = BlipProcessor.from_pretrained(name)
    # float32 在 CPU 上更稳；有 GPU 可改 "cuda"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BlipForConditionalGeneration.from_pretrained(name).to(device)
    return processor, model, device


class ImageCaptioner:
    """对整张图生成一句话语义描述。"""

    def __init__(self, condition: Optional[str] = None):
        """
        condition: 可选的引导词，比如 "a picture of" 会得到更聚焦的描述。
        留 None 则做无条件描述。
        """
        self.condition = condition

    def describe(self, image_path: str, max_new_tokens: int = 30) -> str:
        from PIL import Image

        processor, model, device = _load_model()
        raw = Image.open(image_path).convert("RGB")

        if self.condition:
            inputs = processor(raw, self.condition, return_tensors="pt").to(device)
        else:
            inputs = processor(raw, return_tensors="pt").to(device)

        out = model.generate(**inputs, max_new_tokens=max_new_tokens)
        caption = processor.decode(out[0], skip_special_tokens=True).strip()
        logger.debug("BLIP caption: %s", caption)
        return caption
