"""
ImageAnalyzer —— 把多路本地 CV 结果拼成一份「图片档案」文本

这份文本是给纯文本 LLM 看的。设计原则：
    1. 结构化、字段固定，方便 LLM 解析
    2. 分"事实层"和"语义层"，让 LLM 知道哪些是确定的
    3. 单张图档案控制在 400~800 字以内，省 token

用法：
    from local_vision import analyze_image
    profile = analyze_image("cat.jpg")
    print(profile)               # 一段结构化中文文本
    # 直接拼进 prompt 给你的 LLM 即可
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from .captioner import ImageCaptioner
from .detector import ObjectDetector
from .features import extract as extract_features
from .ocr import TextRecognizer
from .layout_analyzer import analyze as analyze_layout

logger = logging.getLogger(__name__)

# 模块级单例，避免重复加载大模型
_captioner: Optional[ImageCaptioner] = None
_detector: Optional[ObjectDetector] = None
_ocr: Optional[TextRecognizer] = None


def _get_captioner() -> ImageCaptioner:
    global _captioner
    if _captioner is None:
        _captioner = ImageCaptioner()
    return _captioner


def _get_detector() -> ObjectDetector:
    global _detector
    if _detector is None:
        _detector = ObjectDetector()
    return _detector


def _get_ocr() -> TextRecognizer:
    global _ocr
    if _ocr is None:
        _ocr = TextRecognizer()
    return _ocr


class ImageAnalyzer:
    """组合所有本地视觉模块，生成一份给 LLM 的图片档案。"""

    def __init__(
        self,
        enable_caption: bool = True,
        enable_detection: bool = True,
        enable_ocr: bool = True,
        enable_features: bool = True,
        enable_layout: bool = True,
    ):
        self.enable_caption = enable_caption
        self.enable_detection = enable_detection
        self.enable_ocr = enable_ocr
        self.enable_features = enable_features
        self.enable_layout = enable_layout

    def analyze(self, image_path: str) -> str:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(image_path)

        sections: list[str] = [f"# 图片档案: {path.name}"]

        # —— 1. 语义描述（最重要，整体画面一句话）——
        if self.enable_caption:
            try:
                cap = _get_captioner().describe(str(path))
                sections.append(f"[整体描述] {cap}")
            except Exception as e:
                logger.warning("Caption failed: %s", e)
                sections.append("[整体描述] (不可用)")

        # —— 2. 物体清单 ——
        if self.enable_detection:
            try:
                objs = _get_detector().detect(str(path))
                if objs:
                    lines = []
                    for o in objs:
                        pos = "/".join(set(o["positions"]))
                        lines.append(
                            f"  - {o['class']} ×{o['count']} "
                            f"(位置:{pos}, 置信度:{o['avg_conf']})"
                        )
                    sections.append("[图中物体]\n" + "\n".join(lines))
                else:
                    sections.append("[图中物体] 未检测到显著物体")
            except Exception as e:
                logger.warning("Detection failed: %s", e)
                sections.append("[图中物体] (不可用)")

        # —— 3. OCR 文字（同时缓存给布局分析用）——
        ocr_results = []
        if self.enable_ocr:
            try:
                ocr_results = _get_ocr().recognize(str(path))
                if ocr_results:
                    lines = [f"  - ({t['pos']}) {t['text']}" for t in ocr_results]
                    sections.append("[图上文字]\n" + "\n".join(lines))
                else:
                    sections.append("[图上文字] 无")
            except Exception as e:
                logger.warning("OCR failed: %s", e)
                sections.append("[图上文字] (不可用)")

        # —— 4. 布局分析（UI 设计图核心模块）——
        if self.enable_layout:
            try:
                layout = analyze_layout(str(path), ocr_results)
                sections.append(_format_layout(layout))
            except Exception as e:
                logger.warning("Layout analysis failed: %s", e)

        # —— 5. 基础特征 ——
        if self.enable_features:
            try:
                f = extract_features(str(path))
                colors = "、".join(c["color"] for c in f["top_colors"])
                sections.append(
                    "[画面属性] "
                    f"尺寸 {f['size']} ({f['orientation']}, 宽高比{f['aspect_ratio']}); "
                    f"亮度 {f['brightness_label']}({f['avg_brightness']}); "
                    f"主色: {colors}; "
                    f"人脸 {f['face_count']} 个; "
                    f"{'疑似图表/示意图' if f['is_likely_chart'] else '疑似实景/照片'}"
                )
            except Exception as e:
                logger.warning("Features failed: %s", e)

        return "\n".join(sections)


def _format_layout(layout: dict) -> str:
    """将布局分析 dict 格式化为 LLM 友好的结构化文本。"""
    lines = ["[布局分析]"]

    # 整体布局类型
    lines.append(f"  整体布局: {layout.get('layout_type', '未知')}")

    # 画布
    lines.append(f"  画布尺寸: {layout.get('canvas_size', '未知')}")

    # 列/网格
    cols = layout.get("columns", 1)
    grid = layout.get("grid_pattern", "")
    if cols >= 2:
        lines.append(f"  布局模式: {grid}")

    # 色彩体系
    palette = layout.get("color_palette", [])
    if palette:
        role_order = {"背景色": 0, "主色调": 1, "文字色": 2, "辅助色": 3}
        sorted_palette = sorted(palette, key=lambda p: role_order.get(p.get("role", ""), 99))
        color_parts = []
        for p in sorted_palette:
            color_parts.append(f"{p.get('role', '?')}{p['color']}({int(p['share']*100)}%)")
        lines.append(f"  色彩体系: {' / '.join(color_parts)}")

    # 分区详情
    sections = layout.get("sections", [])
    if sections:
        lines.append(f"  页面分区 ({len(sections)}个):")
        for i, sec in enumerate(sections):
            bbox = sec.get("bbox", [0, 0, 0, 0])
            ctype = sec.get("component_type", "区域")
            name = sec.get("name", f"分区{i+1}")
            lines.append(f"    [{name}] ({ctype}) 范围({bbox[0]},{bbox[1]})-({bbox[2]},{bbox[3]})")

            # 该区域的文字
            texts = sec.get("texts", [])
            if texts:
                lines.append(f"      文字: {' | '.join(texts)}")

            # 子区域
            subs = sec.get("sub_regions", [])
            for sub in subs:
                sbbox = sub.get("bbox", [0, 0, 0, 0])
                sname = sub.get("name", "子区域")
                stype = sub.get("component_type", "")
                stexts = sub.get("texts", [])
                prefix = f"      ├ [{sname}]"
                if stype:
                    prefix += f" ({stype})"
                if stexts:
                    lines.append(f"{prefix} 文字: {' | '.join(stexts)}")
                else:
                    lines.append(prefix)

    # 颜色语义提示
    lines.append(_color_semantic_hint(palette))

    return "\n".join(lines)


def _color_semantic_hint(palette: list) -> str:
    """生成色彩体系 → UI 元素映射提示，帮助 LLM 理解哪个颜色用于哪里。"""
    roles = {}
    for p in palette:
        roles[p.get("role", "")] = p["color"]

    hints = []
    if "背景色" in roles:
        hints.append(f"页面背景用{roles['背景色']}")
    if "主色调" in roles:
        hints.append(f"按钮/强调/主色用{roles['主色调']}")
    if "文字色" in roles:
        hints.append(f"正文用{roles['文字色']}")

    if hints:
        return f"  色彩映射: {'; '.join(hints)}。"
    return ""


# 便捷函数
def analyze_image(image_path: str, **kwargs) -> str:
    """
    一行调用：生成图片档案文本。

        profile = analyze_image("a.jpg")
        prompt = f"用户问: 这张图里有什么?\n\n{profile}\n\n请回答:"

    kwargs 可传 enable_caption=False 等关闭某一路。
    """
    return ImageAnalyzer(**kwargs).analyze(image_path)
