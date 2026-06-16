"""
local_vision — 纯本地的图片内容理解工具链

设计目标：
    让任何「只能读文本」的 LLM 也能"看懂"图片。
    全程本地运行，不调用任何外部 LLM API。

核心思路：
    图片 ──► 多个本地 CV 模型并行处理 ──► 结构化「图片档案」文本 ──► 喂给文本 LLM

可用模块：
    - ImageCaptioner   : BLIP 图像描述（语义级，输出一句话描述）
    - ObjectDetector   : YOLOv8 物体检测（输出有什么东西、数量、位置）
    - TextRecognizer   : OCR 文字识别（输出图上的文字）
    - LayoutAnalyzer   : UI 布局分析（输出页面结构、分区、色彩体系、网格）
    - ImageFeatures    : OpenCV 图像基础特征（主色、尺寸、亮度）
    - ImageAnalyzer    : 上述五者组合，输出一份完整的「图片档案」
"""

from .analyzer import ImageAnalyzer, analyze_image

__all__ = ["ImageAnalyzer", "analyze_image"]
__version__ = "0.2.0"
