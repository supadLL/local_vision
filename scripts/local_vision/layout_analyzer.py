"""
UI 布局分析模块 —— 基于 OpenCV 的纯视觉布局理解

从设计图/截图中提取：
    - 布局结构（导航栏/主区域/侧栏/底部）
    - 组件区域（卡片、按钮、输入框等矩形组件）
    - 色彩体系（背景色、主色调、强调色、文字色）
    - 列数/网格模式
    - 文字-区域关联（哪些文字属于哪个组件）

纯 OpenCV 实现，无需下载任何额外模型。
"""
from __future__ import annotations

import logging
from collections import Counter, defaultdict
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ─── 配置常量 ───────────────────────────────────────────────
MIN_REGION_AREA_RATIO = 0.001   # 最小区域占画面比例（过滤噪点）
MAX_REGION_AREA_RATIO = 0.95    # 最大区域（过滤全屏轮廓）
REGION_MERGE_OVERLAP = 0.3      # 重叠超过此比例则合并
K_COLORS = 8                    # 颜色聚类数
GRID_COL_TOLERANCE = 0.15       # 列宽允许偏差
GRID_MIN_COLS = 2
GRID_MAX_COLS = 6


def analyze(image_path: str, ocr_results: Optional[List[dict]] = None) -> dict:
    """
    分析 UI 设计图布局。

    Args:
        image_path: 图片路径
        ocr_results: 可选的 OCR 结果列表 [{"text": ..., "pos": ..., "bbox": [x1,y1,x2,y2]}, ...]
                     如果没有 bbox 字段，仅使用 pos 字符串做粗略关联。

    Returns:
        dict with keys: layout_type, sections, color_palette, columns, grid_pattern
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    h, w = img.shape[:2]
    ocr_results = ocr_results or []

    # 1. 色彩分析
    palette = _extract_color_palette(img)

    # 2. 检测矩形区域（组件）
    regions = _detect_regions(img, w, h)

    # 3. 按 Y 坐标分组 → 语义分区（header/body/footer）
    sections = _classify_sections(regions, palette, w, h)

    # 4. 文字-区域关联
    _associate_texts(sections, ocr_results, w, h)

    # 5. 列/网格检测
    columns, grid_pattern = _detect_grid(regions, w, h)

    # 6. 布局类型推断
    layout_type = _infer_layout_type(sections, columns, w, h)

    return {
        "layout_type": layout_type,
        "sections": sections,
        "color_palette": palette,
        "columns": columns,
        "grid_pattern": grid_pattern,
        "canvas_size": f"{w}x{h}",
    }


# ═══════════════════════════════════════════════════════════
# 色彩分析
# ═══════════════════════════════════════════════════════════

def _extract_color_palette(img: np.ndarray) -> List[dict]:
    """用量化直方图提取主色调（比 K-means 更稳定，不受抗锯齿边缘干扰）。"""
    h, w = img.shape[:2]
    # 采样：跳过边缘（抗锯齿/渐变区），只取内部像素
    margin = max(h, w) // 40
    inner = img[margin:h - margin, margin:w - margin] if h > margin * 2 and w > margin * 2 else img

    # 量化到 32 级 → 512 种可能颜色，足够区分 UI 配色
    quantized = (inner // 32 * 32).reshape(-1, 3)
    # 用 tuple 做 key 统计
    color_counts = Counter(tuple(p) for p in quantized)
    total = sum(color_counts.values())

    # 合并相近颜色（BGR 各通道差 <= 32 的归为一组）
    merged = _merge_nearby_colors(color_counts)

    palette = []
    for (b, g, r), count in merged.most_common(K_COLORS):
        hex_color = "#%02X%02X%02X" % (r, g, b)
        share = round(count / total, 3)
        palette.append({"color": hex_color, "share": share, "rgb": (r, g, b)})

    palette.sort(key=lambda x: x["share"], reverse=True)

    # 标注语义角色
    _label_color_roles(palette)

    for p in palette:
        p.pop("rgb", None)
    return palette


def _merge_nearby_colors(color_counts: Counter) -> Counter:
    """合并相邻量化颜色，减少噪点色。"""
    sorted_colors = sorted(color_counts.items(), key=lambda x: -x[1])
    merged = Counter()
    used = set()

    for color, count in sorted_colors:
        if color in used:
            continue
        b, g, r = int(color[0]), int(color[1]), int(color[2])
        total_count = count
        for other, other_count in sorted_colors:
            if other in used or other == color:
                continue
            ob, og, or_ = int(other[0]), int(other[1]), int(other[2])
            if abs(b - ob) <= 32 and abs(g - og) <= 32 and abs(r - or_) <= 32:
                total_count += other_count
                used.add(other)
        merged[color] = total_count
        used.add(color)

    return merged


def _label_color_roles(palette: List[dict]):
    """给颜色标注语义角色：背景色、主色调、强调色、文字色、卡片色。"""
    if not palette:
        return

    # 面积最大的 → 背景色
    palette[0]["role"] = "背景色"

    # 亮度
    def luminance(hex_str):
        r, g, b = int(hex_str[1:3], 16), int(hex_str[3:5], 16), int(hex_str[5:7], 16)
        return 0.299 * r + 0.587 * g + 0.114 * b

    bg_lum = luminance(palette[0]["color"])

    remaining = [p for p in palette[1:]]

    # 找主色调：与背景色对比度最大的鲜艳颜色
    if remaining:
        best = max(remaining, key=lambda p: (
            abs(luminance(p["color"]) - bg_lum) + _saturation(p["color"])
        ))
        best["role"] = "主色调"

    # 找文字色：最暗（浅色背景）或最亮（深色背景）
    text_candidates = [p for p in palette if "role" not in p]
    if text_candidates:
        if bg_lum > 128:
            text = min(text_candidates, key=lambda p: luminance(p["color"]))
        else:
            text = max(text_candidates, key=lambda p: luminance(p["color"]))
        text["role"] = "文字色"

    # 剩下的标记为辅助色
    for p in palette:
        if "role" not in p:
            p["role"] = "辅助色"


def _saturation(hex_str):
    r, g, b = int(hex_str[1:3], 16), int(hex_str[3:5], 16), int(hex_str[5:7], 16)
    mx, mn = max(r, g, b), min(r, g, b)
    if mx == 0:
        return 0
    return (mx - mn) / mx


# ═══════════════════════════════════════════════════════════
# 区域检测
# ═══════════════════════════════════════════════════════════

def _detect_regions(img: np.ndarray, w: int, h: int) -> List[dict]:
    """检测图中所有矩形组件区域。"""
    min_area = w * h * MIN_REGION_AREA_RATIO
    max_area = w * h * MAX_REGION_AREA_RATIO

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Canny 边缘检测
    edges = cv2.Canny(gray, 40, 120)

    # 形态学闭合：连接相邻边缘
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 膨胀使区域更连续
    dilated = cv2.dilate(closed, kernel, iterations=1)

    # 找轮廓
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions = []
    for cnt in contours:
        x, y, rw, rh = cv2.boundingRect(cnt)
        area = rw * rh
        if area < min_area or area > max_area:
            continue
        # 过滤过于细长的（可能是线条）
        aspect = max(rw, rh) / max(min(rw, rh), 1)
        if aspect > 20:
            continue
        regions.append({
            "bbox": [x, y, x + rw, y + rh],
            "area": int(area),
            "center_x": x + rw // 2,
            "center_y": y + rh // 2,
        })

    # 合并高度重叠的区域
    regions = _merge_overlapping_regions(regions)

    # 按 Y 坐标排序
    regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))

    # 补充：如果没有检测到足够区域，用水平投影切分
    if len(regions) < 2:
        regions = _fallback_projection_split(gray, w, h, min_area)

    return regions


def _merge_overlapping_regions(regions: List[dict]) -> List[dict]:
    """合并重叠区域。"""
    if len(regions) <= 1:
        return regions

    merged = []
    used = set()

    for i, r1 in enumerate(regions):
        if i in used:
            continue
        bx1, by1, bx2, by2 = r1["bbox"]
        for j, r2 in enumerate(regions):
            if j <= i or j in used:
                continue
            ax1, ay1, ax2, ay2 = r2["bbox"]
            # 计算 IoU
            ix1, iy1 = max(bx1, ax1), max(by1, ay1)
            ix2, iy2 = min(bx2, ax2), min(by2, ay2)
            if ix1 >= ix2 or iy1 >= iy2:
                continue
            inter = (ix2 - ix1) * (iy2 - iy1)
            area1 = (bx2 - bx1) * (by2 - by1)
            area2 = (ax2 - ax1) * (ay2 - ay1)
            if inter / min(area1, area2) > REGION_MERGE_OVERLAP:
                # 合并
                bx1, by1 = min(bx1, ax1), min(by1, ay1)
                bx2, by2 = max(bx2, ax2), max(by2, ay2)
                used.add(j)
        merged.append({
            "bbox": [bx1, by1, bx2, by2],
            "area": (bx2 - bx1) * (by2 - by1),
            "center_x": (bx1 + bx2) // 2,
            "center_y": (by1 + by2) // 2,
        })

    return merged


def _fallback_projection_split(gray, w, h, min_area):
    """用水平投影做粗略分区：检测空白行作为分割线。"""
    # 二值化
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h_proj = np.mean(binary, axis=1)  # 每行的平均白像素

    # 找空白行（边缘密度很低）
    threshold = np.mean(h_proj) * 0.5
    gaps = []
    in_gap = False
    gap_start = 0
    for y, val in enumerate(h_proj):
        if val < threshold:
            if not in_gap:
                gap_start = y
                in_gap = True
        else:
            if in_gap and y - gap_start > h * 0.01:  # 足够宽的间隙
                gaps.append((gap_start, y))
            in_gap = False

    regions = []
    prev_y = 0
    for gs, ge in gaps:
        if gs - prev_y > h * 0.03:
            regions.append({
                "bbox": [0, prev_y, w, gs],
                "area": w * (gs - prev_y),
                "center_x": w // 2,
                "center_y": (prev_y + gs) // 2,
            })
        prev_y = ge
    if h - prev_y > h * 0.03:
        regions.append({
            "bbox": [0, prev_y, w, h],
            "area": w * (h - prev_y),
            "center_x": w // 2,
            "center_y": (prev_y + h) // 2,
        })

    return regions


# ═══════════════════════════════════════════════════════════
# 语义分区
# ═══════════════════════════════════════════════════════════

def _classify_sections(regions: List[dict], palette: List[dict], w: int, h: int) -> List[dict]:
    """将检测到的区域按 Y 位置分组成语义分区。"""
    if not regions:
        # 无区域时，基于位置做默认分区
        return [
            {"name": "顶部区域", "y_range": (0, int(h * 0.15)), "bbox": [0, 0, w, int(h * 0.15)],
             "component_type": "header", "texts": [], "bg_color": palette[0]["color"] if palette else "#FFFFFF"},
            {"name": "主内容区", "y_range": (int(h * 0.15), int(h * 0.85)), "bbox": [0, int(h * 0.15), w, int(h * 0.85)],
             "component_type": "content", "texts": [], "bg_color": palette[0]["color"] if palette else "#FFFFFF"},
            {"name": "底部区域", "y_range": (int(h * 0.85), h), "bbox": [0, int(h * 0.85), w, h],
             "component_type": "footer", "texts": [], "bg_color": palette[0]["color"] if palette else "#FFFFFF"},
        ]

    # 按 Y 分为上中下三区
    top_cut = h * 0.2
    bot_cut = h * 0.85

    top_regions = [r for r in regions if r["center_y"] < top_cut]
    mid_regions = [r for r in regions if top_cut <= r["center_y"] < bot_cut]
    bot_regions = [r for r in regions if r["center_y"] >= bot_cut]

    sections = []

    # 顶部 → 导航/header
    if top_regions:
        bbox = _union_bbox(top_regions)
        box_h = bbox[3] - bbox[1]

        # 尝试用水平投影分离导航栏和 Hero
        if box_h >= h * 0.1 and len(top_regions) >= 2:
            # 按 Y 把顶部区域再拆分成子行
            rows = _split_rows(top_regions, h)
            for idx, row in enumerate(rows):
                rbbox = row["bbox"]
                rh = rbbox[3] - rbbox[1]
                # 第一行且很窄 → nav；其余 → hero 的一部分
                if idx == 0 and rh < h * 0.10:
                    sections.append({
                        "name": "顶部导航栏", "bbox": rbbox, "component_type": "nav",
                        "texts": [], "bg_color": _region_dominant_color(rbbox, palette),
                    })
                else:
                    sections.append({
                        "name": "主视觉区(Hero)", "bbox": rbbox, "component_type": "hero",
                        "texts": [], "bg_color": _region_dominant_color(rbbox, palette),
                    })
        elif box_h < h * 0.1:
            sections.append({
                "name": "顶部导航栏", "bbox": bbox, "component_type": "nav",
                "texts": [], "bg_color": _region_dominant_color(bbox, palette),
            })
        else:
            sections.append({
                "name": "主视觉区(Hero)", "bbox": bbox, "component_type": "hero",
                "texts": [], "bg_color": _region_dominant_color(bbox, palette),
            })

    # 中部 → 内容区。进一步检测列/卡片
    if mid_regions:
        # 尝试分子区域（列）
        sub_sections = _split_into_sub_regions(mid_regions, w, h)
        for sub in sub_sections:
            sections.append({
                "name": sub.get("name", "内容区"),
                "bbox": sub["bbox"],
                "component_type": sub.get("component_type", "content"),
                "texts": [],
                "bg_color": _region_dominant_color(sub["bbox"], palette),
                "sub_regions": sub.get("sub_regions", []),
            })
    elif not top_regions and not bot_regions:
        # 只有中部
        sections.append({
            "name": "主内容区", "bbox": [0, int(top_cut), w, int(bot_cut)],
            "component_type": "content", "texts": [],
            "bg_color": palette[0]["color"] if palette else "#FFFFFF",
        })

    # 底部 → footer
    if bot_regions:
        bbox = _union_bbox(bot_regions)
        sections.append({
            "name": "底部区域", "bbox": bbox, "component_type": "footer",
            "texts": [], "bg_color": _region_dominant_color(bbox, palette),
        })

    return sections


def _split_into_sub_regions(regions: List[dict], w: int, h: int) -> List[dict]:
    """将中部区域进一步按列或行分组。"""
    if len(regions) <= 1:
        return [{"name": "主内容区", "bbox": regions[0]["bbox"] if regions else [0, int(h*0.2), w, int(h*0.85)],
                 "component_type": "content", "sub_regions": []}]

    # 按 X 中心分组 → 检测列
    centers_x = sorted([r["center_x"] for r in regions])

    # 简单聚类：相邻 X 间距超过 w*0.1 则为新列
    cols = []
    current = [regions[0]]
    for i in range(1, len(regions)):
        if abs(regions[i]["center_x"] - regions[i - 1]["center_x"]) < w * 0.12:
            current.append(regions[i])
        else:
            cols.append(current)
            current = [regions[i]]
    cols.append(current)

    if len(cols) >= 2:
        # 多列布局
        col_names = []
        for i, col_regions in enumerate(cols):
            bbox = _union_bbox(col_regions)
            col_names.append({
                "name": f"第{i+1}列",
                "bbox": bbox,
                "component_type": "column",
                "sub_regions": [],
            })
        return [{
            "name": "主内容区",
            "bbox": _union_bbox(regions),
            "component_type": "content",
            "sub_regions": col_names,
        }]

    # 单列 → 按 Y 再细分
    sorted_regions = sorted(regions, key=lambda r: r["center_y"])
    return [{
        "name": "主内容区",
        "bbox": _union_bbox(regions),
        "component_type": "content",
        "sub_regions": [
            {"name": f"区块{i+1}", "bbox": r["bbox"], "component_type": "block"}
            for i, r in enumerate(sorted_regions)
        ],
    }]


def _union_bbox(regions: List[dict]) -> list:
    """计算多个区域的并集 bbox。"""
    if not regions:
        return [0, 0, 0, 0]
    x1 = min(r["bbox"][0] for r in regions)
    y1 = min(r["bbox"][1] for r in regions)
    x2 = max(r["bbox"][2] for r in regions)
    y2 = max(r["bbox"][3] for r in regions)
    return [x1, y1, x2, y2]


def _split_rows(regions: List[dict], h: int) -> List[dict]:
    """将区域按 Y 坐标拆分为独立行（区分导航栏和 Hero）。"""
    sorted_r = sorted(regions, key=lambda r: r["center_y"])
    rows = []
    current = [sorted_r[0]]
    for r in sorted_r[1:]:
        prev_avg_y = sum(x["center_y"] for x in current) / len(current)
        if abs(r["center_y"] - prev_avg_y) < h * 0.08:
            current.append(r)
        else:
            rows.append({"bbox": _union_bbox(current)})
            current = [r]
    rows.append({"bbox": _union_bbox(current)})
    return rows


def _region_dominant_color(bbox: list, palette: List[dict]) -> str:
    """简化：返回调色板中的背景色。实际可对区域采样做匹配。"""
    for p in palette:
        if p.get("role") == "背景色":
            return p["color"]
    return palette[0]["color"] if palette else "#FFFFFF"


# ═══════════════════════════════════════════════════════════
# 文字-区域关联
# ═══════════════════════════════════════════════════════════

def _associate_texts(sections: List[dict], ocr_results: List[dict], w: int, h: int):
    """将 OCR 文字关联到对应的布局区域。"""
    if not ocr_results:
        return

    for text_item in ocr_results:
        text = text_item.get("text", "")
        pos = text_item.get("pos", "")
        bbox = text_item.get("bbox", None)

        # 根据 bbox 或 pos 字符串推断大致坐标
        if bbox and len(bbox) == 4:
            cx = (bbox[0] + bbox[2]) / 2 / w
            cy = (bbox[1] + bbox[3]) / 2 / h
        else:
            # 从 pos 字符串推算
            cx, cy = _pos_to_center(pos)

        # 找到包含该文字的区域
        matched = False
        for section in sections:
            sx1, sy1, sx2, sy2 = section["bbox"]
            scx, scy = cx * w, cy * h
            if sx1 <= scx <= sx2 and sy1 <= scy <= sy2:
                section["texts"].append(text)
                matched = True
                break
            # 也检查子区域
            for sub in section.get("sub_regions", []):
                bx1, by1, bx2, by2 = sub["bbox"]
                if bx1 <= scx <= bx2 and by1 <= scy <= by2:
                    section["texts"].append(text)
                    matched = True
                    break
            if matched:
                break

        if not matched and sections:
            # 归入最近的 section
            scx, scy = cx * w, cy * h
            best = min(sections, key=lambda s: (
                (scx - (s["bbox"][0] + s["bbox"][2]) / 2) ** 2 +
                (scy - (s["bbox"][1] + s["bbox"][3]) / 2) ** 2
            ))
            best["texts"].append(text)


def _pos_to_center(pos: str):
    """从中文方位字符串估算归一化坐标。"""
    pos_map = {
        "左上": (0.25, 0.25), "上": (0.5, 0.15), "右上": (0.75, 0.25),
        "左": (0.15, 0.5), "居中": (0.5, 0.5), "右": (0.85, 0.5),
        "左下": (0.25, 0.75), "下": (0.5, 0.85), "右下": (0.75, 0.75),
        "中上": (0.5, 0.25), "中下": (0.5, 0.75),
    }
    # 处理复合词如 "左上"、"右下"
    for key in ("左上", "右上", "左下", "右下", "居中", "中上", "中下", "上", "下", "左", "右"):
        if key in pos:
            return pos_map.get(key, (0.5, 0.5))
    return (0.5, 0.5)


# ═══════════════════════════════════════════════════════════
# 网格/列检测
# ═══════════════════════════════════════════════════════════

def _detect_grid(regions: List[dict], w: int, h: int) -> tuple:
    """检测列数和网格类型，使用中段区域的大区域做 X 轴聚类。"""
    if len(regions) < 2:
        return 1, "单列布局"

    # 只取中段区域（排除顶部/底部通栏），并且过滤掉过小的区域（文字级别）
    mid_regions = [r for r in regions
                   if h * 0.25 < r["center_y"] < h * 0.80
                   and r["area"] > w * h * 0.01]  # 至少 1% 面积
    if not mid_regions:
        # 放宽条件
        mid_regions = [r for r in regions
                       if h * 0.2 < r["center_y"] < h * 0.85]
    if len(mid_regions) < 2:
        return 1, "单列布局"

    # 用区域中心 X 坐标聚类
    centers_x = sorted(set(r["center_x"] for r in mid_regions))

    # 聚类：间距 < w * 0.12 归为同列
    clusters = []
    current_cluster = [centers_x[0]]
    for i in range(1, len(centers_x)):
        if centers_x[i] - centers_x[i - 1] < w * 0.12:
            current_cluster.append(centers_x[i])
        else:
            clusters.append(current_cluster)
            current_cluster = [centers_x[i]]
    clusters.append(current_cluster)

    n_cols = len(clusters)

    if n_cols >= GRID_MIN_COLS and n_cols <= GRID_MAX_COLS:
        if n_cols >= 2:
            col_centers = [sum(c) / len(c) for c in clusters]
            col_gaps = [col_centers[i + 1] - col_centers[i] for i in range(n_cols - 1)]
            if col_gaps:
                from statistics import mean, stdev
                try:
                    avg_gap = mean(col_gaps)
                    if len(col_gaps) > 1 and avg_gap > 0:
                        std_gap = stdev(col_gaps)
                        if std_gap / avg_gap < GRID_COL_TOLERANCE:
                            return n_cols, f"{n_cols}列等宽网格布局"
                except Exception:
                    pass
        return n_cols, f"{n_cols}列布局"

    return 1, "单列布局"


# ═══════════════════════════════════════════════════════════
# 布局类型推断
# ═══════════════════════════════════════════════════════════

def _infer_layout_type(sections: List[dict], columns: int, w: int, h: int) -> str:
    """根据分析结果推断整体布局类型。"""
    aspect = w / h

    # 竖版 → 可能是移动端
    if aspect < 0.8:
        prefix = "移动端"
    elif aspect > 1.5:
        prefix = "宽屏"
    else:
        prefix = "标准"

    # 根据分区和列数判断
    types = [s["component_type"] for s in sections]

    if "nav" in types and columns >= 2:
        return f"{prefix}导航+{columns}列布局"
    if "nav" in types:
        return f"{prefix}导航+单列布局"
    if "hero" in types and columns >= 2:
        return f"{prefix}Hero+{columns}列卡片布局"
    if columns >= 3:
        return f"{prefix}多列网格布局"
    if columns == 2:
        return f"{prefix}双栏布局"
    return f"{prefix}单列布局"
