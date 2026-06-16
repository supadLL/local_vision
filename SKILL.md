---
name: local-vision
description: >
  Analyzes images locally using CV models and produces a structured Chinese text "image profile"
  that any text-only LLM can understand. Use when the user provides an image and asks questions
  about it — e.g. "what's in this image?", "describe this picture", "read the text in this
  screenshot", "what objects are in this photo", "analyze this UI design mockup", "write frontend
  code from this design screenshot". Triggers on any image-analysis request.
---

# Local Vision

将图片转换为结构化中文文本档案，让不支持图片输入的纯文本 LLM 也能"看懂"图片。

**全程本地运行，不调用任何外部 API，不泄露隐私。**

---

## ⚠️ 最重要的事：模型兼容性

**如果你的 LLM 不支持图片输入（如 deepseek-v4-pro），千万不要在对话消息中直接提到图片文件路径或文件名（如 `image.png`）。**

ZCode 框架会检测消息中的图片路径，自动把图片附加到 LLM 请求中。如果模型不支持，请求会直接返回 `400 Model do not support image input`，skill 根本没机会运行。

### 正确的使用方式

| ✅ 正确说法 | ❌ 错误说法 |
|------------|------------|
| "用 local-vision 分析 test-ui 目录下的 UI 设计稿" | "分析 `D:\test\image.png`" |
| "扫描 screenshots 目录里的截图，读取上面的文字" | "读取 screenshots/error.png 的文字" |
| "分析 designs 目录下的设计图，生成前端页面" | "根据 image.png 写一个 HTML 页面" |

**规则：不出现图片文件名、不出现图片扩展名（.png/.jpg 等）、不出现 "image" 这个词。**

---

## 使用方式

### 方式一：目录扫描（推荐 — 最安全）

```bash
python scripts/analyze.py --scan-dir "<目录路径>" --no-caption --no-detection
```

脚本自动扫描目录下所有图片（`.png` `.jpg` `.jpeg` `.webp` `.bmp` `.gif` `.tiff`），依次分析。

| 参数 | 说明 |
|------|------|
| `--scan-dir <目录>` | 指定要扫描的目录 |
| `-r` / `--recursive` | 递归扫描子目录 |
| `--no-caption` | 跳过 BLIP 描述（省 ~5s + 1GB RAM） |
| `--no-detection` | 跳过 YOLOv8 物体检测 |
| `--no-ocr` | 跳过 OCR 文字识别 |
| `--no-features` | 跳过 OpenCV 特征提取 |

```bash
# 扫描 test-ui 目录（UI 设计稿场景）
python scripts/analyze.py --scan-dir "D:\ll-work\test-ui" --no-caption --no-detection

# 递归扫描整个项目
python scripts/analyze.py --scan-dir "D:\ll-work\project" -r --no-caption --no-detection
```

### 方式二：单文件模式（仅当确认模型支持图片输入时使用）

```bash
python scripts/analyze.py "<图片绝对路径>" --no-caption --no-detection
```

---

## 输出档案格式

脚本输出一段结构化中文文本（约 400-800 字），包含以下区块：

```
# 图片档案: photo.jpg

[整体描述] a cat sitting on a wooden table          ← BLIP 语义描述（参考级）
[图中物体]
  - cat ×1 (位置:居中, 置信度:0.87)                ← YOLOv8 检测（置信度 >0.6 可靠）
[图上文字]
  - (左上) Hello World                             ← OCR 文字（确定）
[布局分析]                                          ← OpenCV 布局分析（结构化）
  整体布局: 标准导航+3列卡片布局
  画布尺寸: 1200x800
  色彩体系: 背景色#E0E0E0(75%) / 主色调#402020(17%) / 文字色#A02000(6%)
  页面分区 (4个):
    [顶部导航栏] (nav) 文字: LOGO | Home | Products
    [主视觉区(Hero)] (hero) 文字: Build Faster
    [主内容区] (content) 文字: Get Started | Secure
      ├ [第1列] (column)
      ├ [第2列] (column)
      ├ [第3列] (column)
    [底部区域] (footer) 文字: (c) 2026 Company
  色彩映射: 页面背景用#E0E0E0; 按钮用#402020; 正文用#A02000。
[画面属性] 尺寸 1200x800 (横版, 宽高比1.5); 亮度 明亮(0.76); 主色: ...
```

---

## 典型工作流

### 1. UI 设计稿 → 前端代码

```
用户: "用 local-vision 扫描 test-ui 目录下的 UI 设计稿，根据分析结果生成 HTML 页面"

你:
  1. python scripts/analyze.py --scan-dir "test-ui" --no-caption --no-detection
  2. 解析输出中的 [布局分析] 和 [图上文字]
  3. 根据布局类型、分区结构、色彩体系、OCR 文字 生成 HTML/CSS
  4. 解释设计决策（如"顶部放导航栏是因为布局分析检测到了 nav 区域"）
```

### 2. 截图文字提取

```
用户: "扫描 screenshots 目录，提取所有截图里的文字"

你:
  1. python scripts/analyze.py --scan-dir "screenshots" --no-caption --no-detection
  2. 整理 [图上文字] 区块的所有内容
  3. 按图片分组输出
```

### 3. 照片内容识别

```
用户: "分析 photos 目录下的照片里有什么"

你:
  1. python scripts/analyze.py --scan-dir "photos"    ← 全模块开
  2. 综合 [整体描述] 和 [图中物体] 回答
```

---

## 模块可靠性指南

| 信息来源 | 可靠度 | 说明 |
|---------|--------|------|
| [图上文字] OCR | **确定** | 图片上实际显示的文字 |
| [布局分析] 色彩/分区坐标 | **事实** | 像素级测量 |
| [画面属性] 尺寸/亮度/主色 | **事实** | 计算值 |
| [图中物体] 高置信度 (>0.7) | **可靠** | YOLOv8 检测 |
| [布局分析] 分区类型标签 | **启发式** | 如 "nav"/"hero" 是推断 |
| [整体描述] | **参考** | BLIP 的语义猜测，可能不准 |

---

## 性能选项速查

| 场景 | 推荐命令 |
|------|---------|
| UI 设计稿 / 截图 | `--scan-dir <dir> --no-caption --no-detection` |
| 照片（有物体） | `--scan-dir <dir>` 全开 |
| 文档扫描 | `--scan-dir <dir> --no-caption --no-detection` |
| 快速检查 | `--scan-dir <dir> --no-caption --no-detection --no-ocr` |

---

## 常见问题

**Q: 某个模块显示 `(不可用)`？**
A: 正常。可能是模型未下载（BLIP 需联网首次下载 ~1GB）或依赖缺失。不影响其他模块。

**Q: 脚本报错退出？**
A: 检查：
1. 图片路径是否存在、是否为有效图片
2. 依赖是否安装：`pip install -r scripts/local_vision/requirements.txt`

**Q: 首次运行很慢？**
A: 模型加载需要 10-30 秒，后续运行会复用缓存，秒级出结果。
