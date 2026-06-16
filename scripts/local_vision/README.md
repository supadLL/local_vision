# 🔍 Local Vision — 给文本 LLM 装上"眼睛"

> *Give any text-only LLM the ability to "see" images.*
> *让任何纯文本 LLM 也能"看懂"图片。*

---

## 🎯 一句话说清楚

你把图片扔进来，它用本地 CV 模型把图片"翻译"成一段结构化中文文本，
你再把这段文本塞给你的 LLM，LLM 就能"看懂"这张图了。

```
   🖼️ 图片            🤖 本地 CV 模型              📝 结构化文本              💬 任意文本 LLM
  ┌────┐    ┌─────────────────────────┐    ┌──────────────────┐    ┌──────────────┐
  │ 🖼️ │ ─▶ │ BLIP + YOLO + OCR       │ ─▶ │ [整体描述] ...    │ ─▶ │ "这张图里有   │
  │    │    │ + OpenCV + 布局分析      │    │ [图中物体] ...    │    │  一只橘猫坐在  │
  └────┘    └─────────────────────────┘    │ [图上文字] ...    │    │  桌上..."     │
                                           │ [布局分析] ...    │    └──────────────┘
                                           │ [画面属性] ...    │
                                           └──────────────────┘
```

---

## 🧩 五大模块

| 模块 | 🛠️ 技术 | 📦 大小 | 🎯 做什么 |
|---|---|---|---|
| 🌐 **图像描述** | BLIP | ~1GB | 整张图的语义级一句话描述 |
| 🎯 **物体检测** | YOLOv8n | ~6MB | 80 类常见物体的数量与位置 |
| 📖 **文字识别** | PaddleOCR 3.x | ~15MB | 图上所有文字内容与位置 |
| 📐 **布局分析** | OpenCV | 0MB | UI 分区、列数、色彩体系、文字归属 |
| 🎨 **基础特征** | OpenCV | 0MB | 尺寸、亮度、主色、人脸 |

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r scripts/local_vision/requirements.txt
```

核心依赖：`torch` `transformers` `ultralytics` `paddleocr` `opencv-python` `pillow` `numpy`

> Python 3.10+ 推荐；PaddleOCR 在 3.13 上若安装失败会自动回退到 easyocr。

### 2. 分析图片

#### 方式一：目录扫描（推荐 ⭐）

自动扫描目录下所有图片，避免因模型不支持图片输入而报错：

```bash
# 扫描目录（UI 设计稿 / 截图场景）
python scripts/analyze.py --scan-dir "D:\designs" --no-caption --no-detection

# 递归扫描
python scripts/analyze.py --scan-dir "D:\project" -r --no-caption --no-detection

# 照片场景（全模块）
python scripts/analyze.py --scan-dir "D:\photos"
```

#### 方式二：单文件

```bash
# UI 设计图 → 布局分析 + OCR（秒出结果）
python scripts/analyze.py "design.png" --no-caption --no-detection

# 照片 → 全模块分析
python scripts/analyze.py "photo.jpg"
```

### 3. 按场景选择参数

| 场景 | 推荐命令 |
|------|---------|
| UI 设计稿 / 网页截图 | `--scan-dir <dir> --no-caption --no-detection` |
| 文档扫描 / 提取文字 | `--scan-dir <dir> --no-caption --no-detection` |
| 照片（有人/物） | `--scan-dir <dir>` 全模块开启 |
| 快速检查 | `--scan-dir <dir> --no-caption --no-detection --no-ocr` |

### 完整参数说明

```
用法:
  python analyze.py <image_path> [选项]
  python analyze.py --scan-dir <目录> [-r] [选项]

模式:
  单文件模式   直接分析一张图片
  目录扫描模式 自动发现并分析目录下所有图片

选项:
  --scan-dir DIR   扫描目录（自动发现图片文件）
  -r, --recursive  递归扫描子目录
  --no-caption     跳过 BLIP 描述（省 ~5s + 1GB RAM）
  --no-detection   跳过 YOLOv8 物体检测
  --no-ocr         跳过 OCR 文字识别
  --no-features    跳过 OpenCV 特征提取
```

---

## ⚠️ ZCode / Claude Code 用户必读

**如果你的 LLM 模型不支持图片输入（如 deepseek-v4-pro），在对话中不要直接提图片文件名或路径！**

框架检测到图片路径会自动附加到请求 → 模型拒绝 → `400 Model do not support image input` → skill 根本没机会运行。

| ✅ 正确的说法 | ❌ 会报错的说法 |
|-------------|---------------|
| "用 local-vision 扫描 test-ui 目录下的 UI 设计稿" | "分析 `image.png`" |
| "扫描 screenshots 目录里的截图" | "读取 `screenshots/error.png` 的文字" |
| "分析 designs 目录下的设计图，生成前端页面" | "根据 `image.png` 写一个 HTML 页面" |

**规则：不说图片文件名、不说扩展名、不说 "image" 这个词。用 `--scan-dir` 最安全。**
**使用示例:用 local-vision 扫描 test-ui 目录下的 UI 设计稿，根据返回的内容再进行html代码的编写**

---

## 📋 输出档案示例

```
# 图片档案: design.png

[整体描述] a screenshot of a website landing page

[图中物体] 未检测到显著物体

[图上文字]
  - (上) LOGO  Home  Products  About  Contact
  - (中上) Build Faster
  - (居中) Get Started
  ...

[布局分析]
  整体布局: 标准导航+3列卡片布局
  画布尺寸: 1200x800
  布局模式: 3列等宽网格布局
  色彩体系: 背景色#E0E0E0 / 主色调#402020 / 文字色#A02000
  页面分区 (4个):
    [顶部导航栏] (nav) 文字: LOGO | Home | Products | About | Contact
    [主视觉区(Hero)] (hero) 文字: Build Faster | Modern development made simple
    [主内容区] (content) 文字: Get Started | Fast Dev | Secure | Beautiful
      ├ [第1列] (column)
      ├ [第2列] (column)
      ├ [第3列] (column)
    [底部区域] (footer) 文字: (c) 2026 Company. All rights reserved.
  色彩映射: 背景#E0E0E0; 按钮/强调#402020; 正文#A02000。

[画面属性]
  尺寸 1200x800 (横版, 宽高比1.5); 亮度 明亮(0.76);
  主色: #E0E0E0、#402020、#0020A0; 人脸 0 个; 疑似实景/照片
```

---

## 📁 项目结构

```
local-vision/
├── SKILL.md                 # ZCode Skill 配置（AI agent 使用说明）
├── README.md                # 项目文档（你在看这个）
├── agents/
│   └── openai.yaml          # UI 元数据
└── scripts/
    ├── analyze.py           # CLI 入口（单文件 & 目录扫描）
    └── local_vision/
        ├── __init__.py
        ├── analyzer.py      # 🧠 主编排器
        ├── captioner.py     # 🌐 BLIP 图像描述
        ├── detector.py      # 🎯 YOLOv8 物体检测
        ├── ocr.py           # 📖 PaddleOCR 文字识别
        ├── layout_analyzer.py  # 📐 UI 布局分析
        ├── features.py      # 🎨 OpenCV 基础特征
        └── requirements.txt
```

---

## 🔒 全程本地 · 零隐私泄露

- ✅ 图片**不出你的电脑**
- ✅ 不调用任何外部 LLM API
- ✅ 模型权重仅首次下载，之后完全离线
- ✅ 企业内网 / 涉密场景放心用

---

## ⚠️ 已知限制

| 限制 | 说明 |
|---|---|
| 🌐 BLIP 需联网首次下载 | ~1GB 模型权重，之后纯离线；可 `--no-caption` 跳过 |
| 📖 OCR 中文模型优先 | 英文设计图建议用 `lang="en"` 参数（自行修改 ocr.py） |
| 📐 布局分析是启发式 | 复杂/不规则设计可能不够精确，但常见布局覆盖良好 |
| 🐍 Python 3.13 | PaddleOCR 可能装不上，自动回退 easyocr |

---

## 🤝 License

MIT

---

<p align="center">
  <sub>Made with ❤️ for local-first AI · 纯本地 · 零隐私泄露 · 无需 GPU</sub>
</p>
