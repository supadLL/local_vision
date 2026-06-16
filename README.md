# 🔍 Local Vision — 给文本 LLM 装上"眼睛"

> *Give any text-only LLM the ability to "see" images.*
> *让任何纯文本 LLM 也能"看懂"图片。*

---

## 🎯 一句话说清楚

图片 → 本地 CV 模型 → 结构化中文文本 → 喂给任意文本 LLM → LLM 能"看懂"图片了

```
🖼️ 图片 → 🤖 [BLIP+YOLO+OCR+布局分析] → 📝 结构化档案 → 💬 你的 LLM
```

---

## 🚀 快速开始

```bash
# 1. 安装依赖
pip install -r scripts/local_vision/requirements.txt

# 2. 分析图片（目录扫描模式 — 推荐）
python scripts/analyze.py --scan-dir "你的图片目录" --no-caption --no-detection

# 3. 或单文件模式
python scripts/analyze.py "图片.png" --no-caption --no-detection
```

## ⚠️ ZCode / Claude Code 用户重要提示

如果你的 LLM 不支持图片输入（如 deepseek-v4-pro），**对话中不要直接提图片文件名或路径**，框架会拦截导致 400 错误。用 `--scan-dir` 模式即可避免。

详见 [README.md](scripts/local_vision/README.md)

---

## 📁 项目结构

```
local-vision/
├── SKILL.md          ← ZCode Skill 配置
├── README.md         ← 项目主文档（你在看这个）
├── agents/
└── scripts/
    ├── analyze.py    ← CLI 入口
    └── local_vision/ ← 核心模块
```

完整文档在 [scripts/local_vision/README.md](scripts/local_vision/README.md)

---

## 🔒 全程本地 · 零隐私泄露

图片不出你的电脑，不调用任何外部 API，模型权重首次下载后完全离线。

## 🤝 License

MIT
