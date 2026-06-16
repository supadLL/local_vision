"""CLI wrapper for local_vision — analyze an image and print the structured profile."""
import sys
import os
from pathlib import Path

# Add skill's scripts dir to path so local_vision can be imported
_scripts_dir = os.path.dirname(os.path.abspath(__file__))
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

from local_vision import analyze_image

# Supported image extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff", ".tif"}


def scan_images(directory: str, recursive: bool = False) -> list[str]:
    """Find all image files in a directory.

    Args:
        directory: Path to the directory to scan.
        recursive: If True, also scan subdirectories.

    Returns:
        Sorted list of absolute paths to image files.
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        print(f"[错误] 目录不存在: {directory}", file=sys.stderr)
        sys.exit(1)
    if not dir_path.is_dir():
        print(f"[错误] 路径不是目录: {directory}", file=sys.stderr)
        sys.exit(1)

    images = []
    if recursive:
        glob_iter = dir_path.rglob("*")
    else:
        glob_iter = dir_path.glob("*")

    for f in sorted(glob_iter):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(str(f.resolve()))

    return images


def parse_flags(argv: list[str]) -> dict:
    """Parse boolean flags from CLI args. Returns a kwargs dict for analyze_image."""
    flags = argv[2:] if len(argv) > 2 else []
    kwargs = {}
    if "--no-caption" in flags:
        kwargs["enable_caption"] = False
    if "--no-detection" in flags:
        kwargs["enable_detection"] = False
    if "--no-ocr" in flags:
        kwargs["enable_ocr"] = False
    if "--no-features" in flags:
        kwargs["enable_features"] = False
    return kwargs


def print_usage():
    print(
        "用法:\n"
        "  python analyze.py <image_path> [--no-caption] [--no-detection] [--no-ocr] [--no-features]\n"
        "  python analyze.py --scan-dir <directory> [-r] [--no-caption] [--no-detection] [--no-ocr] [--no-features]\n"
        "\n"
        "模式:\n"
        "  单文件模式:  直接分析一张图片，输出图片档案到 stdout。\n"
        "  目录扫描模式: 扫描目录下所有图片，依次分析并输出。\n"
        "              推荐在 LLM 不支持图片输入时使用此模式，避免框架层拦截图片路径。\n"
        "\n"
        "选项:\n"
        "  --scan-dir DIR   扫描目录（自动发现图片文件）\n"
        "  -r, --recursive  递归扫描子目录（仅与 --scan-dir 配合使用）\n"
        "  --no-caption     跳过 BLIP 描述（省 ~5s + 1GB RAM）\n"
        "  --no-detection   跳过 YOLOv8 物体检测\n"
        "  --no-ocr         跳过 OCR 文字识别\n"
        "  --no-features    跳过 OpenCV 特征提取\n",
        file=sys.stderr,
    )


def main():
    if len(sys.argv) < 2:
        print_usage()
        sys.exit(1)

    # ── 目录扫描模式 ──
    if "--scan-dir" in sys.argv:
        try:
            dir_idx = sys.argv.index("--scan-dir")
        except ValueError:
            print("[错误] --scan-dir 需要提供一个目录路径", file=sys.stderr)
            sys.exit(1)

        if dir_idx + 1 >= len(sys.argv):
            print("[错误] --scan-dir 需要提供一个目录路径", file=sys.stderr)
            sys.exit(1)

        scan_dir = sys.argv[dir_idx + 1]
        recursive = "-r" in sys.argv or "--recursive" in sys.argv

        images = scan_images(scan_dir, recursive)
        if not images:
            print(f"[信息] 目录中未找到图片文件 ({', '.join(IMAGE_EXTENSIONS)}): {scan_dir}", file=sys.stderr)
            sys.exit(0)

        # Build kwargs (filter out --scan-dir, its value, -r, --recursive)
        scan_flags = {"--scan-dir", scan_dir, "-r", "--recursive"}
        filtered_argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a not in scan_flags]
        kwargs = parse_flags(filtered_argv)

        print(f"[目录扫描] 找到 {len(images)} 张图片:\n", file=sys.stderr)
        for img in images:
            print(f"  - {img}", file=sys.stderr)
        print(file=sys.stderr)
        sys.stderr.flush()

        for img in images:
            profile = analyze_image(img, **kwargs)
            print(profile)
            print()  # blank line between images

        return

    # ── 单文件模式 ──
    image_path = sys.argv[1]
    kwargs = parse_flags(sys.argv)
    profile = analyze_image(image_path, **kwargs)
    print(profile)


if __name__ == "__main__":
    main()
