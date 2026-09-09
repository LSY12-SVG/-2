import os
import sys
import argparse
from pathlib import Path
from typing import List, Tuple

DEFAULT_LINES_PER_PAGE = 50
DEFAULT_FRONT_PAGES = 30
DEFAULT_BACK_PAGES = 30


PRIORITY_FILES = [
    "src/main.py",
    "src/optimizer.py",
    "src/prophet_model.py",
    "src/data_processor.py",
    "src/enhanced_data_processor.py",
    "src/hybrid_model.py",
    "src/weather_service.py",
    "src/weather_enhanced_predictor.py",
    "src/storage.py",
    "src/optimized_model_loader.py",
    "src/enhanced_pipeline.py",
    "src/inventory_manager.py",
    "src/model_validator.py",
    "src/api_server.py",
    "src/monitoring.py",
    "src/observability.py",
    "src/service_registry.py",
    "src/rate_limit.py",
    "src/circuit_breaker.py",
    "src/logging_setup.py",
]


def read_file_lines(path: Path) -> List[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # fallback for potential cp936 encoded files
        text = path.read_text(encoding="gbk", errors="ignore")
    return text.splitlines()


def collect_ordered_files(root: Path) -> List[Path]:
    # start with priority files that exist
    files: List[Path] = []
    for rel in PRIORITY_FILES:
        p = root / rel
        if p.exists():
            files.append(p)

    # add remaining .py files in src/ not already included
    src_dir = root / "src"
    if src_dir.exists():
        for p in sorted(src_dir.rglob("*.py")):
            if p not in files:
                files.append(p)
    return files


def slice_pages(
    files_with_lines: List[Tuple[Path, List[str]]],
    lines_per_page: int,
    page_count: int,
    from_end: bool = False,
) -> List[Tuple[int, Path, List[str]]]:
    """Return a list of pages: (page_index, file_path, lines)"""
    # Flatten with file markers
    flat: List[Tuple[Path, str]] = []
    ordering = files_with_lines if not from_end else list(reversed(files_with_lines))
    for fpath, lines in ordering:
        for ln in lines:
            flat.append((fpath, ln))

    pages: List[Tuple[int, Path, List[str]]] = []
    total_needed = lines_per_page * page_count
    if not flat:
        return pages

    # Determine slice range
    if not from_end:
        start_idx = 0
        end_idx = min(len(flat), total_needed)
        selected = flat[start_idx:end_idx]
    else:
        end_idx = len(flat)
        start_idx = max(0, end_idx - total_needed)
        selected = flat[start_idx:end_idx]

    # Chunk into pages
    page_num = 1
    i = 0
    while i < len(selected):
        chunk = selected[i : i + lines_per_page]
        # header file path = first line's file
        page_file = chunk[0][0] if chunk else ordering[0][0]
        page_lines = [c[1] for c in chunk]
        pages.append((page_num, page_file, page_lines))
        page_num += 1
        i += lines_per_page
    return pages


def render_html(
    pages: List[Tuple[int, Path, List[str]]],
    name: str,
    version: str,
    title: str,
) -> str:
    css = """
    <style>
    body { font-family: Consolas, 'Courier New', monospace; }
    .page { page-break-after: always; margin: 20px; position: relative; }
    .page-number { position: absolute; top: 8px; right: 20px; font-size: 12px; color: #333; }
    .first-header { font-size: 14px; color: #333; margin-bottom: 10px; }
    .name { font-size: 16px; font-weight: bold; }
    .version { font-size: 14px; }
    .code { border: 1px solid #ccc; padding: 8px; background: #f9f9f9; white-space: pre-wrap; }
    </style>
    """
    html_parts = ["<html><head><meta charset='utf-8'>", css, "</head><body>"]
    for page_index, file_path, lines in pages:
        code_block = "\n".join(lines)
        html_parts.append("<div class='page'>")
        # 页码右上角显示
        html_parts.append(f"<div class='page-number'>第{page_index}页</div>")
        # 仅第一页显示软件名称与版本（版本单独一行），不显示文件信息
        if page_index == 1:
            html_parts.append(
                f"<div class='first-header'><div class='name'>{name}</div><div class='version'>版本：{version}</div></div>"
            )
        html_parts.append(f"<pre class='code'>{escape_html(code_block)}</pre>")
        html_parts.append("</div>")
    html_parts.append("</body></html>")
    return "".join(html_parts)


def escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def main():
    parser = argparse.ArgumentParser(
        description="生成软著源程序识别材料（前30页+后30页）为可打印的HTML"
    )
    parser.add_argument("--name", required=True, help="软件名称")
    parser.add_argument("--version", required=True, help="版本号")
    parser.add_argument(
        "--lines-per-page",
        type=int,
        default=DEFAULT_LINES_PER_PAGE,
        help="每页行数（默认50）",
    )
    parser.add_argument(
        "--front-pages",
        type=int,
        default=DEFAULT_FRONT_PAGES,
        help="前部分页数（默认30）",
    )
    parser.add_argument(
        "--back-pages",
        type=int,
        default=DEFAULT_BACK_PAGES,
        help="后部分页数（默认30）",
    )
    parser.add_argument(
        "--root",
        default=str(Path.cwd()),
        help="项目根目录（默认当前工作目录）",
    )
    parser.add_argument(
        "--out-dir",
        default="output",
        help="输出目录（默认 output/）",
    )
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    files = collect_ordered_files(root)
    if not files:
        print("[ERROR] 未找到 src 目录下的 .py 文件")
        return 2

    files_with_lines: List[Tuple[Path, List[str]]] = []
    for f in files:
        try:
            lines = read_file_lines(f)
        except Exception as e:
            print(f"[WARN] 读取失败，跳过: {f} ({e})")
            continue
        # 过滤非常短的或非源码文件（但一般不需要）
        files_with_lines.append((f, lines))

    # 生成前30页
    front_pages = slice_pages(
        files_with_lines, args.lines_per_page, args.front_pages, from_end=False
    )

    # 生成后30页（从末尾向前）
    back_pages = slice_pages(
        files_with_lines, args.lines_per_page, args.back_pages, from_end=True
    )

    # 渲染HTML（分别与合并）
    front_html = render_html(front_pages, args.name, args.version, "源程序识别材料（前30页）")
    back_html = render_html(back_pages, args.name, args.version, "源程序识别材料（后30页）")

    # 合并页并重新编号为连续页码
    def renumber_pages(pages: List[Tuple[int, Path, List[str]]], start: int = 1) -> Tuple[List[Tuple[int, Path, List[str]]], int]:
        new_pages: List[Tuple[int, Path, List[str]]] = []
        idx = start
        for _, fpath, lines in pages:
            new_pages.append((idx, fpath, lines))
            idx += 1
        return new_pages, idx

    front_renum, next_idx = renumber_pages(front_pages, 1)
    back_renum, _ = renumber_pages(back_pages, next_idx)
    combined_html = render_html(front_renum + back_renum, args.name, args.version, "源程序识别材料（前后合并60页）")

    # 写入文件
    front_path = out_dir / "source_material_front.html"
    back_path = out_dir / "source_material_back.html"
    combined_path = out_dir / "source_material_combined.html"

    front_path.write_text(front_html, encoding="utf-8")
    back_path.write_text(back_html, encoding="utf-8")
    combined_path.write_text(combined_html, encoding="utf-8")

    # 清单
    manifest = out_dir / "source_material_manifest.txt"
    manifest.write_text(
        "软件名称: "
        + args.name
        + "\n版本号: "
        + args.version
        + "\n每页行数: "
        + str(args.lines_per_page)
        + "\n前页数: "
        + str(args.front_pages)
        + "\n后页数: "
        + str(args.back_pages)
        + "\n\n文件列表:\n"
        + "\n".join([p.as_posix() for p in files]),
        encoding="utf-8",
    )

    print("生成完成:")
    print("- ", front_path)
    print("- ", back_path)
    print("- ", combined_path)
    print("- ", manifest)
    print("\n提示: 使用浏览器打开 HTML，选择打印为 PDF，A4纵向，边距正常，确保每页页眉可见。")

    return 0


if __name__ == "__main__":
    sys.exit(main())