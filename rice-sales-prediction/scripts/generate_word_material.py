import os
import sys
import argparse
from pathlib import Path
from typing import List, Tuple
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE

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
        text = path.read_text(encoding="gbk", errors="ignore")
    return text.splitlines()


def collect_ordered_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for rel in PRIORITY_FILES:
        p = root / rel
        if p.exists():
            files.append(p)
    
    # collect remaining .py files
    for p in root.rglob("*.py"):
        if p.is_file() and p not in files:
            files.append(p)
    
    return files


def slice_pages(
    files_with_lines: List[Tuple[Path, List[str]]],
    lines_per_page: int,
    page_count: int,
    from_end: bool = False,
) -> List[Tuple[int, Path, List[str]]]:
    all_lines = []
    for path, lines in files_with_lines:
        for line in lines:
            all_lines.append((path, line))
    
    if from_end:
        all_lines = all_lines[-page_count * lines_per_page:]
    else:
        all_lines = all_lines[:page_count * lines_per_page]
    
    pages = []
    for page_num in range(page_count):
        start_idx = page_num * lines_per_page
        end_idx = start_idx + lines_per_page
        page_lines = all_lines[start_idx:end_idx]
        
        if not page_lines:
            break
            
        current_file = page_lines[0][0]
        lines_for_page = [line for _, line in page_lines]
        pages.append((page_num + 1, current_file, lines_for_page))
    
    return pages


def create_word_document(
    pages: List[Tuple[int, Path, List[str]]],
    name: str,
    version: str,
    title: str,
) -> Document:
    doc = Document()
    
    # 设置页面边距
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)
    
    # 添加标题样式
    styles = doc.styles
    if 'Code' not in [s.name for s in styles]:
        code_style = styles.add_style('Code', WD_STYLE_TYPE.PARAGRAPH)
        code_font = code_style.font
        code_font.name = 'Consolas'
        code_font.size = Pt(9)
    
    # 添加标题页
    title_para = doc.add_paragraph()
    title_run = title_para.add_run(f"{name} {version}")
    title_run.font.size = Pt(16)
    title_run.bold = True
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    subtitle_para = doc.add_paragraph()
    subtitle_run = subtitle_para.add_run(title)
    subtitle_run.font.size = Pt(14)
    subtitle_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    doc.add_page_break()
    
    # 添加页面内容
    for page_num, file_path, lines in pages:
        # 添加页码（右上角）
        header_para = doc.add_paragraph()
        header_run = header_para.add_run(f"第 {page_num} 页")
        header_run.font.size = Pt(10)
        header_para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        
        # 添加代码内容
        for line in lines:
            code_para = doc.add_paragraph(line, style='Code')
        
        # 除了最后一页，都添加分页符
        if page_num < len(pages):
            doc.add_page_break()
    
    return doc


def main():
    parser = argparse.ArgumentParser(description="Generate Word source material")
    parser.add_argument("--lines-per-page", type=int, default=DEFAULT_LINES_PER_PAGE)
    parser.add_argument("--front-pages", type=int, default=DEFAULT_FRONT_PAGES)
    parser.add_argument("--back-pages", type=int, default=DEFAULT_BACK_PAGES)
    parser.add_argument("--out-dir", default="output")
    parser.add_argument("--name", default="大米销量预测与调配优化系统")
    parser.add_argument("--version", default="v1.0")
    
    args = parser.parse_args()
    
    root = Path.cwd()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    
    # 收集文件
    files = collect_ordered_files(root)
    files_with_lines = [(f, read_file_lines(f)) for f in files]
    
    # 生成前N页
    front_pages = slice_pages(files_with_lines, args.lines_per_page, args.front_pages, from_end=False)
    front_doc = create_word_document(front_pages, args.name, args.version, f"源代码材料（前{args.front_pages}页）")
    front_doc.save(out_dir / "source_material_front.docx")
    print(f"Generated: {out_dir / 'source_material_front.docx'}")
    
    # 生成后N页
    back_pages = slice_pages(files_with_lines, args.lines_per_page, args.back_pages, from_end=True)
    back_doc = create_word_document(back_pages, args.name, args.version, f"源代码材料（后{args.back_pages}页）")
    back_doc.save(out_dir / "source_material_back.docx")
    print(f"Generated: {out_dir / 'source_material_back.docx'}")
    
    # 生成合并版本
    combined_pages = slice_pages(files_with_lines, args.lines_per_page, args.front_pages + args.back_pages, from_end=False)
    combined_doc = create_word_document(combined_pages, args.name, args.version, f"源代码材料（合并{args.front_pages + args.back_pages}页）")
    combined_doc.save(out_dir / "source_material_combined.docx")
    print(f"Generated: {out_dir / 'source_material_combined.docx'}")
    
    # 生成清单文件
    manifest_path = out_dir / "source_material_manifest.txt"
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write(f"源代码材料生成清单\n")
        f.write(f"软件名称: {args.name}\n")
        f.write(f"版本: {args.version}\n")
        f.write(f"每页行数: {args.lines_per_page}\n")
        f.write(f"前页数: {args.front_pages}\n")
        f.write(f"后页数: {args.back_pages}\n")
        f.write(f"合并页数: {args.front_pages + args.back_pages}\n\n")
        f.write("包含的文件:\n")
        for i, file_path in enumerate(files, 1):
            f.write(f"{i:3d}. {file_path}\n")
    
    print(f"Generated: {manifest_path}")
    print("Word文档生成完成！")


if __name__ == "__main__":
    sys.exit(main())