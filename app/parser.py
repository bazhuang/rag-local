"""
app/parser.py
文档解析：支持 txt / md / pdf / docx。
返回统一的 paragraphs 列表，每个元素含 text 和可选的 title_path / page_number。
"""

import os
import re
from typing import Optional


def parse_file(file_path: str) -> list[dict]:
    """
    解析文件，返回段落列表。
    每个段落: {"text": str, "title_path": str|None, "page_number": int|None, "level": int|None}
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        return _parse_txt(file_path)
    elif ext == ".md":
        return _parse_md(file_path)
    elif ext == ".pdf":
        return _parse_pdf(file_path)
    elif ext == ".docx":
        return _parse_docx(file_path)
    else:
        raise ValueError(f"不支持的文件类型: {ext}")


# ── TXT ──

def _parse_txt(file_path: str) -> list[dict]:
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    paragraphs = _split_paragraphs(text)
    return [{"text": p, "title_path": None, "page_number": None, "level": None} for p in paragraphs]


# ── Markdown ──

def _parse_md(file_path: str) -> list[dict]:
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    results = []
    current_title_path = []
    current_lines = []

    for line in lines:
        heading = re.match(r'^(#{1,6})\s+(.+)$', line.rstrip())
        if heading:
            # 保存之前的段落
            if current_lines:
                text = "".join(current_lines).strip()
                if text:
                    results.append({
                        "text": text,
                        "title_path": " > ".join(current_title_path) if current_title_path else None,
                        "page_number": None,
                        "level": None,
                    })
                current_lines = []

            level = len(heading.group(1))
            title = heading.group(2).strip()
            # 更新标题路径
            current_title_path = current_title_path[:level - 1]
            current_title_path.append(title)
        else:
            current_lines.append(line)

    # 最后一段
    if current_lines:
        text = "".join(current_lines).strip()
        if text:
            results.append({
                "text": text,
                "title_path": " > ".join(current_title_path) if current_title_path else None,
                "page_number": None,
                "level": None,
            })

    return results


# ── PDF ──

def _parse_pdf(file_path: str) -> list[dict]:
    import fitz  # PyMuPDF
    doc = fitz.open(file_path)
    results = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        paragraphs = _split_paragraphs(text)
        for p in paragraphs:
            results.append({
                "text": p,
                "title_path": None,
                "page_number": page_num + 1,
                "level": None,
            })
    doc.close()
    return results


# ── DOCX ──

def _parse_docx(file_path: str) -> list[dict]:
    from docx import Document
    doc = Document(file_path)

    current_title_path = []
    results = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue

        style = para.style.name if para.style else ""
        # 判断是否为标题
        if style.startswith("Heading"):
            try:
                level = int(style.replace("Heading", "").strip())
                title = text
                current_title_path = current_title_path[:level - 1]
                current_title_path.append(title)
            except ValueError:
                pass
        else:
            results.append({
                "text": text,
                "title_path": " > ".join(current_title_path) if current_title_path else None,
                "page_number": None,
                "level": None,
            })

    # 处理表格
    for table in doc.tables:
        table_md = _table_to_markdown(table)
        if table_md:
            results.append({
                "text": table_md,
                "title_path": " > ".join(current_title_path) if current_title_path else None,
                "page_number": None,
                "level": None,
            })

    return results


def _table_to_markdown(table) -> str:
    rows = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        rows.append("| " + " | ".join(cells) + " |")
    if len(rows) >= 2:
        header_sep = "| " + " | ".join("---" for _ in table.rows[0].cells) + " |"
        rows.insert(1, header_sep)
    return "\n".join(rows)


# ── 工具函数 ──

def _split_paragraphs(text: str) -> list[str]:
    """按连续空行分段。"""
    parts = re.split(r'\n\s*\n', text)
    return [p.strip() for p in parts if p.strip()]
