"""
app/chunker.py
文本切分：按标题/段落/句子，带 overlap。
"""

import re
from typing import Optional


def chunk_paragraphs(
    paragraphs: list[dict],
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[dict]:
    """
    将解析后的 paragraphs 切分为 chunks。
    优先按段落边界切，超出 chunk_size 时按句子切。
    
    返回: [{"text", "title_path", "page_number", "chunk_index", "token_count"}]
    """
    chunks = []
    current_text = ""
    current_meta = {}  # 继承第一个 paragraph 的元数据

    for para in paragraphs:
        text = para["text"]
        if not text:
            continue

        # 如果当前 chunk 为空，直接开始
        if not current_text:
            current_text = text
            current_meta = {
                "title_path": para.get("title_path"),
                "page_number": para.get("page_number"),
            }
            continue

        # 尝试合并
        merged = current_text + "\n\n" + text
        merged_len = _count_chars(merged)

        if merged_len <= chunk_size:
            current_text = merged
        else:
            # 当前 chunk 已满，保存
            _flush_chunk(chunks, current_text, current_meta)

            # overlap：从当前 chunk 尾部取 overlap 长度
            overlap_text = _take_tail(current_text, chunk_overlap)

            current_text = overlap_text + "\n\n" + text if overlap_text else text
            current_meta = {
                "title_path": para.get("title_path"),
                "page_number": para.get("page_number"),
            }

    # 最后一个 chunk
    if current_text:
        _flush_chunk(chunks, current_text, current_meta)

    # 设置 chunk_index 和 token_count
    for i, chunk in enumerate(chunks):
        chunk["chunk_index"] = i
        chunk["token_count"] = _count_chars(chunk["text"])

    return chunks


def _flush_chunk(chunks: list, text: str, meta: dict):
    """将当前文本切分保存为 chunk（如果超长则按句子再切）。"""
    text = text.strip()
    if not text:
        return

    # 如果超长，按句子拆分
    if _count_chars(text) > 800:  # 硬上限
        sentences = _split_sentences(text)
        sub_chunks = _merge_sentences(sentences, max_chars=600, overlap_chars=100)
        for sc in sub_chunks:
            chunks.append({
                "text": sc,
                "title_path": meta.get("title_path"),
                "page_number": meta.get("page_number"),
            })
    else:
        chunks.append({
            "text": text,
            "title_path": meta.get("title_path"),
            "page_number": meta.get("page_number"),
        })


def _merge_sentences(sentences: list[str], max_chars: int = 600, overlap_chars: int = 100) -> list[str]:
    """将句子合并为不超过 max_chars 的 chunk，带 overlap。"""
    result = []
    current = ""

    for sent in sentences:
        if not current:
            current = sent
            continue

        merged = current + sent
        if _count_chars(merged) <= max_chars:
            current = merged
        else:
            result.append(current.strip())
            # overlap
            tail = _take_tail(current, overlap_chars)
            current = (tail + sent) if tail else sent

    if current.strip():
        result.append(current.strip())

    return result


def _split_sentences(text: str) -> list[str]:
    """按中英文标点分句。"""
    parts = re.split(r'([。！？\n])', text)
    sentences = []
    for i in range(0, len(parts) - 1, 2):
        s = parts[i] + parts[i + 1]
        if s.strip():
            sentences.append(s)
    # 最后一段
    if len(parts) % 2 == 1 and parts[-1].strip():
        sentences.append(parts[-1])
    return sentences


def _count_chars(text: str) -> int:
    """粗略估计字符数（中文约等于 token 数）。"""
    return len(text)


def _take_tail(text: str, max_chars: int) -> str:
    """从文本尾部取最多 max_chars 字符。"""
    if len(text) <= max_chars:
        return text
    # 尝试从最近的句号/换行处切
    tail = text[-max_chars:]
    # 找第一个句子边界
    for sep in ["。", "！", "？", "\n"]:
        idx = tail.find(sep)
        if 0 < idx < len(tail) - 1:
            return tail[idx + 1:].strip()
    return tail
