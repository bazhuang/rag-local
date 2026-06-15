"""
app/keywords.py
同义词表加载（供查询扩展使用）。
"""

import json
import os

SYNONYMS_PATH = "./data/synonyms.json"


def load_synonyms() -> dict[str, list[str]]:
    if os.path.exists(SYNONYMS_PATH):
        with open(SYNONYMS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}
