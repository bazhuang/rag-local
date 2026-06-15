# RAG Local

一个纯本地的知识库检索（RAG）系统：上传文档（txt / md / pdf / docx）→ 自动解析切分 + 向量化 → 语义检索。所有组件（嵌入模型、向量库、元数据）都跑在本机，不依赖任何外部 API。

## 功能

- 📚 多知识库管理（创建 / 选择 / 删除）
- 📄 文档上传与后台索引（支持 txt / md / pdf / docx）
- 🔍 语义检索（bge-m3 向量 + 同义词查询扩展）
- 🖥️ Streamlit Web 界面 + FastAPI REST API
- 🔄 重建索引、重新索引单文档

## 架构

| 组件 | 说明 |
|------|------|
| FastAPI (`app/server.py`) | REST API：知识库 / 文档 / 检索 |
| Streamlit (`app/ui.py`) | Web 界面 |
| Qdrant（本地模式） | 向量存储与余弦相似度检索 |
| bge-m3 | 文本嵌入模型，1024 维，位于 `models/embedding/` |
| SQLite (`data/sqlite/`) | 知识库 / 文档 / chunk 元数据 |
| 同义词扩展 (`data/synonyms.json`) | 查询扩展，如「西红柿 ↔ 番茄」 |

## 目录结构

```
rag-local/
├── run.sh                 # 启动 / 停止脚本
├── app/
│   ├── server.py          # FastAPI 服务
│   ├── ui.py              # Streamlit 界面
│   ├── search.py          # 检索（查询扩展 + 向量检索）
│   ├── embedding.py       # bge-m3 嵌入
│   ├── qdrant.py          # Qdrant 客户端单例
│   ├── database.py        # SQLite 操作
│   ├── keywords.py        # 同义词加载
│   ├── parser.py          # 文档解析（txt/md/pdf/docx）
│   └── chunker.py         # 文本切分
├── scripts/               # 命令行工具（见下文）
├── data/
│   ├── synonyms.json      # 同义词表
│   ├── sqlite/            # SQLite 数据库
│   ├── qdrant_storage/    # Qdrant 本地存储
│   └── files/             # 上传的原始文件
└── models/embedding/Xorbits/bge-m3/   # 嵌入模型
```

## 环境准备

需要 **Python 3.10+**（已在 3.14 测试）。

### 1. 创建虚拟环境

```bash
python3 -m venv .venv
```

### 2. 安装依赖

```bash
.venv/bin/pip install fastapi uvicorn streamlit qdrant-client \
    sentence-transformers httpx pydantic python-docx PyMuPDF
```

### 3. 准备嵌入模型

模型需放在 `models/embedding/Xorbits/bge-m3/`（BAAI/bge-m3）。若目录为空，用 ModelScope 下载：

```bash
.venv/bin/pip install modelscope
.venv/bin/modelscope download --model Xorbits/bge-m3 \
    --local_dir models/embedding/Xorbits/bge-m3
```

## 启动服务

```bash
./run.sh
```

首次运行若提示权限不足，先 `chmod +x run.sh`（或用 `bash run.sh`）。

脚本会后台启动 API 和 UI，并等待就绪。启动成功后：

| 服务 | 地址 |
|------|------|
| Web 界面 (Streamlit) | http://localhost:8501 |
| API | http://localhost:8000 |
| API 文档 (Swagger) | http://localhost:8000/docs |

浏览器打开 **http://localhost:8501** 即可使用。

## 管理服务

```bash
./run.sh status    # 查看运行状态
./run.sh stop      # 停止
./run.sh restart   # 重启
```

进程号记录在 `.run/`，日志在 `logs/api.log`、`logs/ui.log`。

## 使用流程

1. **侧边栏**「新建知识库」→ 填 ID / 名称 / 描述 → 创建
2. **文档管理** tab → 上传文件（后台自动解析、切分、向量化，几秒后刷新看状态）
3. **检索测试** tab → 输入查询或点「快捷测试」按钮 → 查看命中的 chunk 和相似度分数

> 检索支持同义词扩展：搜「西红柿」会自动补「番茄」再检索（可在侧边栏开关 Query Expansion）。

## 命令行工具（`scripts/`）

```bash
.venv/bin/python scripts/index_kb.py                     # 建 demo 知识库（食物）并索引
.venv/bin/python scripts/index_file.py <文件路径>          # 索引单个文件
.venv/bin/python scripts/rebuild_index.py                # 重建全部向量索引（刷新 payload / 换模型后用）
.venv/bin/python scripts/search_kb.py                    # 命令行检索测试
.venv/bin/python scripts/delete_document.py <doc_id>     # 删除文档
```

> ⚠️ Qdrant 本地模式对存储目录加**排他锁**。运行 `scripts/*` 前请先 `./run.sh stop`，否则会报 `AlreadyLocked`。

## 检索原理

```
查询文本
  → 同义词扩展（data/synonyms.json，如「西红柿」→「西红柿 番茄」）
  → bge-m3 向量化（归一化）
  → Qdrant 余弦相似度检索（按 knowledge_base_id 过滤）
  → Top-K 结果
```

语义匹配来自两层：① 同义词表的精确扩展；② bge-m3 模型本身学到的语义近似（即使关闭扩展，也能召回近义表达）。
