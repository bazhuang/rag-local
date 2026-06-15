"""
app/ui.py
Streamlit UI：知识库管理 + 文档上传 + 检索测试。
启动: streamlit run app/ui.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import httpx

API_BASE = "http://localhost:8000/api/v1"

# ── 页面配置 ──

st.set_page_config(page_title="RAG Local", page_icon="📚", layout="wide")

# ── 侧边栏 ──

with st.sidebar:
    st.header("设置")
    
    # 获取知识库列表
    try:
        resp = httpx.get(f"{API_BASE}/knowledge-bases", timeout=5)
        kbs = resp.json().get("items", [])
    except Exception:
        kbs = []
    
    kb_options = {kb["name"]: kb["id"] for kb in kbs}
    selected_kb_name = st.selectbox("选择知识库", list(kb_options.keys()) if kb_options else ["(无)"])
    selected_kb_id = kb_options.get(selected_kb_name)
    
    st.divider()
    
    top_k = st.slider("Top K", 1, 20, 5)
    use_expansion = st.checkbox("Query Expansion", value=True)
    
    st.divider()
    
    # 创建知识库
    st.subheader("新建知识库")
    new_kb_id = st.text_input("知识库 ID", placeholder="kb_xxx")
    new_kb_name = st.text_input("名称", placeholder="我的知识库")
    new_kb_desc = st.text_input("描述", placeholder="可选")
    if st.button("创建"):
        if new_kb_id and new_kb_name:
            try:
                httpx.post(f"{API_BASE}/knowledge-bases", json={
                    "id": new_kb_id, "name": new_kb_name, "description": new_kb_desc
                }, timeout=5)
                st.success(f"知识库 {new_kb_name} 创建成功")
                st.rerun()
            except Exception as e:
                st.error(f"创建失败: {e}")

# ── 主区域 ──

st.title("📚 RAG Local 检索系统")

if not selected_kb_id:
    st.info("请先在侧边栏创建或选择一个知识库")
    st.stop()

# ── Tab 1: 文档管理 ──

tab_docs, tab_search = st.tabs(["📄 文档管理", "🔍 检索测试"])

with tab_docs:
    # 上传
    st.subheader("上传文档")
    uploaded_files = st.file_uploader(
        "选择文件（支持 txt/md/pdf/docx）",
        type=["txt", "md", "pdf", "docx"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        for f in uploaded_files:
            if st.button(f"上传 {f.name}", key=f"upload_{f.name}"):
                try:
                    resp = httpx.post(
                        f"{API_BASE}/knowledge-bases/{selected_kb_id}/documents",
                        files={"file": (f.name, f.getvalue())},
                        timeout=30,
                    )
                    data = resp.json()
                    st.success(f"已上传: {f.name} -> {data.get('document_id')}")
                    st.info("文档正在后台处理中，稍等几秒后刷新查看状态")
                except Exception as e:
                    st.error(f"上传失败: {e}")

    # 文档列表
    st.subheader("文档列表")
    if st.button("刷新"):
        st.rerun()
    
    try:
        resp = httpx.get(f"{API_BASE}/knowledge-bases/{selected_kb_id}/documents", timeout=5)
        docs = resp.json().get("items", [])
    except Exception:
        docs = []
    
    if not docs:
        st.info("暂无文档")
    else:
        for doc in docs:
            status_emoji = {
                "uploaded": "📤", "parsing": "🔄", "chunking": "✂️",
                "embedding": "🧮", "indexed": "✅", "failed": "❌"
            }.get(doc["status"], "❓")
            
            with st.expander(f"{status_emoji} {doc['file_name']} ({doc['status']})"):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(f"**文档ID**: {doc['id']}")
                    st.write(f"**类型**: {doc['file_type']}")
                    st.write(f"**Chunks**: {doc.get('chunk_count', 0)}")
                    st.write(f"**创建时间**: {doc['created_at'][:19]}")
                    if doc.get("error_message"):
                        st.error(f"错误: {doc['error_message']}")
                with col2:
                    if st.button("重新索引", key=f"reidx_{doc['id']}"):
                        httpx.post(f"{API_BASE}/documents/{doc['id']}/reindex", timeout=10)
                        st.info("重新索引中...")
                    if st.button("删除", key=f"del_{doc['id']}"):
                        httpx.delete(f"{API_BASE}/documents/{doc['id']}", timeout=10)
                        st.success("已删除")
                        st.rerun()

with tab_search:
    st.subheader("检索测试")
    
    query = st.text_input("输入查询", key="query_input", placeholder="西红柿有什么营养？")
    
    col1, col2 = st.columns([1, 4])
    with col1:
        search_btn = st.button("搜索", type="primary")
    
    # 搜索按钮点击，或快捷测试点击(会置 quick_triggered)都触发检索；pop 取完即清，避免每次重跑都搜
    triggered = search_btn or st.session_state.pop("quick_triggered", False)
    if triggered and query:
        with st.spinner("检索中..."):
            try:
                resp = httpx.post(f"{API_BASE}/search", json={
                    "knowledge_base_id": selected_kb_id,
                    "query": query,
                    "top_k": top_k,
                    "use_query_expansion": use_expansion,
                }, timeout=30)
                data = resp.json()
                
                if data.get("expanded_query"):
                    st.caption(f"扩展查询: {data['expanded_query']}")
                
                results = data.get("results", [])
                if not results:
                    st.warning("未找到相关结果")
                else:
                    for i, item in enumerate(results):
                        score = item["score"]
                        source = item.get("source", {})
                        
                        # 分数颜色
                        if score >= 0.7:
                            score_color = "green"
                        elif score >= 0.5:
                            score_color = "orange"
                        else:
                            score_color = "red"
                        
                        with st.container():
                            st.markdown(f"**[{i+1}]** :{score_color}[{score:.4f}]")
                            st.write(item["text"])
                            
                            meta_parts = []
                            if source.get("file_name"):
                                meta_parts.append(f"📄 {source['file_name']}")
                            if source.get("title_path"):
                                meta_parts.append(f"📍 {source['title_path']}")
                            if source.get("page_number"):
                                meta_parts.append(f"📖 第{source['page_number']}页")
                            meta_parts.append(f"🆔 {item['document_id']}")
                            
                            st.caption(" | ".join(meta_parts))
                            
                            st.divider()
                
            except Exception as e:
                st.error(f"检索失败: {e}")
    
    # 快捷测试
    st.subheader("快捷测试")
    quick_queries = [
        "西红柿有什么营养？",
        "西红柿可以怎么吃？",
        "黄瓜怎么吃？",
        "苹果有什么营养？",
        "番茄红素来自什么食物？",
    ]
    def apply_quick(q):
        st.session_state["query_input"] = q
        st.session_state["quick_triggered"] = True

    cols = st.columns(len(quick_queries))
    for col, q in zip(cols, quick_queries):
        with col:
            st.button(q, key=f"quick_{q}", on_click=apply_quick, args=(q,))
