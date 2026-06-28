"""
Smart Document Q&A — Streamlit 主界面

基于 RAG（检索增强生成）的智能文档问答系统。
上传 PDF/TXT 文档，用自然语言提问，AI 基于文档内容给出带来源引用的回答。

运行方式:
    streamlit run app.py
"""

import streamlit as st
import config
from rag_engine import ingest_document, ask_question, clear_documents, get_current_file
from utils import format_token_count


# ================================================================
# 页面配置
# ================================================================
st.set_page_config(
    page_title="Smart Doc Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ================================================================
# 初始化 session_state
# ================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []  # 聊天历史

if "doc_loaded" not in st.session_state:
    st.session_state.doc_loaded = False  # 是否已加载文档

if "doc_info" not in st.session_state:
    st.session_state.doc_info = {}  # 文档信息

if "total_api_cost" not in st.session_state:
    st.session_state.total_api_cost = 0.0  # API 费用累计


# ================================================================
# 侧边栏：文档管理
# ================================================================
with st.sidebar:
    st.title("📚 Smart Doc Q&A")
    st.markdown("基于 RAG 的智能文档问答系统")
    st.divider()

    # ---- 文件上传 ----
    st.subheader("📄 上传文档")
    uploaded_file = st.file_uploader(
        "支持 PDF / TXT / Markdown / Python",
        type=["txt", "pdf", "md", "py"],
        help=f"最大文件大小: {config.MAX_FILE_SIZE_MB} MB",
    )

    if uploaded_file is not None:
        # 防止重复处理同一个文件
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"

        if st.session_state.get("_last_processed") == file_id:
            pass  # 已处理过，跳过
        elif uploaded_file.size > config.MAX_FILE_SIZE_MB * 1024 * 1024:
            st.error(f"文件过大（{uploaded_file.size / (1024 * 1024):.1f} MB），请上传小于 {config.MAX_FILE_SIZE_MB} MB 的文件。")
        elif uploaded_file.size == 0:
            st.error("文件为空，请上传包含内容的文件。")
        else:
            # 保存到临时文件
            import tempfile
            import os

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=f"_{uploaded_file.name}",
            ) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            # 处理文档
            with st.spinner("正在处理文档..."):
                result = ingest_document(tmp_path)

            # 清理临时文件
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

            if result["status"] == "ok":
                st.session_state._last_processed = file_id
                st.session_state.doc_loaded = True
                st.session_state.doc_info = {
                    "name": result["file_metadata"]["name"],
                    "size": result["file_metadata"]["size_display"],
                    "chunks": result["chunks_created"],
                    "tokens": result["total_tokens"],
                }
                st.session_state.messages = []
                st.success(result["message"])
                st.rerun()
            else:
                st.error(f"处理失败: {result['message']}")

    # ---- 文档状态 ----
    if st.session_state.doc_loaded:
        st.divider()
        st.subheader("📊 当前文档")
        info = st.session_state.doc_info
        st.markdown(f"**文件名:** {info['name']}")
        st.markdown(f"**大小:** {info['size']}")
        st.markdown(f"**文本块:** {info['chunks']} 块")
        st.markdown(f"**Token:** {format_token_count(info['tokens'])}")

        if st.button("🗑 清除文档", use_container_width=True):
            clear_documents()
            st.session_state.doc_loaded = False
            st.session_state.doc_info = {}
            st.session_state.messages = []
            st.rerun()

    # ---- 设置 ----
    st.divider()
    st.subheader("⚙️ 设置")
    new_top_k = st.slider(
        "检索文本块数量",
        min_value=1,
        max_value=10,
        value=config.TOP_K,
        help="每次检索返回多少个相关文本块。多一些能获得更全面的上下文，但会增加 token 消耗。",
    )
    config.TOP_K = new_top_k

    # ---- 关于 ----
    st.divider()
    st.markdown(
        """
        **技术栈:**
        - 🐍 Python + Streamlit
        - 🤖 OpenAI GPT-4o-mini
        - 🔢 text-embedding-3-small
        - 🗄️ ChromaDB 向量数据库

        **工作流程:**
        1. 上传文档 → 自动分块
        2. 文本块 → 向量化存储
        3. 提问 → 语义检索
        4. 检索结果 + LLM → 回答
        """
    )


# ================================================================
# 主区域：聊天界面
# ================================================================
st.title("💬 文档问答")

if not st.session_state.doc_loaded:
    # 空状态：引导用户上传
    st.info(
        """
        👋 **欢迎使用 Smart Doc Q&A！**

        这是一个基于 RAG 技术的智能文档问答系统。使用步骤：

        1. **上传文档** → 在左侧边栏上传 PDF 或 TXT 文件
        2. **等待处理** → 系统会自动将文档分块、向量化
        3. **开始提问** → 用自然语言提问，AI 会基于文档内容回答

        💡 **提示:** 你可以上传论文、技术文档、书籍章节、合同等任意文本文件。
        """
    )
else:
    # 渲染聊天历史
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # 如果是 AI 回答且有来源，展示来源
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📎 查看信息来源"):
                    for src in msg["sources"]:
                        score_pct = src.get("score", 0) * 100
                        st.markdown(f"**来源 {src['index']}** (相似度: {score_pct:.0f}%)")
                        st.text(src["text"])
                        st.divider()

    # 聊天输入框
    if question := st.chat_input("输入你的问题，基于文档内容回答..."):
        # 添加用户消息
        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        # 显示用户消息
        with st.chat_message("user"):
            st.markdown(question)

        # 生成回答
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                result = ask_question(question)

            if result["status"] == "ok":
                # 显示回答
                st.markdown(result["answer"])

                # 显示来源
                if result.get("sources"):
                    with st.expander("📎 查看信息来源"):
                        for src in result["sources"]:
                            score_pct = src.get("score", 0) * 100
                            st.markdown(f"**来源 {src['index']}** (相似度: {score_pct:.0f}%)")
                            st.text(src["text"])
                            st.divider()

                # 记录到聊天历史
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "usage": result.get("usage", {}),
                })

                # 更新 API 使用量
                usage = result.get("usage", {})
                if usage:
                    # 粗略估算费用: embedding ~$0.02/1M, gpt-4o-mini ~$0.15/1M input
                    prompt_tokens = usage.get("prompt_tokens", 0)
                    completion_tokens = usage.get("completion_tokens", 0)
                    cost = (prompt_tokens * 0.15 + completion_tokens * 0.6) / 1_000_000
                    st.session_state.total_api_cost += cost

            else:
                error_msg = result.get("message", "未知错误")
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"❌ {error_msg}",
                })

    # 底部状态栏
    if st.session_state.total_api_cost > 0:
        st.divider()
        st.caption(
            f"累计 API 费用: ${st.session_state.total_api_cost:.4f} | "
            f"模型: {config.LLM_MODEL} | "
            f"Embedding: {config.EMBEDDING_MODEL_NAME}"
        )


# ================================================================
# 启动检查
# ================================================================
if __name__ != "__main__":
    # 被 streamlit import 时也不做验证，由 streamlit 自己处理
    pass
