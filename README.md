# 📚 Smart Doc Q&A — 智能文档问答系统

基于 **RAG（Retrieval-Augmented Generation，检索增强生成）** 的智能文档问答系统。上传 PDF/TXT 文档后，用自然语言提问，AI 基于文档内容给出带来源引用的回答。

> 🎯 本项目适合作为 **AI / 数据分析方向** 的简历项目，展示了 LLM 应用开发、向量数据库、Embedding、RAG 等热门技术的实践能力。

---

## ✨ 核心功能

- 📄 **多格式支持** — PDF、TXT、Markdown、Python 文件
- 🔪 **智能分块** — 递归文本分割，token 精确计数，上下文重叠
- 🔢 **向量化存储** — 基于 ChromaDB 的持久化语义索引
- 💬 **自然语言问答** — 用大白话提问，AI 给出准确回答
- 📎 **来源引用** — 每个回答都标注信息来源，可追溯
- 🎨 **友好的 Web 界面** — 基于 Streamlit 的聊天式交互

---

## 🏗️ 技术架构

```
用户上传文档 (PDF/TXT)
    │
    ▼
┌─────────────────────────────────────┐
│ 1. 文档处理 (document_processor)    │  ← PyPDF2
│    提取纯文本                       │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│ 2. 文本分块 (text_splitter)         │  ← tiktoken
│    递归分割 + 上下文重叠            │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│ 3. 向量化 (embedding_service)       │  ← OpenAI Embedding API
│    文本 → 1536维向量                │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│ 4. 存储 (vector_store)              │  ← ChromaDB
│    持久化到本地向量数据库           │
└─────────────────────────────────────┘

用户提问
    │
    ▼
┌─────────────────────────────────────┐
│ 5. 语义检索                        │  ← ChromaDB
│    问题向量化 → 相似度搜索         │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│ 6. 生成回答 (llm_service)           │  ← OpenAI GPT-4o-mini
│    检索上下文 + 用户问题 → AI回答  │
└─────────────────────────────────────┘
```

### 技术栈

| 组件 | 技术 | 说明 |
|---|---|---|
| UI 框架 | **Streamlit** | 纯 Python，零前端代码 |
| 大语言模型 | **OpenAI GPT-4o-mini** | $0.15/1M tokens |
| 文本向量化 | **OpenAI text-embedding-3-small** | 1536维，$0.02/1M tokens |
| 向量数据库 | **ChromaDB** | 本地运行，SQLite 持久化 |
| Token 计算 | **tiktoken** | OpenAI 官方分词器 |
| PDF 解析 | **PyPDF2** | 轻量级 PDF 文本提取 |

### 为什么不用 LangChain？

本项目**刻意不使用 LangChain**，所有核心逻辑（递归文本分块、RAG 流水线）都是手写实现。这样做的目的是：
- 🧠 **理解原理** — 知道 RAG 底层到底怎么工作
- 💬 **面试加分** — 能讲清楚技术细节而非"我只是调了个库"
- 📦 **轻量** — 避免 50MB+ 的依赖

---

## 🚀 快速开始

### 前提条件

- Python 3.10+
- OpenAI API Key（[免费注册获取 $5 额度](https://platform.openai.com/api-keys)）

### 安装

```bash
# 1. 克隆项目
git clone https://github.com/你的用户名/smart-doc-qa.git
cd smart-doc-qa

# 2. 创建虚拟环境
python -m venv .venv

# 3. 激活虚拟环境
# Windows:
.venv\Scripts\activate
# Mac/Linux:
source .venv/bin/activate

# 4. 安装依赖
pip install -r requirements.txt

# 5. 配置 API Key
cp .env.example .env
# 编辑 .env 文件，填入你的 OpenAI API Key:
# OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxx

# 6. 运行应用
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`，开始使用！

### 使用步骤

1. **上传文档** — 在左侧边栏上传 PDF 或 TXT 文件
2. **等待处理** — 系统自动分块、向量化（几秒到几十秒）
3. **开始提问** — 在聊天框用自然语言提问
4. **查看来源** — 点击"查看信息来源"追溯答案出处

---

## 📁 项目结构

```
smart-doc-qa/
├── app.py                    # Streamlit 主界面
├── config.py                 # 配置中心（API Key, 常量）
├── rag_engine.py             # RAG 编排器（完整流水线）
├── document_processor.py     # 文档加载（PDF/TXT → 纯文本）
├── text_splitter.py          # 文本分块（递归分割器）
├── embedding_service.py      # OpenAI Embedding API 封装
├── vector_store.py           # ChromaDB 增删查管理
├── llm_service.py            # LLM 对话 + Prompt 工程
├── utils.py                  # 工具函数
├── requirements.txt          # 依赖清单
├── .env.example              # API Key 模板
├── .gitignore                # Git 忽略规则
├── README.md                 # 项目文档
└── tests/
    ├── conftest.py           # 测试配置
    ├── fixtures/
    │   └── sample.txt        # 测试用样本文档
    ├── test_text_splitter.py
    ├── test_document_processor.py
    ├── test_vector_store.py
    └── test_rag_engine.py
```

---

## 🧪 运行测试

```bash
# 运行所有测试
pytest tests/ -v

# 运行测试 + 覆盖率报告
pip install pytest-cov
pytest tests/ --cov=. --cov-report=html
```

---

## 🎯 面试亮点

当你在面试中介绍这个项目时，可以重点说：

1. **RAG 原理** — "我实现了一个完整的 RAG 系统，包括递归文本分块、向量化存储、语义检索和上下文增强生成"
2. **手写核心算法** — "文本分块器是我自己实现的，用了递归字符分割算法，按段落→句子→单词的优先级逐级切分"
3. **向量数据库** — "我用 ChromaDB 做向量存储和相似度搜索，选择了余弦距离作为度量方式"
4. **Prompt 工程** — "系统指令要求模型只基于提供的文档上下文回答，不知道就说不知道，这是防止 AI 幻觉的关键"
5. **工程实践** — "项目有完整的测试覆盖（29 个测试用例），异常处理，API Key 安全管理"

---

## 🔮 后续扩展方向

- [ ] 支持更多文件格式（DOCX, CSV, HTML）
- [ ] 多文档同时上传和交叉查询
- [ ] 流式输出（逐字显示回答）
- [ ] 对话历史导出
- [ ] 支持本地模型（Ollama）
- [ ] 添加用户认证
- [ ] Docker 容器化部署
- [ ] 部署到 Streamlit Cloud

---

## 📄 License

MIT License — 自由使用、修改和分享。

---

⭐ 如果这个项目对你有帮助，欢迎给个 Star！
