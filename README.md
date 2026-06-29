# 心理咨询辅助智能体

基于 **RAG + Hybrid Search + LangChain Agent + Ollama** 的本地化心理健康辅助服务，对应简历项目「基于 RAG 与大模型的心理咨询辅助智能体研发」。

## 功能概览

| 模块 | 实现 |
|------|------|
| 垂直知识库 | CBT、正念减压等 Markdown 语料，递归字符分块 |
| Embedding | sentence-transformers 多语言模型 |
| 向量存储 | ChromaDB 持久化 |
| Hybrid RAG | 向量检索 + BM25 关键词检索融合 |
| Rerank | Cross-Encoder 重排序 |
| Prompt 工程 | 角色设定、拒答规则、引用约束 |
| Agent 工具 | 呼吸训练、情绪记录、危机干预、知识检索 |
| 安全边界 | 危机关键词检测、诊断/处方拒答 |
| 服务部署 | FastAPI + Ollama (Qwen2.5-7B) 本地推理 |

## 快速开始

### 1. 环境准备

```bash
cd psy-counseling-agent
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
copy .env.example .env
```

### 2. 启动 Ollama 并拉取模型

```bash
ollama serve
ollama pull qwen2.5:7b
```

### 3. 构建知识库

```bash
python scripts/build_knowledge_base.py --reset
```

首次运行会自动下载 Embedding 与 Rerank 模型。

### 4. 启动服务

```bash
python -m src.main
```

浏览器访问 http://localhost:8000

## API

### `GET /api/health`

检查服务、知识库、Ollama 状态。

### `POST /api/chat`

```json
{
  "message": "我很焦虑，能做个呼吸练习吗？",
  "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
  "session_id": "optional"
}
```

响应包含 `reply`、`tool_used`、`sources`、`safety_level`、`latency_ms`。

## 项目结构

```
psy-counseling-agent/
├── config/settings.yaml      # RAG / Agent / 安全参数
├── data/knowledge/           # 心理学知识语料
├── data/chroma_db/           # 向量库（构建后生成）
├── data/emotion_logs/        # 情绪日记 JSONL
├── scripts/build_knowledge_base.py
├── src/
│   ├── rag/                  # 分块、Embedding、Hybrid、Rerank
│   ├── agent/                # Prompt、工具、安全、编排
│   ├── llm/                  # Ollama 客户端
│   ├── api/                  # FastAPI 路由
│   └── main.py
└── static/index.html         # Web 聊天界面
```

## 免责声明

本系统仅供心理健康科普与自助练习参考，**不能替代专业心理咨询、精神科诊断或危机干预**。若您有自杀、自伤念头或严重心理困扰，请立即联系专业机构或拨打心理援助热线。
