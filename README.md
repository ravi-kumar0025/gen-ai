# Gen-AI Learning Repository

A hands-on repository documenting my journey of learning and building with **Generative AI, Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), and AI Agents**.

The goal is to understand the underlying concepts, implement them using Python, and gradually build practical AI applications.

## Repository Structure

| Folder | Description |
|---|---|
| `1_prompting/` | Prompt engineering and LLM interaction fundamentals |
| `2_agents/` | AI agents, tool calling, and agent workflows |
| `3_run_locally/` | Running and experimenting with local LLMs |
| `4_finetunning/` | LLM fine-tuning experiments |
| `5_rag/` | Building Retrieval-Augmented Generation pipelines |
| `9_tracing-ai-apps/` | Tracing, monitoring, and debugging AI applications |
| `advance-rag/` | Advanced RAG techniques and retrieval strategies |
| `langGraph/` | Building stateful agent workflows using LangGraph |
| `langGraph-v2/` | Further LangGraph experiments |
| `MCP-server/` | Building Model Context Protocol servers |
| `raviKumar/` | Personal experiments and private learning material (not tracked by Git) |

## Technologies & Tools

- **Language:** Python
- **LLM Frameworks:** LangChain, LangGraph
- **Local LLMs:** Ollama
- **Vector Database:** Qdrant
- **Memory:** Mem0
- **Protocols:** Model Context Protocol (MCP)
- **Observability:** LangSmith
- **Other:** Embeddings, Semantic Search, Docker, FastAPI

## Topics I'm Exploring

- Prompt engineering and structured outputs
- LLM inference and local model deployment
- Tool calling and agent architectures
- ReAct-style agents
- RAG architecture and vector databases
- Query transformation and decomposition
- Multi-query and parallel retrieval
- Reciprocal Rank Fusion (RRF) and reranking
- Conversational and persistent memory
- LangGraph workflows
- MCP servers and integrations
- LLM tracing and evaluation

## Setup

Clone the repository:

```bash
git clone https://github.com/ravi-kumar0025/Gen-ai.git
cd Gen-ai
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies as required by each individual project:

```bash
pip install -r requirements.txt
```

*Note: Not every experiment necessarily uses the same dependencies. Some folders may have their own requirements.*

## Approach

This is a continuous learning repository, not a finished framework or production-ready application.

I prioritize understanding concepts, implementing them from scratch where practical, experimenting with different tools, and documenting what I learn along the way.

---

**Author:** Ravi Kumar  
**GitHub:** [@ravi-kumar0025](https://github.com/ravi-kumar0025)
