# Multi-Tool Chat Assistant

An agentic, multi-tool conversational AI assistant built with **LangGraph, Streamlit, Model Context Protocol (MCP), Groq, PostgreSQL (`pgvector`), FAISS, and LangSmith**.

Designed to demonstrate production-grade GenAI engineering: **multi-layered memory** (short-term sliding window, thread-scoped historical semantic memory, and cross-thread persistent long-term memory), **hybrid MCP tool orchestration** (`stdio` + `SSE`), **per-thread PDF RAG**, **token-level async streaming**, and **automatic LLM failover**.

---

## 📁 Project Structure

```text
Multi-Tool-Chat-Assistant/
├── streamlit_database_frontend.py   # Streamlit UI, Secrets sync, thread management, PDF upload & streaming
├── langGraph_database_backend.py    # LangGraph StateGraph, memory layers, FAISS RAG, MCP client & PostgreSQL
├── .streamlit/config.toml           # Streamlit Cloud runtime configuration
├── requirements.txt                 # Python dependencies (CPU-only PyTorch index for cloud deploys)
├── packages.txt                     # System packages (nodejs, npm) for npx-based MCP servers
├── .env.example                     # Environment variable / Streamlit Secrets template
└── .gitignore                       # Excludes virtualenvs, caches, secrets, and local DB artifacts
```

### Companion MCP Server Repositories
- **Expense Tracker MCP (SSE on Render + Turso/SQLite):** [Expense-Tracker-MCP-Server](https://github.com/Shubham23011/Expense-Tracker-MCP-Server)
- **Maths MCP Server (`stdio` + optional `SSE`):** [maths-local-mcp-server](https://github.com/Shubham23011/maths-local-mcp-server)

---

## 🏗️ System Architecture

```text
                             USER (Streamlit UI)
                     [streamlit_database_frontend.py]
                                     |
            (Token streaming + live tool status + PDF upload)
                                     |
                                     v
                     LangGraph StateGraph (compiled)
                     [langGraph_database_backend.py]
                                     |
                                     v
                               [chat_node]
         +---------------------------+---------------------------+
         |                           |                           |
         v                           v                           v
 Short-Term Memory       Historical Semantic Memory     Long-Term Memory (LTM)
 (Recent 6 msgs via      (User-only older turns in     (Cross-thread user facts
 prepare_messages_for_ai) _THREAD_MEMORY_INDEX,        in AsyncPostgresStore,
                          cosine sim >= 0.30, top 3)    pgvector dims=384)
         |                           |                           |
         +---------------------------+---------------------------+
                                     |
                                     v
                      Primary LLM (Groq: openai/gpt-oss-120b)
                        '-- on error/rate-limit -> Fallback (openai/gpt-oss-20b)
                                     |
                        route_after_chat(state)
                     +---------------+---------------+
                     | (tool_calls)                  | (final response)
                     v                               v
               [tools: ToolNode]              [remember_node]
        +------------+------------+            (Pydantic MemoryExtraction:
        |            |            |             ADD / UPDATE / DELETE / SKIP)
        v            v            v                  |
    Math MCP    Expense MCP  Google News             v
  (stdio/SSE)     (SSE)      MCP (stdio)    AsyncPostgresStore
        |                                            |
        +-----> [rag_tool: Per-Thread FAISS]         v
                     |                              END
                     +---> loops back to [chat_node]

   State Persistence: AsyncPostgresSaver (checkpoints) + chat_metadata table
```

---

## 🧠 Interview Quick-Reference (Memory & Agent Design)

If you are revising this project for an interview, here is the exact distinction between the **4 state/memory mechanisms** in `langGraph_database_backend.py`:

| Layer | Implementation | Scope | When It Runs | Purpose |
|---|---|---|---|---|
| **1. Conversation Checkpointer** | `AsyncPostgresSaver` + `chat_metadata` table | Per `thread_id` | Every graph step | Saves full message history in PostgreSQL so users can reload, rename, resume, or delete threads across restarts. |
| **2. Short-Term Window** | `prepare_messages_for_ai(window_size=6)` | Current LLM call | Inside `chat_node` | Slices the last 6 messages, trims orphaned leading `ToolMessage`s so history starts with a `HumanMessage`, and caps tool output at 1,500 chars to protect Groq rate limits. |
| **3. Historical Semantic Memory** | `retrieve_historical_context()` + `_THREAD_MEMORY_INDEX` | Older turns in the same `thread_id` | Inside `chat_node` (if `len(messages) > 6`) | Embeds **only user messages** outside the 6-message window using `all-MiniLM-L6-v2`, runs local cosine similarity (`threshold >= 0.30`, `top_k = 3`), and injects excerpts into the system prompt with **zero extra LLM calls**. |
| **4. Long-Term Memory (LTM)** | `AsyncPostgresStore` (`dims=384`, `all-MiniLM-L6-v2`) + `remember_node` | Cross-thread, per `user_id` (SHA-256 hashed namespace) | Hybrid retrieval in `chat_node` (`score >= 0.12` + core `profile`/`project` recall); extract/write in `remember_node` | Uses structured Pydantic output (`MemoryOperation`: `add` / `update` / `delete` / `skip`) across categories (`profile`, `preference`, `project`, `goal`, `technical_context`, `other`) so user facts persist and stay accurate across different chat threads. |

### Key Engineering Decisions
- **Why index only user messages in Historical Semantic Memory?** Indexing assistant responses polluted semantic search with verbose boilerplate. Filtering to `HumanMessage` keeps retrieved older context concise and factual.
- **Why separate `chat_node -> remember_node` instead of writing memory mid-tool-loop?** `route_after_chat` routes to `tools` whenever `AIMessage.tool_calls` is present, and only runs `remember_node` once the assistant produces a final user-facing response—preventing redundant memory extraction calls during multi-step tool loops.
- **Why per-server MCP loading (`load_mcp_tools`)?** Connecting to each MCP server independently ensures that if one external server (such as a cold-starting free-tier Render SSE service) is unreachable, the remaining MCP tools and `rag_tool` still boot cleanly.
- **Why custom Windows `SelectorEventLoop` management?** `psycopg` async pools are incompatible with Windows' default `ProactorEventLoop`. `get_or_create_event_loop()` pins a session-scoped `SelectorEventLoop` on Windows so Streamlit reruns do not trigger `Event loop is closed`.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **UI & Streaming** | Streamlit (`st.chat_input(accept_file=True)`, `st.status`, `st.dialog`) |
| **Orchestration** | LangGraph (`StateGraph`, `ToolNode`, `AsyncPostgresSaver`, `AsyncPostgresStore`) |
| **LLM & Failover** | Groq (`openai/gpt-oss-120b` primary → `openai/gpt-oss-20b` fallback via `.with_fallbacks()`) |
| **Tool Protocol** | MCP via `langchain-mcp-adapters` (`MultiServerMCPClient`, `stdio` + `SSE`) |
| **RAG Pipeline** | `PyPDFLoader` → `RecursiveCharacterTextSplitter` (1000/200) → `FAISS` (`k=3`) |
| **Embeddings** | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CUDA/CPU auto-select) |
| **Database** | PostgreSQL (`psycopg`, `psycopg_pool`, `pgvector`) |
| **Observability** | LangSmith (`LANGCHAIN_TRACING_V2`) |

---

## ☁️ Deploy on Streamlit Community Cloud

### 1. Provision Cloud PostgreSQL (`pgvector`)
`AsyncPostgresStore` requires PostgreSQL with the `pgvector` extension enabled:
- **Neon (Recommended free tier):** Create a project and copy the pooled connection string (`?sslmode=require`). `pgvector` is supported out of the box.
- **Supabase (Free tier):** Create a project, run `CREATE EXTENSION IF NOT EXISTS vector;` in the SQL Editor, and copy the session/transaction connection URI.

### 2. (Optional) Deploy Maths MCP Server on Render
If you want arithmetic tools available in the cloud (instead of local `stdio`), deploy [maths-local-mcp-server](https://github.com/Shubham23011/maths-local-mcp-server) as a Web Service on Render (it automatically runs in `SSE` mode when Render sets `PORT`) and copy its `https://<service>.onrender.com/sse` URL.

### 3. Deploy to Streamlit Community Cloud
1. Push this repository to GitHub (`main` branch).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select:
   - **Repository:** `Shubham23011/<your-repo-name>`
   - **Branch:** `main`
   - **Main file path:** `streamlit_database_frontend.py`
4. Open **Advanced settings → Secrets** and paste:
   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   POSTGRES_URI = "postgresql://user:password@host:5432/dbname?sslmode=require"
   APP_USER_ID = "default_user"

   # Optional MCP servers
   EXPENSE_MCP_URL = "https://expense-tracker-mcp-server-vd4k.onrender.com/sse"
   MATH_MCP_URL = ""
   SERP_API_KEY = ""

   # Optional LangSmith & HuggingFace
   LANGCHAIN_TRACING_V2 = "true"
   LANGCHAIN_ENDPOINT = "https://api.smith.langchain.com"
   LANGCHAIN_API_KEY = ""
   LANGCHAIN_PROJECT = "Multi-Tool-Chat-Assistant"
   HUGGINGFACEHUB_ACCESS_TOKEN = ""
   ```
5. Click **Deploy**.
   - `requirements.txt` uses `--extra-index-url https://download.pytorch.org/whl/cpu` to install lightweight CPU-only PyTorch wheels.
   - `packages.txt` installs `nodejs` and `npm` so `npx` works for the Google News MCP server if `SERP_API_KEY` is provided.

---

## 💻 Local Development Setup

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/Shubham23011/<your-repository>.git
cd <your-repository>
python -m venv venv
```

Activate:
- **Windows:** `venv\Scripts\activate`
- **Linux/macOS:** `source venv/bin/activate`

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure `.env`
```bash
cp .env.example .env
```
Fill in `GROQ_API_KEY`, `POSTGRES_URI`, `APP_USER_ID`, and any optional MCP/LangSmith keys.

### 4. Run the App
```bash
streamlit run streamlit_database_frontend.py
```

---

## 📄 Resume Bullet Points

- Engineered a full-stack **LangGraph** multi-tool conversational AI assistant with **Streamlit**, **PostgreSQL (`pgvector`)**, **FAISS**, and **Groq** (`120B` primary / `20B` automatic fallback).
- Architected a **3-tier memory system** combining a 6-message sliding window, zero-LLM-call user-only historical semantic retrieval (`all-MiniLM-L6-v2` cosine similarity), and cross-thread persistent Long-Term Memory (`AsyncPostgresStore` + Pydantic structured extraction).
- Integrated heterogeneous **Model Context Protocol (MCP)** microservices across both **`stdio`** (local Maths / Google News servers) and **`SSE`** (cloud-deployed Expense Tracker server) alongside per-thread **FAISS PDF RAG** and **LangSmith** observability.
