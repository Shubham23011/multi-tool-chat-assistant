# Multi-Tool Chat Assistant 🚀

An intelligent, multi-tool conversational AI assistant built using **LangGraph, Streamlit, MCP, Groq, PostgreSQL, FAISS, and LangSmith**.

This project combines agentic AI, conversational memory, persistent chat history, external tool integration, and Retrieval-Augmented Generation (RAG) to deliver a context-aware and reliable conversational experience.

The assistant supports multiple MCP servers, PDF-based RAG, historical semantic memory, persistent long-term memory, token-level streaming responses, conversation management (create, resume, rename, delete), and automatic LLM fallback.

---

## 📁 Project Structure

```text
Multi-Tool-Chat-Assistant/
├── streamlit_database_frontend.py   # Streamlit UI, session/thread management, PDF upload & streaming
├── langGraph_database_backend.py    # LangGraph agent, MCP tools, FAISS RAG, PostgreSQL persistence & memory
├── requirements.txt                 # Python dependencies
├── .env.example                     # Environment variable template
└── .gitignore                       # Excludes virtualenvs, caches, secrets, and local DB artifacts
```

---

## ✨ Key Features

### 1. Short-Term Memory
- Implemented conversational memory using LangGraph.
- Uses a sliding-window approach to maintain the most recent **6 messages** in the LLM context.
- Strips orphaned tool messages and truncates oversized tool outputs to stay within token and rate limits.
- Maintains conversational context across multiple interactions.

### 2. Persistent Conversation History
- Integrated PostgreSQL with LangGraph using `AsyncPostgresSaver` and `psycopg_pool.AsyncConnectionPool`.
- Uses checkpointing to persist conversation states beyond individual application sessions.
- Stores user-facing conversation titles in a `chat_metadata` PostgreSQL table.

### 3. Resume, Rename & Delete Conversations
- Supports resuming previously initiated conversations using unique `thread_id` identifiers.
- Sidebar conversation list allows creating new threads, switching between saved conversations, renaming titles, and cascading deletion (removing metadata, checkpoints, and thread-level caches).

### 4. Streaming Responses & Tool Status Inspection
- Implements token-level async streaming via `astream(..., stream_mode="messages")` in Streamlit.
- Displays live tool execution progress in an expandable status indicator as the agent invokes MCP or RAG tools.

### 5. Multi-Tool Integration Using MCP

Integrated multiple **Model Context Protocol (MCP)** servers via `MultiServerMCPClient` to extend the assistant's capabilities (configured via environment variables):

| MCP Server | Transport | Functionality | Configuration |
|---|---|---|---|
| Math Server | `stdio` (`uv` + `fastmcp`) | Performs mathematical calculations | `MATH_MCP_SERVER_PATH` (optional) |
| Expense Tracker | `sse` | Retrieves and manages expense-related information | `EXPENSE_MCP_URL` (optional) |
| Google News | `stdio` (`npx`) | Retrieves relevant news information | `SERP_API_KEY` (optional) |

### 6. PDF-Based Retrieval-Augmented Generation (RAG)
- Implemented `rag_tool` as an agent tool for PDF question answering.
- Accepts PDF uploads directly in the Streamlit chat input.
- Uses `PyPDFLoader`, `RecursiveCharacterTextSplitter` (chunk size 1000, overlap 200), and **FAISS** with HuggingFace embeddings.
- Maintains thread-specific document retrievers for isolated PDF conversations.

### 7. Historical Semantic Memory
Implemented an additional semantic memory layer to retrieve relevant information from older conversations outside the short-term sliding window:
- Indexes **only user-provided messages** outside the recent 6-message window (avoiding noise from lengthy assistant responses).
- Generates embeddings using HuggingFace's `sentence-transformers/all-MiniLM-L6-v2` model.
- Maintains a thread-specific `_THREAD_MEMORY_INDEX` cache and uses cosine similarity to retrieve the **Top 3 relevant historical messages** above a `0.30` threshold.
- Injects retrieved memories into the system prompt without making extra LLM calls.

### 8. Persistent Long-Term Memory (LTM)
Implemented a user-specific long-term memory system using **LangGraph Store (`AsyncPostgresStore`), PostgreSQL, and HuggingFace embeddings**:
- Uses `remember_node` with structured Pydantic output (`MemoryExtraction`) to perform **Add**, **Update**, or **Skip** operations.
- Categorizes memories into `profile`, `preference`, `project`, `goal`, `technical_context`, and `other`.
- Isolates memories per user via a SHA-256 hashed namespace derived from `APP_USER_ID`.
- Retrieves relevant cross-thread memories (similarity threshold `0.30`, top 5) and injects them into the system prompt.

### 9. LLM Fallback Mechanism
Integrated two models through Groq (`ChatGroq`) to improve response reliability:

| Configuration | Model |
|---|---|
| LLM Provider | Groq |
| Primary Model | `openai/gpt-oss-120b` |
| Fallback Model | `openai/gpt-oss-20b` |

If the primary model encounters errors, token limits, or quota exhaustion, LangChain's `.with_fallbacks(...)` automatically routes the request to the fallback model for both chat responses and memory extraction.

### 10. Observability with LangSmith
- Integrated LangSmith tracing via environment configuration (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`) to inspect LangGraph execution, LLM calls, and tool invocations.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Frontend | Streamlit |
| Agent Framework | LangGraph |
| LLM Provider | Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) |
| Tool Integration | Model Context Protocol (`langchain-mcp-adapters`, `mcp`) |
| Database | PostgreSQL (`psycopg`, `psycopg_pool`) |
| Conversation Persistence | `AsyncPostgresSaver` |
| Long-Term Memory Store | `AsyncPostgresStore` |
| Vector Store | FAISS (`faiss-cpu`) |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| RAG | LangChain Community (`PyPDFLoader`), `RecursiveCharacterTextSplitter` |
| Structured Memory Extraction | Pydantic |
| Observability | LangSmith |
| Embedding Acceleration | PyTorch / CUDA (when available) |

---

## 🏗️ System Architecture

```text
                         USER
                          |
                          v
              Streamlit Chat Frontend
         (streamlit_database_frontend.py)
                          |
                          v
                 LangGraph StateGraph
         (langGraph_database_backend.py)
                          |
                          v
                      chat_node
                          |
              +-----------+-----------+
              |           |           |
              v           v           v
        Short-Term   Historical   Long-Term
          Memory      Semantic     Memory
         (Recent 6    Memory        (LTM)
          Messages)   (Thread      (User-
                       Specific)    Specific)
                          |           |
                          v           v
                     HuggingFace  AsyncPostgresStore
                     Embeddings   (Semantic Search)
                          |           |
                          +-----+-----+
                                |
                                v
                      Primary / Fallback LLM
                   (Groq: 120B -> 20B fallback)
                                |
                    +-----------+-----------+
                    |                       |
                    v                       v
               Tool Calls            Final Response
                    |                       |
         +----------+----------+            v
         |          |          |      remember_node
         v          v          v     (Add/Update/Skip)
     Math MCP  Expense MCP  Google News     |
         |                      MCP         v
         +----------+-----------+     PostgreSQL Store
                    |
                    v
                 rag_tool
            (FAISS PDF Retrieval)
                    |
                    v
           PostgreSQL Checkpointer
            (AsyncPostgresSaver)
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Shubham23011/<your-repository>.git
cd <your-repository>
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**
```bash
venv\Scripts\activate
```

**Linux/macOS**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure PostgreSQL

Ensure PostgreSQL is running and that your user has permissions to create tables and extensions. The application automatically initializes:
- `chat_metadata` table for conversation titles
- `AsyncPostgresSaver` checkpoint tables
- `AsyncPostgresStore` tables (with `pgvector` support for semantic vector indexing)

### 5. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

**Required variables:**
```env
GROQ_API_KEY=your_groq_api_key
POSTGRES_URI=postgresql://username:password@localhost:5432/your_database
APP_USER_ID=default_user
```

**Optional MCP server variables:**
```env
# Enables Google News MCP server (requires Node.js / npx)
SERP_API_KEY=your_serpapi_key

# Path to a local Maths MCP server main.py (requires uv)
MATH_MCP_SERVER_PATH=/path/to/Maths-MCP-Server/src/maths_mcp_server/main.py

# SSE endpoint for Expense Tracker MCP server (leave blank to disable)
EXPENSE_MCP_URL=https://expense-tracker-mcp-server-vd4k.onrender.com/sse
```

**Optional LangSmith & HuggingFace variables:**
```env
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=Multi-Tool-Chat-Assistant
HUGGINGFACEHUB_ACCESS_TOKEN=your_huggingface_token
```

> **Note:** Never commit your `.env` file or expose API keys and database credentials publicly.

### 6. Run the Application

```bash
streamlit run streamlit_database_frontend.py
```

---

## 🔮 Future Enhancements

- Memory deduplication and fact consolidation
- Hybrid search for improved retrieval accuracy
- Context-aware memory expiration and management
- Multi-user authentication and user-specific memory management
- Automated evaluation of retrieval relevance and answer accuracy
