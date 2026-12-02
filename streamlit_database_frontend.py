"""
Streamlit Chatbot Frontend

Architecture:
    - UI Layer: Streamlit Multi-threaded Chat Interface with PDF Upload support.
    - Asynchronous Bridge: Custom event loop management compatible with Windows & psycopg.
    - State Management: In-memory session state coupled with LangGraph PostgreSQL persistence.
    - Real-time Output: Token-level streaming with active tool execution inspection.
"""

import asyncio
import os
import selectors
import sys
from typing import Any, Dict, List, Optional
import uuid

from langchain_core.messages import AIMessage, HumanMessage
import streamlit as st


def _sync_streamlit_secrets() -> None:
    """Expose top-level Streamlit Cloud secrets to os.environ before backend import."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(str(key), str(value))
    except Exception:
        # Local runs without .streamlit/secrets.toml rely on .env via python-dotenv.
        pass


_sync_streamlit_secrets()

from langGraph_database_backend import (
    delete_chat_thread,
    generate_chat_title,
    ingest_pdf,
    initialize_agent,
    rename_chat_title,
    retrieve_all_chat_titles,
    save_chat_title,
    thread_document_metadata,
)

# =====================================================================
# 1. Page Configuration
# =====================================================================

st.set_page_config(
    page_title="Chat Assistant",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# 2. Asynchronous Event Loop Management
# =====================================================================

def get_or_create_event_loop() -> asyncio.AbstractEventLoop:
    """
    Ensure a consistent, non-closed asyncio event loop exists within the session.
    
    Uses SelectSelector on Windows to avoid 'Event loop is closed' errors 
    and compatibility conflicts with psycopg async connection pools.
    """
    if "event_loop" not in st.session_state or st.session_state.event_loop.is_closed():
        if sys.platform == "win32":
            selector = selectors.SelectSelector()
            loop = asyncio.SelectorEventLoop(selector)
        else:
            loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        st.session_state.event_loop = loop
    return st.session_state.event_loop

loop: asyncio.AbstractEventLoop = get_or_create_event_loop()

# =====================================================================
# 3. Agent & Session Bootstrap
# =====================================================================

if "initialized" not in st.session_state:
    with st.spinner("Connecting to MCP agents and database..."):
        try:
            bot, tools, pool = loop.run_until_complete(initialize_agent())
            st.session_state.chatBot = bot
            st.session_state.tools = tools
            st.session_state.db_pool = pool
            st.session_state.initialized = True
        except Exception as exc:
            st.error(f"Failed to initialize the agent backend: {exc}")
            st.stop()

# =====================================================================
# 4. State Management & Thread Helpers
# =====================================================================

def generate_thread_id() -> str:
    """Generate a unique UUID4 string for conversation tracking."""
    return str(uuid.uuid4())


def add_thread_id(thread_id: str) -> None:
    """Append a thread ID to the active thread list if not already present."""
    tid = str(thread_id)
    if tid not in st.session_state["chat_thread_ids"]:
        st.session_state["chat_thread_ids"].append(tid)


def reset_chat() -> None:
    """Initialize a clean conversation thread and clear screen state."""
    new_thread_id = generate_thread_id()
    st.session_state["thread_id"] = new_thread_id
    st.session_state["message_history"] = []
    add_thread_id(new_thread_id)


def extract_text(content: Any) -> str:
    """Extract plain text across raw strings or multi-modal LangChain block lists."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content) if content is not None else ""


def load_conversations(thread_id: str) -> List[Dict[str, str]]:
    """
    Fetch existing conversation snapshots from the LangGraph PostgreSQL checkpointer
    and transform them into chat UI display payloads.
    """
    config = {"configurable": {
        "thread_id": str(thread_id),
        "user_id": os.getenv("APP_USER_ID")
        }}
    state = loop.run_until_complete(st.session_state.chatBot.aget_state(config))
    messages = state.values.get("messages", []) if state else []

    rendered_messages: List[Dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            rendered_messages.append({
                "role": "user",
                "content": extract_text(msg.content),
            })
        elif isinstance(msg, AIMessage):
            # Skip intermediate tool-calling thoughts; only display final responses
            if msg.tool_calls:
                continue
            text = extract_text(msg.content)
            if text.strip():
                rendered_messages.append({
                    "role": "assistant",
                    "content": text,
                })
    return rendered_messages

# =====================================================================
# 5. Modal Dialogs (Thread Management)
# =====================================================================

@st.dialog("Rename Chat")
def rename_dialog(tid: str, current_title: str) -> None:
    """Modal prompt to update the title of a specific conversation."""
    new_title = st.text_input("New Title", value=current_title)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Save", use_container_width=True, type="primary"):
            cleaned = new_title.strip()
            if cleaned:
                rename_chat_title(tid, cleaned)
                st.session_state["chat_titles"][tid] = cleaned
                st.rerun()
    with col2:
        if st.button("Cancel", use_container_width=True):
            st.rerun()


@st.dialog("Delete Chat")
def delete_dialog(tid: str) -> None:
    """Modal confirmation to permanently purge thread data and vector stores."""
    st.write("Are you sure you want to permanently delete this conversation?")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Delete", type="primary", use_container_width=True):
            delete_chat_thread(tid)
            if tid in st.session_state["chat_thread_ids"]:
                st.session_state["chat_thread_ids"].remove(tid)
            st.session_state["chat_titles"].pop(tid, None)
            st.session_state["ingested_docs"].pop(str(tid), None)

            # Reset screen context if the deleted thread is currently open
            if st.session_state["thread_id"] == tid:
                reset_chat()
            st.rerun()
    with col2:
        if st.button("Cancel", use_container_width=True):
            st.rerun()

# =====================================================================
# 6. Session State Default Registration
# =====================================================================

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_titles" not in st.session_state:
    st.session_state["chat_titles"] = retrieve_all_chat_titles()

if "chat_thread_ids" not in st.session_state:
    st.session_state["chat_thread_ids"] = list(st.session_state["chat_titles"].keys())

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

# Ensure the active thread is registered
add_thread_id(st.session_state["thread_id"])
active_thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(active_thread_key, {})

# =====================================================================
# 7. Sidebar Navigation & Layout Customization
# =====================================================================

st.sidebar.markdown(
    """
    <style>
    /* 1. Row wrapper: align layout and remove spacing gaps */
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
        align-items: center !important;
        gap: 0px !important;
        margin-bottom: 4px !important;
    }

    /* 2. Chat Title Button: left-aligned text & keep standard pill button */
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child button {
        text-align: left !important;
        justify-content: flex-start !important;
        border-radius: 8px !important;
    }

    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child button p {
        text-align: left !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }

    /* Active conversation button: solid red theme */
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child button[kind="primary"] {
        background-color: #ff4b4b !important;
        border-color: #ff4b4b !important;
        color: #ffffff !important;
    }

    /* 3. Strip all borders, backgrounds, and boxes from the 3-dots action menu */
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:last-child,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stPopover"],
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stPopover"] button,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stPopover"] button:hover,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stPopover"] button:focus,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stPopover"] button:active {
        border: none !important;
        border-color: transparent !important;
        outline: none !important;
        box-shadow: none !important;
        background: transparent !important;
        background-color: transparent !important;
        padding: 0 !important;
        margin: 0 !important;
    }

    /* 4. Three dots styling & layout */
    [data-testid="stSidebar"] [data-testid="stPopover"] button {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        min-height: 2rem !important;
        width: 1.8rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stPopover"] button p {
        color: #94a3b8 !important;
        font-size: 1.35rem !important;
        line-height: 1 !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    [data-testid="stSidebar"] [data-testid="stPopover"] button:hover p {
        color: #ffffff !important;
    }

    /* 5. Visibility: Hidden by default, display only on row hover */
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:last-child {
        opacity: 0 !important;
        transition: opacity 0.15s ease-in-out !important;
    }

    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:hover > div:last-child {
        opacity: 1 !important;
    }

    /* Keep dots visible if dropdown popup is actively open */
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has([data-testid="stPopover"][aria-expanded="true"]) > div:last-child {
        opacity: 1 !important;
    }

    /* 6. Strip Streamlit's default dropdown caret/arrow */
    [data-testid="stSidebar"] [data-testid="stPopover"] svg,
    [data-testid="stSidebar"] [data-testid="stPopover"] [data-testid="stIconMaterial"],
    [data-testid="stSidebar"] [data-testid="stPopover"] span:has(svg) {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("MCP Chat Assistant")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

st.sidebar.subheader("Conversations")

# Render conversations in reverse chronological order
for tid in list(reversed(st.session_state["chat_thread_ids"])):
    title = st.session_state["chat_titles"].get(tid, "New Chat")
    is_active = (st.session_state.get("thread_id") == tid)

    col_chat, col_dots = st.sidebar.columns([0.88, 0.12], vertical_alignment="center")

    with col_chat:
        btn_type = "primary" if is_active else "secondary"
        if st.button(title, key=f"thread_{tid}", use_container_width=True, type=btn_type):
            st.session_state["thread_id"] = tid
            st.session_state["message_history"] = load_conversations(tid)
            st.rerun()

    with col_dots:
        with st.popover("⋮", help="More options"):
            if st.button("✏️ Rename", key=f"btn_rename_{tid}", use_container_width=True):
                rename_dialog(tid, title)

            if st.button("🗑️ Delete", key=f"btn_del_{tid}", use_container_width=True):
                delete_dialog(tid)

# =====================================================================
# 8. Main Chat Interface & History Rendering
# =====================================================================

for msg in st.session_state["message_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# =====================================================================
# 9. Input Handling & Streaming Workflow
# =====================================================================

chat_prompt = st.chat_input(
    "Ask anything...",
    accept_file=True,
    file_type=["pdf"],
)

if chat_prompt:
    # Normalize input whether received as object, dict, or raw text
    if hasattr(chat_prompt, "text"):
        user_input = chat_prompt.text
        uploaded_files = chat_prompt.files
    elif isinstance(chat_prompt, dict):
        user_input = chat_prompt.get("text", "")
        uploaded_files = chat_prompt.get("files", [])
    else:
        user_input = str(chat_prompt)
        uploaded_files = []

    current_thread_id = str(st.session_state["thread_id"])

    # Non-blocking async document ingestion
    async def process_uploads() -> None:
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in thread_docs:
                try:
                    summary = await asyncio.to_thread(
                        ingest_pdf,
                        uploaded_file.getvalue(),
                        current_thread_id,
                        uploaded_file.name,
                    )
                    thread_docs[uploaded_file.name] = summary
                except Exception as e:
                    st.error(f"Failed to ingest {uploaded_file.name}: {e}")

    if uploaded_files:
        loop.run_until_complete(process_uploads())

    # Process prompt if message text is provided
    if user_input and user_input.strip():
        # Render and record human message
        st.session_state["message_history"].append({
            "role": "user",
            "content": user_input,
        })
        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate and persist thread title if this is the start of a thread
        is_first_message = len(st.session_state["message_history"]) == 1
        if is_first_message and current_thread_id not in st.session_state["chat_titles"]:
            generated_title = generate_chat_title(user_input)
            st.session_state["chat_titles"][current_thread_id] = generated_title
            save_chat_title(current_thread_id, generated_title)
            add_thread_id(current_thread_id)

        config = {
            "configurable": {
                "thread_id": current_thread_id,
                "user_id": os.getenv("APP_USER_ID"),
            },
            "metadata": {
                "thread_id": current_thread_id,
                "user_id": os.getenv("APP_USER_ID"),
            },
        }

        # Stream assistant response & monitor tool calls
        with st.chat_message("assistant"):
            status_box = st.status("Thinking...", expanded=True)
            response_placeholder = st.empty()

            async def stream_workflow() -> str:
                collected_tokens: List[str] = []
                async for chunk, metadata in st.session_state.chatBot.astream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=config,
                    stream_mode="messages",
                ):
                    node = metadata.get("langgraph_node", "")

                    if node == "chat_node":
                        if chunk.tool_calls:
                            for tc in chunk.tool_calls:
                                tool_name = tc.get("name", "tool")
                                status_box.write(f"⚙️ Calling tool: `{tool_name}`")
                        elif chunk.content:
                            text = extract_text(chunk.content)
                            if text:
                                collected_tokens.append(text)
                                response_placeholder.markdown("".join(collected_tokens) + "▌")

                    elif node == "tools":
                        status_box.update(label="Processing tool output...", state="running")

                full_output = "".join(collected_tokens)
                response_placeholder.markdown(full_output)
                status_box.update(label="Complete", state="complete", expanded=False)
                return full_output

            try:
                final_response = loop.run_until_complete(stream_workflow())
                if final_response:
                    st.session_state["message_history"].append({
                        "role": "assistant",
                        "content": final_response,
                    })
            except Exception as exc:
                status_box.update(label="Request failed", state="error", expanded=True)
                st.error(f"Error processing request: {exc}")