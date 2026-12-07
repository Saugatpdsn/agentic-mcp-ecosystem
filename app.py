
import asyncio
import hmac
import logging
import os
import queue
import threading
import time
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from dotenv import load_dotenv
from mcp import Client

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from agent.mcp_tools import (
    create_server_parameters,
    discover_langchain_tools,
)
from agent.graph import build_graph


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(PROJECT_ROOT / ".env")

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
SERVER_NAMES = ("filesystem", "database")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "agent.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
    force=True,
)

logger = logging.getLogger("agent.ui")


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MCP Workspace",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# AUTHENTICATION
# ============================================================

def authenticate():
    expected_password = os.getenv("APP_PASSWORD")

    if not expected_password:
        return True

    if st.session_state.get("authenticated"):
        return True

    st.title("MCP Workspace")
    st.caption("Sign in to access the workspace.")

    with st.form("login_form"):
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")

    if submitted:
        if hmac.compare_digest(password, expected_password):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Invalid password.")

    return False


# ============================================================
# DESIGN
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --page-bg: #0b1220;
        --panel-bg: #111c2d;
        --border: #25344a;
        --text: #e5edf7;
        --muted: #91a2b8;
        --accent: #6ea8fe;
        --success: #39b980;
        --danger: #e16b72;
    }

    .stApp,
    [data-testid="stAppViewContainer"] {
        background: var(--page-bg);
        color: var(--text);
    }

    [data-testid="stSidebar"] {
        background: #0e1828;
        border-right: 1px solid var(--border);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: #f4f7fb;
        letter-spacing: -0.025em;
    }

    h1 {
        font-size: 2rem !important;
        font-weight: 700 !important;
    }

    h2 {
        font-size: 1.45rem !important;
    }

    [data-testid="stMetric"] {
        background: var(--panel-bg);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 16px 18px;
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted);
    }

    [data-testid="stMetricValue"] {
        color: #f4f7fb;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--border) !important;
        border-radius: 12px;
    }

    [data-testid="stChatMessage"] {
        background: var(--panel-bg);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 14px;
        margin-bottom: 12px;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        border-radius: 8px;
        min-height: 40px;
        font-weight: 600;
    }

    .stTextInput input,
    .stTextArea textarea {
        border-radius: 8px;
    }

    .app-brand {
        font-size: 1.12rem;
        font-weight: 750;
        color: #f4f7fb;
    }

    .app-subtitle,
    .page-description,
    .server-detail {
        color: var(--muted);
        font-size: 0.82rem;
    }

    .page-header {
        padding: 4px 0 18px 0;
        border-bottom: 1px solid var(--border);
        margin-bottom: 24px;
    }

    .eyebrow {
        color: var(--accent);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 7px;
    }

    .status-online {
        background: var(--success);
    }

    .status-offline {
        background: var(--danger);
    }

    .sidebar-footer {
        color: var(--muted);
        font-size: 0.74rem;
        line-height: 1.6;
    }

    .empty-state {
        padding: 28px;
        text-align: center;
        border: 1px dashed var(--border);
        border-radius: 12px;
        color: var(--muted);
    }

    hr {
        border-color: var(--border) !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "runtime": None,
    "messages": [],
    "agent_messages": [],
    "tool_history": [],
    "selected_page": "Overview",
    "authenticated": False,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


if not authenticate():
    st.stop()


# ============================================================
# RESPONSE FORMATTING
# ============================================================

def extract_text(content):
    """
    Convert MCP results into readable text.
    Avoid displaying raw JSON in normal application screens.
    """

    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, (int, float, bool)):
        return str(content)

    if isinstance(content, list):
        return "\n".join(
            extract_text(item)
            for item in content
            if item is not None
        )

    if isinstance(content, dict):

        # Prefer meaningful response fields.
        preferred_fields = (
            "message",
            "text",
            "result",
            "content",
            "description",
        )

        for key in preferred_fields:
            if key in content:
                return extract_text(content[key])

        # Format remaining dictionary fields as readable text.
        lines = []

        for key, value in content.items():
            if value is None:
                continue

            label = key.replace("_", " ").title()

            if isinstance(value, (dict, list)):
                formatted_value = extract_text(value)
                lines.append(f"{label}:\n{formatted_value}")
            else:
                lines.append(f"{label}: {value}")

        return "\n".join(lines)

    if hasattr(content, "text"):
        return content.text

    return str(content)


def get_task_records(data):

    if isinstance(data, list):
        if all(isinstance(item, dict) for item in data):
            return data
        return None

    if isinstance(data, dict):

        for key in ("tasks", "items", "data", "results", "records"):

            value = data.get(key)

            if isinstance(value, list) and all(
                isinstance(item, dict) for item in value
            ):
                return value

        if any(key in data for key in ("task_id", "id", "title")):
            return [data]

    return None


def display_result(result):
    """Display a normal operation result as readable text."""

    text = extract_text(result)

    if text:
        st.markdown(text)
    else:
        st.caption("Operation completed.")


def get_server_for_tool(tool_name):

    runtime = st.session_state.runtime

    for tool in runtime.tools:

        if tool.name == tool_name:

            description = (tool.description or "").lower()

            if "filesystem" in description:
                return "filesystem"

            if "database" in description:
                return "database"

    return "unknown"


# ============================================================
# ACTIVITY LOGGING
# ============================================================

def record_activity(activity):

    activity["timestamp"] = datetime.now().astimezone().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    st.session_state.tool_history.append(activity.copy())


def call_direct_tool(server_name, tool_name, arguments):

    started = time.perf_counter()

    activity = {
        "name": tool_name,
        "server": server_name,
        "arguments": arguments,
        "status": "Running",
        "result": "",
        "duration_ms": None,
    }

    try:

        result = st.session_state.runtime.call_tool(
            server_name,
            tool_name,
            arguments,
        )

        activity.update({
            "status": "Completed",
            "result": extract_text(result),
        })

        return result

    except Exception as error:

        activity.update({
            "status": "Error",
            "result": str(error),
        })

        raise

    finally:

        activity["duration_ms"] = round(
            (time.perf_counter() - started) * 1000,
            2,
        )

        record_activity(activity)


def render_execution_details(activities):

    if not activities:
        return

    with st.expander("Execution details", expanded=False):

        for activity in activities:

            status = activity.get("status", "Unknown")

            icon = (
                "✓" if status == "Completed"
                else "!" if status == "Error"
                else "…"
            )

            st.markdown(
                f"**{icon} {activity.get('name', 'Unknown')}** "
                f"· `{activity.get('server', 'Unknown')}`"
            )

            if activity.get("arguments"):
                st.caption("Arguments")
                st.markdown(
                    "\n".join(
                        f"- **{key}:** {extract_text(value)}"
                        for key, value in activity["arguments"].items()
                    )
                )

            if activity.get("duration_ms") is not None:
                st.caption(
                    f"Execution time: {activity['duration_ms']} ms"
                )

            if activity.get("result"):
                st.markdown("**Result**")
                st.text(activity["result"])

            st.divider()


# ============================================================
# MCP RUNTIME
# ============================================================

class MCPAgentRuntime:

    def __init__(self):

        self.loop = asyncio.new_event_loop()

        self.thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="mcp-runtime",
        )

        self.stack = None
        self.server_clients = {}
        self.server_status = {}
        self.tools = []
        self.agent = None
        self.failed_servers = []
        self.failed_discoveries = []
        self.closed = False

        self.thread.start()

        try:

            future = asyncio.run_coroutine_threadsafe(
                self._initialize(),
                self.loop,
            )

            future.result(timeout=180)

        except Exception:

            self.stop()
            raise

    def _run_loop(self):

        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    async def _initialize(self):

        logger.info("Initializing MCP runtime")

        if not os.getenv("GOOGLE_API_KEY"):
            raise ValueError(
                "GOOGLE_API_KEY is missing. Check your .env file."
            )

        model = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            timeout=120,
            max_retries=3,
        )

        self.stack = AsyncExitStack()
        await self.stack.__aenter__()

        for server_name in SERVER_NAMES:

            try:

                params = create_server_parameters(server_name)

                client = await self.stack.enter_async_context(
                    Client(params)
                )

                self.server_clients[server_name] = client
                self.server_status[server_name] = "Connected"

                logger.info(
                    "%s MCP server connected",
                    server_name,
                )

            except Exception as error:

                self.server_status[server_name] = "Unavailable"
                self.failed_servers.append(server_name)

                logger.exception(
                    "Could not connect to %s: %s",
                    server_name,
                    error,
                )

        if not self.server_clients:
            raise RuntimeError("No MCP servers could be connected.")

        self.tools, self.failed_discoveries = (
            await discover_langchain_tools(
                self.server_clients
            )
        )

        if not self.tools:
            raise RuntimeError("No MCP tools were discovered.")

        self.agent = build_graph(
            model,
            self.tools,
        )

        logger.info(
            "Agent initialized with %d tools",
            len(self.tools),
        )

    def stream_updates(self, messages):

        event_queue = queue.Queue()
        sentinel = object()

        async def produce():

            try:

                async for update in self.agent.astream(
                    {"messages": messages},
                    config={"recursion_limit": 20},
                    stream_mode="updates",
                ):

                    event_queue.put(("update", update))

            except Exception as error:

                event_queue.put(("error", error))

            finally:

                event_queue.put(("finished", sentinel))

        future = asyncio.run_coroutine_threadsafe(
            produce(),
            self.loop,
        )

        while True:

            event_type, data = event_queue.get()

            if event_type == "update":
                yield data

            elif event_type == "error":
                raise data

            elif event_type == "finished":
                break

        future.result()

    async def _call_tool(
        self,
        server_name,
        tool_name,
        arguments,
    ):

        client = self.server_clients.get(server_name)

        if client is None:
            raise RuntimeError(
                f"{server_name} MCP server is unavailable."
            )

        return await client.call_tool(
            tool_name,
            arguments=arguments,
        )

    def call_tool(
        self,
        server_name,
        tool_name,
        arguments=None,
    ):

        future = asyncio.run_coroutine_threadsafe(
            self._call_tool(
                server_name,
                tool_name,
                arguments or {},
            ),
            self.loop,
        )

        result = future.result(timeout=60)

        if result.is_error:

            errors = [
                item.text
                for item in result.content
                if hasattr(item, "text")
            ]

            raise RuntimeError(
                "; ".join(errors)
                or "MCP tool execution failed."
            )

        if result.structured_content is not None:
            return result.structured_content

        return [
            item.text if hasattr(item, "text") else str(item)
            for item in result.content
        ]

    async def _close(self):

        if self.stack is not None:
            await self.stack.aclose()

    def stop(self):

        if self.closed:
            return

        self.closed = True

        if self.loop.is_running():

            try:

                future = asyncio.run_coroutine_threadsafe(
                    self._close(),
                    self.loop,
                )

                future.result(timeout=15)

            except Exception:

                logger.exception(
                    "Error while closing MCP connections"
                )

            self.loop.call_soon_threadsafe(
                self.loop.stop
            )

        if self.thread.is_alive():
            self.thread.join(timeout=5)

        if not self.loop.is_running() and not self.loop.is_closed():
            self.loop.close()


# ============================================================
# INITIALIZE RUNTIME
# ============================================================

if st.session_state.runtime is None:

    with st.spinner("Initializing AI agent and MCP servers..."):

        try:

            st.session_state.runtime = MCPAgentRuntime()

        except Exception as error:

            logger.exception("Runtime initialization failed")

            st.error(
                f"Application initialization failed: {error}"
            )

            st.info(
                "Check your API key, Python environment, and MCP server logs."
            )

            st.stop()


runtime = st.session_state.runtime


# ============================================================
# PAGE HEADER HELPER
# ============================================================

def page_header(title, description):

    st.markdown(
        f"""
        <div class="page-header">
            <div class="eyebrow">MCP WORKSPACE</div>
            <h1>{title}</h1>
            <div class="page-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 8px 0 20px 0;">
            <div class="app-brand">MCP Workspace</div>
            <div class="app-subtitle">Agentic AI Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "AI Assistant",
            "Files",
            "Tasks",
            "Activity",
        ],
        key="selected_page",
    )

    st.divider()

    st.markdown("**SERVER STATUS**")

    for server_name in SERVER_NAMES:

        status = runtime.server_status.get(
            server_name,
            "Unavailable",
        )

        dot_class = (
            "status-online"
            if status == "Connected"
            else "status-offline"
        )

        st.markdown(
            f"""
            <div style="padding: 7px 0;">
                <span class="status-dot {dot_class}"></span>
                <strong>{server_name.title()}</strong>
                <div class="server-detail" style="padding-left: 16px;">
                    {status}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    st.markdown("**REGISTERED TOOLS**")

    for tool in runtime.tools:
        st.caption(f"`{tool.name}`")

    st.caption(f"{len(runtime.tools)} tools available")

    st.divider()

    if st.button(
        "Reconnect MCP servers",
        use_container_width=True,
    ):

        old_runtime = st.session_state.runtime

        if old_runtime:
            old_runtime.stop()

        st.session_state.runtime = None
        st.session_state.agent_messages = []

        st.rerun()

    if st.button(
        "Clear conversation",
        use_container_width=True,
    ):

        st.session_state.messages = []
        st.session_state.agent_messages = []

        st.rerun()

    st.divider()

    st.markdown(
        """
        <div class="sidebar-footer">
            Gemini · LangGraph · LangChain<br>
            Model Context Protocol
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    page_header(
        "Overview",
        "Monitor your agent, connected MCP services, and available capabilities.",
    )

    connected_count = sum(
        value == "Connected"
        for value in runtime.server_status.values()
    )

    successful = sum(
        item.get("status") == "Completed"
        for item in st.session_state.tool_history
    )

    failed = sum(
        item.get("status") == "Error"
        for item in st.session_state.tool_history
    )

    columns = st.columns(4)

    columns[0].metric(
        "Connected servers",
        f"{connected_count}/{len(SERVER_NAMES)}",
    )

    columns[1].metric(
        "Available tools",
        len(runtime.tools),
    )

    columns[2].metric(
        "Successful operations",
        successful,
    )

    columns[3].metric(
        "Failed operations",
        failed,
    )

    st.write("")

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:

        st.subheader("Connected services")

        for server_name in SERVER_NAMES:

            status = runtime.server_status.get(
                server_name,
                "Unavailable",
            )

            with st.container(border=True):

                col_a, col_b = st.columns([3, 1])

                with col_a:

                    st.markdown(
                        f"**{server_name.title()} MCP Server**"
                    )

                    st.caption(
                        "Workspace file operations"
                        if server_name == "filesystem"
                        else "SQLite task management"
                    )

                with col_b:

                    if status == "Connected":
                        st.success("Online")
                    else:
                        st.error("Offline")

    with right:

        st.subheader("Agent configuration")

        with st.container(border=True):

            st.markdown("**Model**")
            st.code(MODEL_NAME)

            st.markdown("**Orchestration**")
            st.write("LangGraph")

            st.markdown("**Tool integration**")
            st.write("LangChain Structured Tools")

            st.markdown("**Protocol**")
            st.write("Model Context Protocol")

    st.write("")

    st.subheader("Available capabilities")

    capability_columns = st.columns(3)

    capabilities = [
        (
            "Filesystem",
            "Browse, read, and write files within the authorized workspace.",
        ),
        (
            "Database",
            "Create, retrieve, update, and delete task records.",
        ),
        (
            "Agent workflows",
            "Let the AI agent select and combine tools to complete requests.",
        ),
    ]

    for column, (title, description) in zip(
        capability_columns,
        capabilities,
    ):

        with column:

            with st.container(border=True):

                st.markdown(f"**{title}**")
                st.caption(description)

    st.write("")

    st.subheader("Registered tools")

    tool_rows = [
        {
            "Tool": tool.name,
            "Description": tool.description or "",
        }
        for tool in runtime.tools
    ]

    st.dataframe(
        pd.DataFrame(tool_rows),
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# AI ASSISTANT
# ============================================================

elif page == "AI Assistant":

    page_header(
        "AI Assistant",
        "Interact with your agent and execute operations through connected MCP servers.",
    )

    if not st.session_state.messages:

        st.markdown("#### Start a conversation")

        st.caption(
            "Choose an example or write your own request."
        )

        examples = [
            "List all files in my workspace.",
            "Read sample.txt and summarize its contents.",
            "Show all my tasks from the database.",
            "Create a task to review sample.txt.",
        ]

        example_columns = st.columns(2)

        for index, example in enumerate(examples):

            with example_columns[index % 2]:

                if st.button(
                    example,
                    key=f"example_{index}",
                    use_container_width=True,
                ):

                    st.session_state.pending_prompt = example
                    st.rerun()

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            render_execution_details(
                message.get("activities", [])
            )

    pending_prompt = st.session_state.pop(
        "pending_prompt",
        None,
    )

    user_input = st.chat_input(
        "Ask the agent to work with your files or tasks..."
    )

    if pending_prompt:
        user_input = pending_prompt

    if user_input:

        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
        })

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):

            status_box = st.status(
                "Processing your request...",
                expanded=True,
            )

            activities = []
            new_messages = []
            calls_by_id = {}

            try:

                conversation = (
                    st.session_state.agent_messages
                    + [HumanMessage(content=user_input)]
                )

                for update in runtime.stream_updates(conversation):

                    for node_data in update.values():

                        for message in node_data.get("messages", []):

                            new_messages.append(message)

                            if isinstance(message, AIMessage):

                                for tool_call in message.tool_calls:

                                    call_id = tool_call.get("id")
                                    tool_name = tool_call.get(
                                        "name",
                                        "Unknown",
                                    )

                                    activity = {
                                        "name": tool_name,
                                        "server": get_server_for_tool(tool_name),
                                        "arguments": tool_call.get("args", {}),
                                        "status": "Running",
                                        "result": "",
                                        "duration_ms": None,
                                    }

                                    activities.append(activity)

                                    if call_id:
                                        calls_by_id[call_id] = activity

                                    status_box.write(
                                        f"Executing {tool_name}..."
                                    )

                            elif isinstance(message, ToolMessage):

                                call_id = getattr(
                                    message,
                                    "tool_call_id",
                                    None,
                                )

                                activity = calls_by_id.get(call_id)

                                if activity is None:

                                    activity = {
                                        "name": message.name or "Unknown",
                                        "server": get_server_for_tool(
                                            message.name or ""
                                        ),
                                        "arguments": {},
                                        "status": "Running",
                                        "result": "",
                                        "duration_ms": None,
                                    }

                                    activities.append(activity)

                                activity["status"] = (
                                    "Error"
                                    if getattr(message, "status", None) == "error"
                                    else "Completed"
                                )

                                activity["result"] = extract_text(
                                    message.content
                                )

                                status_box.write(
                                    f"{activity['name']}: {activity['status']}"
                                )

                st.session_state.agent_messages = (
                    conversation + new_messages
                )

                final_message = next(
                    (
                        message
                        for message in reversed(new_messages)
                        if isinstance(message, AIMessage)
                        and not message.tool_calls
                    ),
                    None,
                )

                response_text = (
                    extract_text(final_message.content)
                    if final_message
                    else "The workflow finished without a text response."
                )

                status_box.update(
                    label="Request completed",
                    state="complete",
                    expanded=False,
                )

                st.markdown(response_text)

                render_execution_details(activities)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_text,
                    "activities": activities,
                })

                for activity in activities:
                    record_activity(activity.copy())

            except Exception as error:

                logger.exception("Agent request failed")

                status_box.update(
                    label="Request failed",
                    state="error",
                )

                st.error(str(error))

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Request failed: {error}",
                    "activities": activities,
                })

                for activity in activities:
                    record_activity(activity.copy())


# ============================================================
# FILES
# ============================================================

elif page == "Files":

    page_header(
        "Files",
        "Browse and manage files in your authorized filesystem workspace.",
    )

    browse_tab, read_tab, write_tab = st.tabs([
        "Browse workspace",
        "Read file",
        "Create or update",
    ])

    with browse_tab:

        col_a, col_b = st.columns([3, 1])

        with col_a:

            directory = st.text_input(
                "Directory",
                value=".",
            )

        with col_b:

            st.write("")
            st.write("")

            refresh_files = st.button(
                "Refresh",
                type="primary",
                use_container_width=True,
            )

        if refresh_files:

            try:

                with st.spinner("Loading workspace..."):

                    result = call_direct_tool(
                        "filesystem",
                        "list_files",
                        {"directory": directory},
                    )

                st.session_state.filesystem_result = result

            except Exception as error:

                st.error(f"Unable to list files: {error}")

        if "filesystem_result" in st.session_state:

            result = st.session_state.filesystem_result
            records = get_task_records(result)

            if records is not None:

                if records:

                    st.dataframe(
                        pd.DataFrame(records),
                        use_container_width=True,
                        hide_index=True,
                    )

                else:

                    st.info("This directory is empty.")

            else:

                st.text(extract_text(result))

        else:

            st.info(
                "Select Refresh to browse the workspace."
            )

    with read_tab:

        with st.form("read_file_form"):

            file_path = st.text_input(
                "File path",
                placeholder="sample.txt",
            )

            read_submitted = st.form_submit_button(
                "Read file",
                type="primary",
            )

        if read_submitted:

            if not file_path.strip():

                st.warning("Enter a file path.")

            else:

                try:

                    with st.spinner("Reading file..."):

                        result = call_direct_tool(
                            "filesystem",
                            "read_file",
                            {"file_path": file_path.strip()},
                        )

                    st.session_state.read_file_name = file_path
                    st.session_state.read_file_content = extract_text(result)

                except Exception as error:

                    st.error(f"Unable to read file: {error}")

        if "read_file_content" in st.session_state:

            st.markdown(
                f"**{st.session_state.read_file_name}**"
            )

            st.text_area(
                "File contents",
                value=st.session_state.read_file_content,
                height=350,
                disabled=True,
            )

    with write_tab:

        st.warning(
            "Saving to an existing path may overwrite its current contents."
        )

        with st.form("write_file_form"):

            write_path = st.text_input(
                "File path",
                placeholder="notes.txt",
            )

            write_content = st.text_area(
                "Content",
                height=240,
            )

            confirm_write = st.checkbox(
                "I confirm this file should be created or overwritten."
            )

            write_submitted = st.form_submit_button(
                "Save file",
                type="primary",
            )

        if write_submitted:

            if not write_path.strip():

                st.warning("Enter a file path.")

            elif not confirm_write:

                st.warning("Confirm the write operation first.")

            else:

                try:

                    with st.spinner("Saving file..."):

                        result = call_direct_tool(
                            "filesystem",
                            "write_file",
                            {
                                "file_path": write_path.strip(),
                                "content": write_content,
                            },
                        )

                    st.success("File saved successfully.")
                    display_result(result)

                    st.session_state.pop(
                        "filesystem_result",
                        None,
                    )

                except Exception as error:

                    st.error(f"Unable to save file: {error}")


# ============================================================
# TASKS
# ============================================================

elif page == "Tasks":

    page_header(
        "Tasks",
        "Manage task records stored by the Database MCP server.",
    )

    list_tab, create_tab, update_tab, delete_tab = st.tabs([
        "All tasks",
        "Create task",
        "Update task",
        "Delete task",
    ])

    with list_tab:

        filter_col, refresh_col = st.columns([3, 1])

        with filter_col:

            task_filter = st.selectbox(
                "Status",
                ["all", "pending", "in_progress", "completed"],
            )

        with refresh_col:

            st.write("")

            refresh_tasks = st.button(
                "Refresh",
                type="primary",
                use_container_width=True,
            )

        cache_key = f"tasks_{task_filter}"

        if refresh_tasks or cache_key not in st.session_state:

            try:

                with st.spinner("Loading tasks..."):

                    tasks_result = call_direct_tool(
                        "database",
                        "list_tasks",
                        {"status": task_filter},
                    )

                st.session_state[cache_key] = tasks_result

            except Exception as error:

                st.error(f"Unable to load tasks: {error}")

        tasks_result = st.session_state.get(cache_key)
        records = get_task_records(tasks_result)

        if records is not None:

            if records:

                df = pd.DataFrame(records)

                search = st.text_input(
                    "Search tasks",
                    placeholder="Search by title or description...",
                )

                if search:

                    mask = df.astype(str).apply(
                        lambda column: column.str.contains(
                            search,
                            case=False,
                            na=False,
                        )
                    ).any(axis=1)

                    df = df[mask]

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True,
                )

                st.caption(
                    f"{len(df)} task(s) displayed."
                )

            else:

                st.info("No tasks found for this status.")

        elif tasks_result is not None:

            st.text(extract_text(tasks_result))

        else:

            st.info("Select Refresh to load tasks.")

    with create_tab:

        with st.form("create_task_form"):

            title = st.text_input("Title")
            description = st.text_area("Description")

            priority = st.selectbox(
                "Priority",
                ["low", "medium", "high"],
                index=1,
            )

            create_submitted = st.form_submit_button(
                "Create task",
                type="primary",
            )

        if create_submitted:

            if not title.strip():

                st.warning("A task title is required.")

            else:

                try:

                    result = call_direct_tool(
                        "database",
                        "create_task",
                        {
                            "title": title.strip(),
                            "description": description,
                            "priority": priority,
                        },
                    )

                    st.success("Task created successfully.")
                    display_result(result)

                    for key in list(st.session_state.keys()):

                        if key.startswith("tasks_"):
                            del st.session_state[key]

                except Exception as error:

                    st.error(f"Unable to create task: {error}")

    with update_tab:

        with st.form("update_task_form"):

            task_id = st.number_input(
                "Task ID",
                min_value=1,
                step=1,
            )

            new_title = st.text_input("New title (optional)")
            new_description = st.text_area(
                "New description (optional)"
            )

            new_status = st.selectbox(
                "New status",
                ["", "pending", "in_progress", "completed"],
            )

            new_priority = st.selectbox(
                "New priority",
                ["", "low", "medium", "high"],
            )

            update_submitted = st.form_submit_button(
                "Update task",
                type="primary",
            )

        if update_submitted:

            if not any([
                new_title.strip(),
                new_description.strip(),
                new_status,
                new_priority,
            ]):

                st.warning("Provide at least one field to update.")

            else:

                try:

                    result = call_direct_tool(
                        "database",
                        "update_task",
                        {
                            "task_id": int(task_id),
                            "title": new_title,
                            "description": new_description,
                            "priority": new_priority,
                            "status": new_status,
                        },
                    )

                    st.success("Task update request completed.")
                    display_result(result)

                    for key in list(st.session_state.keys()):

                        if key.startswith("tasks_"):
                            del st.session_state[key]

                except Exception as error:

                    st.error(f"Unable to update task: {error}")

    with delete_tab:

        st.warning(
            "Deleting a task is permanent. Verify the ID before continuing."
        )

        with st.form("delete_task_form"):

            delete_id = st.number_input(
                "Task ID",
                min_value=1,
                step=1,
                key="delete_task_id",
            )

            confirm_delete = st.checkbox(
                "I confirm that I want to permanently delete this task."
            )

            delete_submitted = st.form_submit_button(
                "Delete task",
                type="primary",
            )

        if delete_submitted:

            if not confirm_delete:

                st.warning("Confirm the deletion first.")

            else:

                try:

                    result = call_direct_tool(
                        "database",
                        "delete_task",
                        {"task_id": int(delete_id)},
                    )

                    st.success("Delete request completed.")
                    display_result(result)

                    for key in list(st.session_state.keys()):

                        if key.startswith("tasks_"):
                            del st.session_state[key]

                except Exception as error:

                    st.error(f"Unable to delete task: {error}")


# ============================================================
# ACTIVITY
# ============================================================

elif page == "Activity":

    page_header(
        "Activity",
        "Review tool executions performed through the AI assistant and workspace.",
    )

    activities = list(
        reversed(st.session_state.tool_history)
    )

    if not activities:

        st.markdown(
            '<div class="empty-state">No tool executions have been recorded.</div>',
            unsafe_allow_html=True,
        )

    else:

        total = len(activities)

        successful = sum(
            item.get("status") == "Completed"
            for item in activities
        )

        failed = sum(
            item.get("status") == "Error"
            for item in activities
        )

        columns = st.columns(3)

        columns[0].metric("Total executions", total)
        columns[1].metric("Successful", successful)
        columns[2].metric("Failed", failed)

        st.divider()

        search = st.text_input(
            "Search activity",
            placeholder="Search tool name or server...",
        )

        status_filter = st.selectbox(
            "Execution status",
            ["All", "Completed", "Error", "Running"],
        )

        filtered = []

        for activity in activities:

            if (
                status_filter != "All"
                and activity.get("status") != status_filter
            ):
                continue

            searchable = (
                activity.get("name", "")
                + " "
                + activity.get("server", "")
            ).lower()

            if search.lower() not in searchable:
                continue

            filtered.append(activity)

        if not filtered:

            st.info("No matching activity records.")

        else:

            for activity in filtered:

                status = activity.get("status", "Unknown")
                name = activity.get("name", "Unknown")
                timestamp = activity.get("timestamp", "")

                with st.expander(
                    f"{name} · {status} · {timestamp}"
                ):

                    st.markdown(
                        f"**Server:** {activity.get('server', 'Unknown')}"
                    )

                    if activity.get("arguments"):

                        st.caption("Arguments")

                        for key, value in activity["arguments"].items():

                            st.markdown(
                                f"- **{key.replace('_', ' ').title()}:** "
                                f"{extract_text(value)}"
                            )

                    if activity.get("duration_ms") is not None:

                        st.caption(
                            f"Duration: {activity['duration_ms']} ms"
                        )

                    if activity.get("result"):

                        st.caption("Result")
                        st.text(activity["result"])

        st.divider()

        if st.button("Clear activity history"):

            st.session_state.tool_history = []
            st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "MCP Workspace · Gemini · LangGraph · LangChain · Model Context Protocol"
)
