
import asyncio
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
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
)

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
LOG_DIR.mkdir(exist_ok=True)

load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "agent.log",
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
    force=True,
)

logger = logging.getLogger("agent.ui")

SERVER_NAMES = ["filesystem", "database"]

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash",
)


# ============================================================
# MCP RUNTIME
# ============================================================

class MCPAgentRuntime:
    """
    Keeps MCP connections alive on a dedicated asyncio loop.

    Streamlit reruns do not recreate the MCP connections.
    """

    def __init__(self):

        self.loop = asyncio.new_event_loop()

        self.thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="mcp-async-runtime",
        )

        self.stack = None
        self.server_clients = {}
        self.server_status = {}
        self.tools = []
        self.agent = None

        self.failed_servers = []
        self.failed_discoveries = []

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

        api_key = os.getenv("GOOGLE_API_KEY")

        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY is missing. "
                "Check your .env file."
            )

        # ----------------------------------------------------
        # GEMINI
        # ----------------------------------------------------

        model = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            timeout=120,
            max_retries=3,
        )

        # ----------------------------------------------------
        # MCP CONNECTIONS
        # ----------------------------------------------------

        self.stack = AsyncExitStack()
        await self.stack.__aenter__()

        for server_name in SERVER_NAMES:

            try:

                logger.info(
                    "Connecting to %s MCP server",
                    server_name,
                )

                params = create_server_parameters(
                    server_name
                )

                client = await self.stack.enter_async_context(
                    Client(params)
                )

                self.server_clients[server_name] = client
                self.server_status[server_name] = "Connected"

                logger.info(
                    "%s MCP connected",
                    server_name,
                )

            except Exception as error:

                self.server_status[server_name] = "Unavailable"
                self.failed_servers.append(server_name)

                logger.exception(
                    "Could not connect to %s",
                    server_name,
                )

        if not self.server_clients:
            raise RuntimeError(
                "No MCP servers could be connected."
            )

        # ----------------------------------------------------
        # TOOL DISCOVERY
        # ----------------------------------------------------

        self.tools, self.failed_discoveries = (
            await discover_langchain_tools(
                self.server_clients
            )
        )

        if not self.tools:
            raise RuntimeError(
                "No MCP tools were discovered."
            )

        # ----------------------------------------------------
        # LANGGRAPH
        # ----------------------------------------------------

        self.agent = build_graph(
            model,
            self.tools,
        )

        logger.info(
            "Agent initialized with %s tools",
            len(self.tools),
        )

    # --------------------------------------------------------
    # STREAM GRAPH UPDATES
    # --------------------------------------------------------

    def stream_updates(self, messages):

        event_queue = queue.Queue()
        finished = object()

        async def produce():

            try:

                async for update in self.agent.astream(
                    {"messages": messages},
                    config={
                        "recursion_limit": 20,
                    },
                    stream_mode="updates",
                ):

                    event_queue.put(
                        ("update", update)
                    )

            except Exception as error:

                event_queue.put(
                    ("error", error)
                )

            finally:

                event_queue.put(
                    ("finished", finished)
                )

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

    # --------------------------------------------------------
    # DIRECT MCP TOOL EXECUTION
    # --------------------------------------------------------

    async def _call_tool(
        self,
        server_name,
        tool_name,
        arguments,
    ):

        client = self.server_clients.get(
            server_name
        )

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

        started = time.perf_counter()

        future = asyncio.run_coroutine_threadsafe(
            self._call_tool(
                server_name,
                tool_name,
                arguments or {},
            ),
            self.loop,
        )

        result = future.result(timeout=60)

        duration = round(
            (time.perf_counter() - started) * 1000,
            2,
        )

        logger.info(
            "DIRECT_TOOL_EXECUTION | server=%s | tool=%s | duration_ms=%s",
            server_name,
            tool_name,
            duration,
        )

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

    # --------------------------------------------------------
    # SHUTDOWN
    # --------------------------------------------------------

    def stop(self):

        if self.loop.is_running():

            if self.stack is not None:

                future = asyncio.run_coroutine_threadsafe(
                    self.stack.aclose(),
                    self.loop,
                )

                try:
                    future.result(timeout=15)

                except Exception:
                    logger.exception(
                        "Could not close MCP connections"
                    )

            self.loop.call_soon_threadsafe(
                self.loop.stop
            )

        if self.thread.is_alive():
            self.thread.join(timeout=5)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def extract_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for block in content:

            if isinstance(block, dict):

                if block.get("type") == "text":
                    parts.append(
                        block.get("text", "")
                    )

            elif hasattr(block, "text"):
                parts.append(block.text)

            else:
                parts.append(str(block))

        return "\n".join(parts)

    if content is None:
        return ""

    return str(content)


def get_task_records(data):
    """
    Convert common MCP task response formats into table rows.
    Unknown formats are displayed as JSON instead.
    """

    if isinstance(data, list):

        if all(isinstance(item, dict) for item in data):
            return data

        return None

    if isinstance(data, dict):

        for key in (
            "tasks",
            "items",
            "data",
            "results",
            "records",
        ):

            value = data.get(key)

            if isinstance(value, list):

                if all(
                    isinstance(item, dict)
                    for item in value
                ):
                    return value

        if any(
            key in data
            for key in (
                "task_id",
                "id",
                "title",
            )
        ):
            return [data]

    return None


def get_server_for_tool(tool_name):

    for tool in st.session_state.runtime.tools:

        if tool.name == tool_name:

            description = tool.description.lower()

            if "filesystem" in description:
                return "filesystem"

            if "database" in description:
                return "database"

    return "unknown"


def add_activity(activity):

    activity["timestamp"] = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    st.session_state.tool_history.append(
        activity
    )


def render_tool_activities(activities):

    for activity in activities:

        if activity["type"] == "call":

            st.markdown(
                f"**Tool:** `{activity['name']}`"
            )

            st.caption(
                f"Server: {activity.get('server', 'Unknown')}"
            )

            if activity.get("arguments"):
                st.json(activity["arguments"])

        elif activity["type"] == "result":

            if activity["status"] == "Completed":
                st.success(
                    f"{activity['name']} completed"
                )
            else:
                st.error(
                    f"{activity['name']} failed"
                )

            if activity.get("duration_ms") is not None:

                st.caption(
                    f"Execution time: "
                    f"{activity['duration_ms']} ms"
                )

            st.code(
                activity.get("result", ""),
                language="text",
            )


def call_direct_tool(
    server_name,
    tool_name,
    arguments,
):

    started = time.perf_counter()

    activity = {
        "type": "call",
        "name": tool_name,
        "server": server_name,
        "arguments": arguments,
        "status": "Running",
    }

    add_activity(activity)

    try:

        result = st.session_state.runtime.call_tool(
            server_name,
            tool_name,
            arguments,
        )

        duration = round(
            (time.perf_counter() - started) * 1000,
            2,
        )

        activity.update({
            "type": "result",
            "status": "Completed",
            "result": extract_text(result),
            "duration_ms": duration,
        })

        add_activity(activity)

        return result

    except Exception as error:

        duration = round(
            (time.perf_counter() - started) * 1000,
            2,
        )

        activity.update({
            "type": "result",
            "status": "Error",
            "result": str(error),
            "duration_ms": duration,
        })

        add_activity(activity)

        raise


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Agentic MCP Ecosystem",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM DESIGN
# ============================================================

st.markdown(
    """
    <style>

    /* Main layout */

    .block-container {
        max-width: 1450px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }

    /* Background */

    [data-testid="stAppViewContainer"] {
        background: #0b1020;
    }

    [data-testid="stSidebar"] {
        background: #101729;
        border-right: 1px solid #263248;
    }

    /* Hero */

    .hero {
        padding: 28px 30px;
        border-radius: 18px;
        background: linear-gradient(
            120deg,
            #172554 0%,
            #1e293b 55%,
            #111827 100%
        );
        border: 1px solid #334155;
        margin-bottom: 24px;
    }

    .hero h1 {
        font-size: 32px;
        font-weight: 750;
        margin-bottom: 8px;
        color: #f8fafc;
    }

    .hero p {
        color: #cbd5e1;
        font-size: 15px;
        margin-bottom: 0;
    }

    .eyebrow {
        color: #93c5fd;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    /* Metric cards */

    [data-testid="stMetric"] {
        background: #111c30;
        border: 1px solid #26364d;
        padding: 17px;
        border-radius: 14px;
    }

    [data-testid="stMetricLabel"] {
        color: #94a3b8;
    }

    [data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    /* Buttons */

    .stButton > button {
        border-radius: 9px;
        font-weight: 600;
        min-height: 40px;
        transition: all 0.2s ease;
    }

    /* Inputs */

    .stTextInput input,
    .stTextArea textarea {
        border-radius: 9px;
    }

    /* Section headings */

    .section-label {
        color: #94a3b8;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .info-card {
        padding: 18px;
        border: 1px solid #26364d;
        background: #111c30;
        border-radius: 13px;
        min-height: 110px;
    }

    .info-card h3 {
        margin: 0 0 7px 0;
        font-size: 17px;
    }

    .info-card p {
        color: #94a3b8;
        font-size: 13px;
        margin: 0;
    }

    /* Chat */

    [data-testid="stChatMessage"] {
        border: 1px solid #26364d;
        border-radius: 13px;
        padding: 13px;
        margin-bottom: 12px;
    }

    /* Dividers */

    hr {
        border-color: #26364d !important;
    }

    /* Footer */

    .footer {
        color: #64748b;
        font-size: 12px;
        text-align: center;
        padding: 20px 0;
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
}

for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# RUNTIME INITIALIZATION
# ============================================================

if st.session_state.runtime is None:

    with st.spinner(
        "Connecting Gemini and initializing MCP servers..."
    ):

        try:

            st.session_state.runtime = MCPAgentRuntime()

        except Exception as error:

            logger.exception(
                "Runtime initialization failed"
            )

            st.error(
                f"Could not initialize the agent: {error}"
            )

            st.stop()


runtime = st.session_state.runtime


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 12px 0 20px 0;">
            <div style="font-size: 27px;">🤖</div>
            <div style="
                font-size: 19px;
                font-weight: 750;
                color: #f8fafc;
            ">
                MCP Ecosystem
            </div>
            <div style="
                font-size: 12px;
                color: #94a3b8;
            ">
                Agentic AI Workspace
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "AI Chat",
            "Filesystem",
            "Database",
            "Activity Logs",
        ],
        label_visibility="visible",
        key="selected_page",
    )

    st.divider()

    st.markdown(
        '<div class="section-label">MCP CONNECTIONS</div>',
        unsafe_allow_html=True,
    )

    for server_name in SERVER_NAMES:

        status = runtime.server_status.get(
            server_name,
            "Unavailable",
        )

        if status == "Connected":

            st.markdown(
                f"🟢 **{server_name.title()}**"
            )

        else:

            st.markdown(
                f"🔴 **{server_name.title()}**"
            )

    st.divider()

    st.markdown(
        '<div class="section-label">REGISTERED TOOLS</div>',
        unsafe_allow_html=True,
    )

    for tool in runtime.tools:

        st.caption(f"⚙️ {tool.name}")

    st.caption(
        f"{len(runtime.tools)} tools registered"
    )

    st.divider()

    if st.button(
        "🔄 Reconnect Servers",
        use_container_width=True,
    ):

        old_runtime = st.session_state.runtime

        if old_runtime:
            old_runtime.stop()

        st.session_state.runtime = None

        st.rerun()

    if st.button(
        "🧹 Clear Chat History",
        use_container_width=True,
    ):

        st.session_state.messages = []
        st.session_state.agent_messages = []

        st.rerun()


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">

        <div class="eyebrow">
            MULTI-SERVER AI PLATFORM
        </div>

        <h1>Agentic MCP Ecosystem</h1>

        <p>
            Your intelligent workspace for AI-powered
            file operations, database management,
            and agentic workflows.
        </p>

    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# GLOBAL METRICS
# ============================================================

connected_count = sum(
    status == "Connected"
    for status in runtime.server_status.values()
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "MCP Servers",
        f"{connected_count}/2",
        "Filesystem + Database",
    )

with col2:
    st.metric(
        "Available Tools",
        len(runtime.tools),
        "Dynamically discovered",
    )

with col3:
    st.metric(
        "Chat Messages",
        len(st.session_state.messages),
    )

with col4:
    st.metric(
        "Tool Events",
        len(st.session_state.tool_history),
    )


st.write("")


# ============================================================
# OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.subheader("Platform Overview")

    st.caption(
        "Monitor your AI agent and MCP infrastructure."
    )

    left, right = st.columns([1.1, 1])

    with left:

        st.markdown("### MCP Server Health")

        for server_name in SERVER_NAMES:

            status = runtime.server_status.get(
                server_name,
                "Unavailable",
            )

            with st.container(border=True):

                col_a, col_b = st.columns(
                    [3, 1]
                )

                with col_a:

                    st.markdown(
                        f"**{server_name.title()} MCP Server**"
                    )

                    st.caption(
                        "Filesystem operations"
                        if server_name == "filesystem"
                        else "SQLite database operations"
                    )

                with col_b:

                    if status == "Connected":
                        st.success("Online")
                    else:
                        st.error("Offline")

    with right:

        st.markdown("### Agent Configuration")

        with st.container(border=True):

            st.markdown(
                f"**Model:** `{MODEL_NAME}`"
            )

            st.markdown(
                "**Framework:** LangGraph"
            )

            st.markdown(
                "**Tool Integration:** LangChain"
            )

            st.markdown(
                "**Protocol:** Model Context Protocol"
            )

            st.markdown(
                "**Frontend:** Streamlit"
            )

    st.write("")

    st.markdown("### Available Capabilities")

    capability1, capability2, capability3 = st.columns(3)

    with capability1:

        st.markdown(
            """
            <div class="info-card">
                <h3>📁 Filesystem</h3>
                <p>
                    Browse, read, and write files
                    in the authorized workspace.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with capability2:

        st.markdown(
            """
            <div class="info-card">
                <h3>🗄️ Database</h3>
                <p>
                    Create, retrieve, update,
                    and delete SQLite tasks.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with capability3:

        st.markdown(
            """
            <div class="info-card">
                <h3>🧠 Agentic AI</h3>
                <p>
                    Reason across tools and execute
                    multi-step workflows.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    st.markdown("### Registered MCP Tools")

    tool_columns = st.columns(2)

    for index, tool in enumerate(runtime.tools):

        with tool_columns[index % 2]:

            with st.container(border=True):

                st.markdown(
                    f"**⚙️ {tool.name}**"
                )

                st.caption(
                    tool.description
                )

    st.write("")

    if st.button(
        "Open AI Assistant →",
        type="primary",
    ):

        st.session_state.selected_page = "AI Chat"
        st.rerun()


# ============================================================
# AI CHAT PAGE
# ============================================================

elif page == "AI Chat":

    st.subheader("💬 AI Assistant")

    st.caption(
        "Talk to your agent and let it use your MCP tools."
    )

    # --------------------------------------------------------
    # EXAMPLE PROMPTS
    # --------------------------------------------------------

    with st.expander(
        "💡 Example prompts",
        expanded=not st.session_state.messages,
    ):

        examples = [
            "List all files in my workspace.",
            "Read sample.txt and summarize it.",
            "Show all my tasks from the database.",
            "Create a task to review sample.txt.",
            "Read sample.txt and create a task using its contents.",
        ]

        for example in examples:

            if st.button(
                example,
                key=f"example_{example}",
                use_container_width=True,
            ):

                st.session_state.pending_prompt = example
                st.rerun()

    # --------------------------------------------------------
    # CHAT HISTORY
    # --------------------------------------------------------

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )

            activities = message.get(
                "activities",
                [],
            )

            if activities:

                with st.expander(
                    "🔧 Execution details"
                ):

                    render_tool_activities(
                        activities
                    )

    # --------------------------------------------------------
    # CHAT INPUT
    # --------------------------------------------------------

    pending_prompt = st.session_state.pop(
        "pending_prompt",
        None,
    )

    user_input = st.chat_input(
        "Message your AI agent..."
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

            activities = []
            new_messages = []

            status_container = st.status(
                "Agent is processing your request...",
                expanded=True,
            )

            try:

                previous_messages = (
                    st.session_state.agent_messages
                )

                conversation = (
                    previous_messages
                    + [HumanMessage(content=user_input)]
                )

                # --------------------------------------------
                # STREAM LANGGRAPH UPDATES
                # --------------------------------------------

                for update in runtime.stream_updates(
                    conversation
                ):

                    for node_name, node_data in update.items():

                        node_messages = node_data.get(
                            "messages",
                            [],
                        )

                        for message in node_messages:

                            new_messages.append(message)

                            # --------------------------------
                            # AI TOOL CALL
                            # --------------------------------

                            if isinstance(
                                message,
                                AIMessage,
                            ):

                                for tool_call in message.tool_calls:

                                    activity = {
                                        "type": "call",
                                        "name": tool_call.get(
                                            "name",
                                            "Unknown",
                                        ),
                                        "server": get_server_for_tool(
                                            tool_call.get(
                                                "name",
                                                "",
                                            )
                                        ),
                                        "arguments": tool_call.get(
                                            "args",
                                            {},
                                        ),
                                        "status": "Running",
                                    }

                                    activities.append(activity)

                                    status_container.write(
                                        f"🔧 Calling "
                                        f"`{activity['name']}`"
                                    )

                            # --------------------------------
                            # TOOL RESULT
                            # --------------------------------

                            elif isinstance(
                                message,
                                ToolMessage,
                            ):

                                tool_name = (
                                    message.name or "Unknown"
                                )

                                call_activity = next(
                                    (
                                        item
                                        for item in reversed(activities)
                                        if item["type"] == "call"
                                        and item["name"] == tool_name
                                        and item["status"] == "Running"
                                    ),
                                    None,
                                )

                                if call_activity:

                                    call_activity["status"] = (
                                        "Error"
                                        if message.status == "error"
                                        else "Completed"
                                    )

                                result_activity = {
                                    "type": "result",
                                    "name": tool_name,
                                    "server": get_server_for_tool(
                                        tool_name
                                    ),
                                    "result": extract_text(
                                        message.content
                                    ),
                                    "status": (
                                        "Error"
                                        if message.status == "error"
                                        else "Completed"
                                    ),
                                }

                                activities.append(
                                    result_activity
                                )

                                status_container.write(
                                    (
                                        "❌ "
                                        if result_activity["status"] == "Error"
                                        else "✅ "
                                    )
                                    + f"{tool_name}: "
                                    + result_activity["status"]
                                )

                # --------------------------------------------
                # SAVE LANGGRAPH STATE
                # --------------------------------------------

                st.session_state.agent_messages = (
                    conversation + new_messages
                )

                # --------------------------------------------
                # GET FINAL AI RESPONSE
                # --------------------------------------------

                final_ai_message = next(
                    (
                        message
                        for message in reversed(new_messages)
                        if isinstance(message, AIMessage)
                        and not message.tool_calls
                    ),
                    None,
                )

                if final_ai_message:

                    response_text = extract_text(
                        final_ai_message.content
                    )

                else:

                    response_text = (
                        "The agent completed the workflow "
                        "without returning a text response."
                    )

                status_container.update(
                    label="Request completed",
                    state="complete",
                    expanded=False,
                )

                st.markdown(response_text)

                if activities:

                    with st.expander(
                        "🔧 MCP execution details",
                        expanded=True,
                    ):

                        render_tool_activities(
                            activities
                        )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_text,
                    "activities": activities,
                })

                for activity in activities:
                    add_activity(activity.copy())

            except Exception as error:

                logger.exception(
                    "Agent execution failed"
                )

                status_container.update(
                    label="Agent execution failed",
                    state="error",
                )

                error_message = str(error)

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "activities": activities,
                })


# ============================================================
# FILESYSTEM PAGE
# ============================================================

elif page == "Filesystem":

    st.subheader("📁 Filesystem Explorer")

    st.caption(
        "Manage files through your Filesystem MCP server."
    )

    # --------------------------------------------------------
    # FILE LIST
    # --------------------------------------------------------

    left, right = st.columns(
        [1, 1.5]
    )

    with left:

        st.markdown("### Workspace")

        directory = st.text_input(
            "Directory",
            value=".",
            help="The directory must remain inside the authorized workspace.",
        )

        if st.button(
            "🔄 Refresh Files",
            use_container_width=True,
        ):

            try:

                with st.spinner("Loading files..."):

                    result = call_direct_tool(
                        "filesystem",
                        "list_files",
                        {
                            "directory": directory,
                        },
                    )

                st.session_state.filesystem_result = result

                st.success("Workspace loaded.")

            except Exception as error:

                st.error(str(error))

        if "filesystem_result" in st.session_state:

            st.markdown("#### Files and folders")

            result = st.session_state.filesystem_result

            records = get_task_records(result)

            if records is not None:

                st.dataframe(
                    pd.DataFrame(records),
                    use_container_width=True,
                    hide_index=True,
                )

            else:

                st.json(result)

    # --------------------------------------------------------
    # READ FILE
    # --------------------------------------------------------

    with right:

        st.markdown("### Read File")

        file_path = st.text_input(
            "File path",
            placeholder="sample.txt",
            key="read_file_path",
        )

        if st.button(
            "📖 Read File",
            use_container_width=True,
        ):

            if not file_path.strip():

                st.warning(
                    "Enter a file path."
                )

            else:

                try:

                    with st.spinner("Reading file..."):

                        content = call_direct_tool(
                            "filesystem",
                            "read_file",
                            {
                                "file_path": file_path.strip(),
                            },
                        )

                    st.session_state.read_file_content = (
                        extract_text(content)
                    )

                    st.session_state.read_file_name = (
                        file_path
                    )

                    st.success("File read successfully.")

                except Exception as error:

                    st.error(str(error))

        if "read_file_content" in st.session_state:

            st.markdown(
                f"#### {st.session_state.read_file_name}"
            )

            st.text_area(
                "File contents",
                value=st.session_state.read_file_content,
                height=260,
                disabled=True,
            )

    # --------------------------------------------------------
    # WRITE FILE
    # --------------------------------------------------------

    st.divider()

    st.markdown("### Create or Update File")

    st.caption(
        "This operation writes to the authorized workspace."
    )

    with st.form("write_file_form"):

        write_path = st.text_input(
            "File path",
            placeholder="notes.txt",
        )

        write_content = st.text_area(
            "File content",
            height=180,
            placeholder="Enter the content you want to save...",
        )

        confirm_write = st.checkbox(
            "I confirm that I want to create or overwrite this file."
        )

        submitted = st.form_submit_button(
            "💾 Save File",
            type="primary",
            use_container_width=True,
        )

        if submitted:

            if not write_path.strip():
                st.warning("Enter a file path.")

            elif not confirm_write:
                st.warning("Please confirm the write operation.")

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

                    st.json(result)

                except Exception as error:

                    st.error(
                        f"File operation failed: {error}"
                    )


# ============================================================
# DATABASE PAGE
# ============================================================

elif page == "Database":

    st.subheader("🗄️ Task Management")

    st.caption(
        "Manage your SQLite tasks through the Database MCP server."
    )

    # --------------------------------------------------------
    # FILTER AND REFRESH
    # --------------------------------------------------------

    filter_col, refresh_col = st.columns(
        [3, 1]
    )

    with filter_col:

        task_filter = st.selectbox(
            "Filter by status",
            [
                "all",
                "pending",
                "in_progress",
                "completed",
            ],
        )

    with refresh_col:

        st.write("")

        refresh_tasks = st.button(
            "🔄 Refresh",
            use_container_width=True,
        )

    if (
        refresh_tasks
        or "database_tasks" not in st.session_state
        or st.session_state.get("database_filter") != task_filter
    ):

        try:

            with st.spinner("Fetching tasks..."):

                tasks_result = call_direct_tool(
                    "database",
                    "list_tasks",
                    {
                        "status": task_filter,
                    },
                )

            st.session_state.database_tasks = (
                tasks_result
            )

            st.session_state.database_filter = (
                task_filter
            )

        except Exception as error:

            st.error(
                f"Could not load tasks: {error}"
            )

    # --------------------------------------------------------
    # TASK TABLE
    # --------------------------------------------------------

    tasks = st.session_state.get(
        "database_tasks"
    )

    records = get_task_records(tasks)

    if records is not None:

        st.markdown("### Task Records")

        total = len(records)

        completed = sum(
            str(item.get("status", "")).lower()
            == "completed"
            for item in records
        )

        pending = sum(
            str(item.get("status", "")).lower()
            == "pending"
            for item in records
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Displayed Tasks", total)
        c2.metric("Completed", completed)
        c3.metric("Pending", pending)

        if records:

            df = pd.DataFrame(records)

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info("No tasks found for this filter.")

    elif tasks is not None:

        st.markdown("### Raw Database Response")
        st.json(tasks)

    # --------------------------------------------------------
    # CREATE TASK
    # --------------------------------------------------------

    st.divider()

    st.markdown("### Create New Task")

    with st.form("create_task_form"):

        title = st.text_input(
            "Task title",
            placeholder="Review project documentation",
        )

        description = st.text_area(
            "Description",
            placeholder="Describe what needs to be done...",
        )

        priority = st.selectbox(
            "Priority",
            ["low", "medium", "high"],
            index=1,
        )

        create_submitted = st.form_submit_button(
            "➕ Create Task",
            type="primary",
            use_container_width=True,
        )

        if create_submitted:

            if not title.strip():

                st.warning(
                    "Task title is required."
                )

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

                    st.json(result)

                    st.session_state.pop(
                        "database_tasks",
                        None,
                    )

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Task creation failed: {error}"
                    )

    # --------------------------------------------------------
    # UPDATE TASK
    # --------------------------------------------------------

    st.divider()

    st.markdown("### Update Existing Task")

    with st.form("update_task_form"):

        update_id = st.number_input(
            "Task ID",
            min_value=1,
            step=1,
        )

        update_status = st.selectbox(
            "New status",
            [
                "",
                "pending",
                "in_progress",
                "completed",
            ],
        )

        update_priority = st.selectbox(
            "New priority",
            [
                "",
                "low",
                "medium",
                "high",
            ],
        )

        update_title = st.text_input(
            "New title (optional)"
        )

        update_description = st.text_area(
            "New description (optional)"
        )

        update_submitted = st.form_submit_button(
            "✏️ Update Task",
            use_container_width=True,
        )

        if update_submitted:

            if (
                not update_status
                and not update_priority
                and not update_title.strip()
                and not update_description.strip()
            ):

                st.warning(
                    "Provide at least one field to update."
                )

            else:

                try:

                    result = call_direct_tool(
                        "database",
                        "update_task",
                        {
                            "task_id": int(update_id),
                            "title": update_title,
                            "description": update_description,
                            "priority": update_priority,
                            "status": update_status,
                        },
                    )

                    st.success("Task updated successfully.")

                    st.json(result)

                    st.session_state.pop(
                        "database_tasks",
                        None,
                    )

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Task update failed: {error}"
                    )

    # --------------------------------------------------------
    # DELETE TASK
    # --------------------------------------------------------

    st.divider()

    st.markdown("### Delete Task")

    with st.form("delete_task_form"):

        delete_id = st.number_input(
            "Task ID to delete",
            min_value=1,
            step=1,
            key="delete_task_id",
        )

        confirm_delete = st.checkbox(
            "I understand that this permanently deletes the selected task."
        )

        delete_submitted = st.form_submit_button(
            "🗑️ Delete Task",
            use_container_width=True,
        )

        if delete_submitted:

            if not confirm_delete:

                st.warning(
                    "Confirm before deleting a task."
                )

            else:

                try:

                    result = call_direct_tool(
                        "database",
                        "delete_task",
                        {
                            "task_id": int(delete_id),
                        },
                    )

                    st.success("Delete request completed.")

                    st.json(result)

                    st.session_state.pop(
                        "database_tasks",
                        None,
                    )

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Task deletion failed: {error}"
                    )


# ============================================================
# ACTIVITY LOGS PAGE
# ============================================================

elif page == "Activity Logs":

    st.subheader("⚡ Tool Execution History")

    st.caption(
        "Review the MCP tools used by your AI agent and dashboard."
    )

    activities = list(
        reversed(st.session_state.tool_history)
    )

    if not activities:

        st.info(
            "No tool executions have been recorded yet."
        )

    else:

        total_events = len(activities)

        successful = sum(
            item.get("status") == "Completed"
            for item in activities
        )

        failed = sum(
            item.get("status") == "Error"
            for item in activities
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Events",
            total_events,
        )

        c2.metric(
            "Successful",
            successful,
        )

        c3.metric(
            "Failed",
            failed,
        )

        st.divider()

        for index, activity in enumerate(activities):

            name = activity.get(
                "name",
                "Unknown",
            )

            status = activity.get(
                "status",
                "Unknown",
            )

            timestamp = activity.get(
                "timestamp",
                "",
            )

            icon = (
                "🟢"
                if status == "Completed"
                else "🔴"
                if status == "Error"
                else "🟡"
            )

            with st.expander(
                f"{icon} {name} — {status} — {timestamp}"
            ):

                st.markdown(
                    f"**Server:** {activity.get('server', 'Unknown')}"
                )

                if activity.get("arguments"):

                    st.markdown("**Arguments**")

                    st.json(
                        activity["arguments"]
                    )

                if activity.get("duration_ms") is not None:

                    st.markdown(
                        f"**Duration:** "
                        f"{activity['duration_ms']} ms"
                    )

                if activity.get("result"):

                    st.markdown("**Result**")

                    st.code(
                        activity["result"],
                        language="text",
                    )

        st.divider()

        if st.button(
            "Clear Activity History",
            use_container_width=True,
        ):

            st.session_state.tool_history = []
            st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        AGENTIC MCP ECOSYSTEM<br>
        Built with Gemini · LangGraph · LangChain · MCP · Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
