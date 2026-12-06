
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition


SYSTEM_PROMPT = """
You are an intelligent AI assistant connected to an MCP ecosystem.

You have access to dynamically discovered MCP tools.

Your responsibilities:

1. Understand the user's request.
2. Select the appropriate MCP tools.
3. Execute tools when necessary.
4. Use actual tool results to formulate your answer.
5. Never claim an operation succeeded if a tool failed.
6. Never invent file contents or tool results.
7. Only access files inside the authorized workspace.
8. Ask for clarification if a requested operation is ambiguous.

For file-writing operations, make sure the user has clearly
requested the file to be created or updated.
"""


def build_graph(model, tools):

    # Bind dynamically discovered MCP tools to Gemini.
    model_with_tools = model.bind_tools(tools)

    # ------------------------------------------
    # NODE 1: AI AGENT
    # ------------------------------------------

    async def agent_node(state: MessagesState):

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ]

        response = await model_with_tools.ainvoke(messages)

        return {
            "messages": [response]
        }

    # ------------------------------------------
    # NODE 2: MCP TOOL EXECUTION
    # ------------------------------------------

    tool_node = ToolNode(tools)

    # ------------------------------------------
    # GRAPH CONSTRUCTION
    # ------------------------------------------

    workflow = StateGraph(MessagesState)

    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)

    workflow.add_edge(START, "agent")

    # If Gemini requests a tool, execute it.
    # Otherwise, finish the workflow.
    workflow.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            END: END,
        },
    )

    # Return tool results to the AI agent.
    workflow.add_edge("tools", "agent")

    return workflow.compile()
