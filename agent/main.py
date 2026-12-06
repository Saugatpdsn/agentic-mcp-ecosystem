
import asyncio
import os

from contextlib import AsyncExitStack
from dotenv import load_dotenv
from mcp import Client

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from agent.mcp_tools import (
    create_server_parameters,
    discover_langchain_tools,
)

from agent.graph import build_graph


# --------------------------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash",
)

SERVER_NAMES = [
    "filesystem",
    "database",
]


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

async def main():

    if not API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Check your .env file."
        )

    print("\n===================================")
    print("      AGENTIC MCP ECOSYSTEM")
    print("===================================")

    print("\nInitializing Gemini...")

    model = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        timeout=120,
        max_retries=3,
    )

    print("Gemini initialized.")

    # AsyncExitStack keeps successful connections alive
    # and closes them automatically when the application exits.
    async with AsyncExitStack() as stack:

        server_clients = {}
        failed_connections = []

        # --------------------------------------------------
        # CONNECT TO SERVERS INDEPENDENTLY
        # --------------------------------------------------

        print("\nConnecting to MCP servers...")

        for server_name in SERVER_NAMES:

            try:
                print(f"\nConnecting to {server_name}...")

                server_params = create_server_parameters(
                    server_name
                )

                client = await stack.enter_async_context(
                    Client(server_params)
                )

                server_clients[server_name] = client

                print(
                    f"{server_name} MCP connected successfully."
                )

            except Exception as error:
                failed_connections.append(server_name)

                print(
                    f"WARNING: Could not connect to "
                    f"{server_name} MCP server."
                )
                print(f"Reason: {error}")

        # --------------------------------------------------
        # CHECK AVAILABLE SERVERS
        # --------------------------------------------------

        if not server_clients:
            raise RuntimeError(
                "No MCP servers could be connected. "
                "Check your server files and dependencies."
            )

        print("\n===================================")
        print("       CONNECTION SUMMARY")
        print("===================================")

        print(
            f"Connected servers: {len(server_clients)}"
        )

        for name in server_clients:
            print(f"  + {name}")

        for name in failed_connections:
            print(f"  - {name} (unavailable)")

        # --------------------------------------------------
        # DISCOVER TOOLS INDEPENDENTLY
        # --------------------------------------------------

        print("\nDiscovering MCP tools...")

        tools, failed_discoveries = await discover_langchain_tools(
            server_clients
        )

        if not tools:
            raise RuntimeError(
                "No MCP tools are available. "
                "Check the connected servers."
            )

        print("\n===================================")
        print("       DISCOVERED MCP TOOLS")
        print("===================================")

        for tool in tools:
            print(f" - {tool.name}")

        print(f"\nTotal tools available: {len(tools)}")

        if failed_discoveries:
            print("\nServers with tool discovery failures:")

            for name in failed_discoveries:
                print(f" - {name}")

        # --------------------------------------------------
        # BUILD LANGGRAPH AGENT
        # --------------------------------------------------

        agent = build_graph(model, tools)

        print("\nLangGraph agent initialized.")

        print("\n===================================")
        print("       MCP AI AGENT READY")
        print("===================================")

        print("\nConnected servers:")
        print(", ".join(server_clients.keys()))

        print("\nType 'exit' to stop.\n")

        # --------------------------------------------------
        # INTERACTIVE CHAT LOOP
        # --------------------------------------------------

        while True:

            try:
                user_input = input("You: ").strip()

                if user_input.lower() in ["exit", "quit"]:
                    print("\nShutting down MCP agent.")
                    break

                if not user_input:
                    continue

                print("\nAgent is thinking...\n")

                result = await agent.ainvoke(
                    {
                        "messages": [
                            HumanMessage(content=user_input)
                        ]
                    },
                    config={
                        "recursion_limit": 20
                    },
                )

                final_message = result["messages"][-1]

                print("\nAgent:")

                content = final_message.content

                if isinstance(content, str):
                    print(content)

                elif isinstance(content, list):
                    for block in content:

                        if (
                            isinstance(block, dict)
                            and block.get("type") == "text"
                        ):
                            print(block.get("text", ""))

                        elif hasattr(block, "text"):
                            print(block.text)

                print("\n" + "-" * 50 + "\n")

            except KeyboardInterrupt:
                print("\nAgent interrupted.")
                break

            except Exception as error:
                print(f"\nAgent error: {error}")
                print("You can try another request.")

    print("\nAll MCP connections closed.")


if __name__ == "__main__":
    asyncio.run(main())
