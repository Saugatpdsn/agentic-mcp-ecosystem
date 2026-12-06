
import asyncio
import os

from dotenv import load_dotenv
from mcp import Client

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from agent.mcp_tools import (
    create_server_parameters,
    discover_langchain_tools,
)

from agent.graph import build_graph


# ------------------------------------------
# ENVIRONMENT CONFIGURATION
# ------------------------------------------

load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash",
)


# ------------------------------------------
# MAIN APPLICATION
# ------------------------------------------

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
        timeout =120,
        max_retries = 3,
    )

    print("Gemini initialized.")

    # Start MCP server and establish connection.
    async with Client(create_server_parameters()) as client:

        print("\nConnected to MCP server.")

        # Dynamically discover MCP tools.
        tools = await discover_langchain_tools(client)

        print("\nDiscovered MCP tools:")

        for tool in tools:
            print(f" - {tool.name}")

        # Construct LangGraph agent.
        agent = build_graph(model, tools)

        print("\nLangGraph agent initialized.")

        print("\n===================================")
        print("       MCP AI AGENT READY")
        print("===================================")

        print("\nType 'exit' to stop.\n")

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

                if isinstance(final_message.content, str):
                    print(final_message.content)
                else:
                    print(final_message.content)

                print("\n" + "-" * 50 + "\n")

            except KeyboardInterrupt:
                print("\nAgent interrupted.")
                break

            except Exception as error:
                print(f"\nAgent error: {error}")


if __name__ == "__main__":
    asyncio.run(main())
