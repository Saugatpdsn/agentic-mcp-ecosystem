
import asyncio
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_FILE = PROJECT_ROOT / "servers" / "database_server.py"

server_params = StdioServerParameters(
    command=sys.executable,
    args=[str(SERVER_FILE)],
)


async def main():
    print("Starting SQLite Database MCP Client...")

    async with Client(server_params) as client:
        print("\nConnected to Database MCP Server!")

        response = await client.list_tools()

        print("\nDiscovered database tools:")

        for tool in response.tools:
            print(f"- {tool.name}: {tool.description}")

        # Test 1: Create a task
        print("\n--- TEST 1: CREATE TASK ---")

        create_result = await client.call_tool(
            "create_task",
            arguments={
                "title": "Learn Multi-Server MCP",
                "description": "Connect multiple MCP servers to one AI agent.",
                "priority": "high",
            },
        )

        print(create_result)

        # Test 2: List tasks
        print("\n--- TEST 2: LIST TASKS ---")

        list_result = await client.call_tool(
            "list_tasks",
            arguments={"status": "all"},
        )

        print(list_result)

        if create_result.is_error or list_result.is_error:
            raise RuntimeError("Database MCP test failed.")

        print("\nDatabase MCP tests completed.")


if __name__ == "__main__":
    asyncio.run(main())
