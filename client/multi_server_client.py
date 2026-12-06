
import asyncio
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FILESYSTEM_SERVER = ROOT / "servers" / "filesystem_server.py"
DATABASE_SERVER = ROOT / "servers" / "database_server.py"


filesystem_params = StdioServerParameters(
    command=sys.executable,
    args=[str(FILESYSTEM_SERVER)],
)

database_params = StdioServerParameters(
    command=sys.executable,
    args=[str(DATABASE_SERVER)],
)


# --------------------------------------------------
# TOOL DISCOVERY AND REGISTRY
# --------------------------------------------------

async def discover_tools(client, server_name):
    response = await client.list_tools()

    tools = response.tools

    print(f"\n{server_name} discovered {len(tools)} tools:")

    for tool in tools:
        print(f"  - {tool.name}: {tool.description}")

    return tools


def build_tool_registry(server_clients, server_tools):
    registry = {}

    for server_name, tools in server_tools.items():
        client = server_clients[server_name]

        for tool in tools:
            if tool.name in registry:
                raise ValueError(
                    f"Duplicate tool name detected: {tool.name}"
                )

            registry[tool.name] = {
                "server": server_name,
                "client": client,
                "tool": tool,
            }

    return registry


# --------------------------------------------------
# TOOL EXECUTION
# --------------------------------------------------

async def execute_tool(registry, tool_name, arguments):
    if tool_name not in registry:
        print(f"Tool not found: {tool_name}")
        return False

    entry = registry[tool_name]

    server_name = entry["server"]
    client = entry["client"]

    print(f"\nExecuting tool: {tool_name}")
    print(f"Server: {server_name}")

    try:
        result = await client.call_tool(
            tool_name,
            arguments=arguments,
        )

        if result.is_error:
            print("\nTool execution failed:")

            for block in result.content:
                if hasattr(block, "text"):
                    print(block.text)

            return False

        print("\nTool execution successful:")

        for block in result.content:
            if hasattr(block, "text"):
                print(block.text)
            else:
                print(block)

        if result.structured_content:
            print("\nStructured result:")
            print(result.structured_content)

        return True

    except Exception as error:
        print(f"\nError executing {tool_name}: {error}")
        return False


# --------------------------------------------------
# MAIN
# --------------------------------------------------

async def main():

    print("=" * 55)
    print("       MULTI-SERVER MCP CLIENT")
    print("=" * 55)

    try:
        # Connect to both MCP servers simultaneously.
        async with (
            Client(filesystem_params) as filesystem_client,
            Client(database_params) as database_client,
        ):

            print("\nConnected to both MCP servers!")

            server_clients = {
                "filesystem": filesystem_client,
                "database": database_client,
            }

            # Discover tools from each server.
            server_tools = {}

            for server_name, client in server_clients.items():
                server_tools[server_name] = await discover_tools(
                    client,
                    server_name,
                )

            # Aggregate all discovered tools.
            tool_registry = build_tool_registry(
                server_clients,
                server_tools,
            )

            print("\n" + "=" * 55)
            print("       AGGREGATED TOOL REGISTRY")
            print("=" * 55)

            for name, entry in tool_registry.items():
                print(
                    f"{name} -> {entry['server']}"
                )

            print(
                f"\nTotal available tools: {len(tool_registry)}"
            )

            # --------------------------------------------------
            # TEST 1: FILESYSTEM SERVER
            # --------------------------------------------------

            print("\n\nTEST 1: FILESYSTEM SERVER")

            await execute_tool(
                tool_registry,
                "list_files",
                {"directory": "."},
            )

            # --------------------------------------------------
            # TEST 2: DATABASE SERVER
            # --------------------------------------------------

            print("\n\nTEST 2: DATABASE SERVER")

            await execute_tool(
                tool_registry,
                "list_tasks",
                {"status": "all"},
            )

            print("\n\nMulti-server MCP tests completed!")

    except Exception as error:
        print(f"\nMCP connection error: {error}")


if __name__ == "__main__":
    asyncio.run(main())
