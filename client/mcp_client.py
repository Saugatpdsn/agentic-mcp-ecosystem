
import asyncio
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters
from mcp.types import TextContent


# Project configuration
ROOT = Path(__file__).resolve().parent.parent

SERVER_FILE = ROOT / "servers" / "filesystem_server.py"

server_params = StdioServerParameters(
    command=sys.executable,
    args=[str(SERVER_FILE)],
)


def display_tools(tools):
    print("\n========== DISCOVERED MCP TOOLS ==========")

    for index, tool in enumerate(tools, 1):
        print(f"\n{index}. {tool.name}")
        print(f"Description: {tool.description}")
        print(f"Input schema: {tool.input_schema}")

    print("\n==========================================")



async def invoke_tool(client, tool_name, arguments):

    print(f"\nCalling: {tool_name}")

    result = await client.call_tool(
        tool_name,
        arguments=arguments,
    )

    if result.is_error:
        print("\nTOOL EXECUTION FAILED")

        for block in result.content:
            if hasattr(block, "text"):
                print("Error:", block.text)

        return False

    print("\nTOOL EXECUTION SUCCESSFUL")

    for block in result.content:
        if hasattr(block, "text"):
            print(block.text)
        else:
            print(block)

    if result.structured_content:
        print("\nStructured result:")
        print(result.structured_content)

    return True



async def main():

    print("Starting MCP Client...")

    async with Client(server_params) as client:

        print("\nConnected to MCP Server!")

        # Discover tools dynamically
        response = await client.list_tools()

        available_tools = response.tools

        display_tools(available_tools)

        # Build a registry from discovered tools
        tool_registry = {
            tool.name: tool
            for tool in available_tools
        }

        # Verify that the expected tools exist
        required_tools = [
            "list_files",
            "read_file",
            "write_file",
        ]

        for name in required_tools:
            if name not in tool_registry:
                raise RuntimeError(f"Missing MCP tool: {name}")

        # Test 1: List files
        await invoke_tool(
            client,
            "list_files",
            {"directory": "."},
        )

        # Test 2: Read file
        await invoke_tool(
            client,
            "read_file",
            {"file_path": "sample.txt"},
        )

        # Test 3: Write file
        await invoke_tool(
            client,
            "write_file",
            {
                "file_path": "client_test.txt",
                "content": "Hello from our custom MCP client!",
            },
        )

        print("\nAll tests completed successfully!")


if __name__ == "__main__":
    asyncio.run(main())
