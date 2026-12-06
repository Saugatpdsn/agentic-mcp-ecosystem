
import sys
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters
from langchain_core.tools import StructuredTool
from pydantic import create_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SERVER_FILE = PROJECT_ROOT / "servers" / "filesystem_server.py"


def json_type_to_python(type_name: str):
    """Convert JSON Schema types to Python types."""

    mapping = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "object": dict,
        "array": list,
    }

    return mapping.get(type_name, Any)


def create_args_schema(tool):
    """Build a Pydantic schema from MCP tool input schema."""

    schema = tool.input_schema or {}
    properties = schema.get("properties", {})
    required = schema.get("required", [])

    fields = {}

    for name, definition in properties.items():

        python_type = json_type_to_python(
            definition.get("type", "string")
        )
        
        

        if name in required:
            default = ...
        else:
            default = definition.get("default", None)

        fields[name] = (python_type, default)

    return create_model(
        f"{tool.name.title().replace('_', '')}Input",
        **fields,
    )


async def discover_langchain_tools(client: Client):
    """
    Discover tools from MCP server and convert
    them into LangChain StructuredTools.
    """

    response = await client.list_tools()

    langchain_tools = []

    for mcp_tool in response.tools:

        args_schema = create_args_schema(mcp_tool)

        # Capture the correct tool name in each closure.
        async def execute_tool(
            tool_name=mcp_tool.name,
            **kwargs
        ):
            result = await client.call_tool(
                tool_name,
                arguments=kwargs,
            )

            if result.is_error:
                errors = [
                    item.text
                    for item in result.content
                    if hasattr(item, "text")
                ]

                raise RuntimeError(
                    f"MCP tool {tool_name} failed: {errors}"
                )

            if result.structured_content is not None:
                return result.structured_content

            return [
                item.text if hasattr(item, "text") else str(item)
                for item in result.content
            ]

        langchain_tool = StructuredTool.from_function(
            coroutine=execute_tool,
            name=mcp_tool.name,
            description=mcp_tool.description or mcp_tool.name,
            args_schema=args_schema,
        )

        langchain_tools.append(langchain_tool)

    return langchain_tools


def create_server_parameters():
    """Configure the filesystem MCP server."""

    return StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_FILE)],
    )
