
import sys
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters
from langchain_core.tools import StructuredTool
from pydantic import create_model


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SERVER_FILES = {
    "filesystem": PROJECT_ROOT / "servers" / "filesystem_server.py",
    "database": PROJECT_ROOT / "servers" / "database_server.py",
}


def create_server_parameters(server_name: str):
    """Create stdio parameters for a named MCP server."""

    if server_name not in SERVER_FILES:
        raise ValueError(f"Unknown MCP server: {server_name}")

    server_file = SERVER_FILES[server_name]

    if not server_file.exists():
        raise FileNotFoundError(
            f"{server_name} server file not found: {server_file}"
        )

    return StdioServerParameters(
        command=sys.executable,
        args=[str(server_file)],
    )


# --------------------------------------------------
# JSON SCHEMA TO PYTHON TYPES
# --------------------------------------------------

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
    """Build a Pydantic schema from an MCP tool input schema."""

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

    schema_name = (
        f"{tool.name.title().replace('_', '')}Input"
    )

    return create_model(schema_name, **fields)


# --------------------------------------------------
# MCP TOOL TO LANGCHAIN TOOL
# --------------------------------------------------

def convert_mcp_tool_to_langchain(
    client: Client,
    mcp_tool,
    server_name: str,
):
    """Convert one MCP tool into a LangChain StructuredTool."""

    args_schema = create_args_schema(mcp_tool)

    async def execute_tool(**kwargs):

        try:
            result = await client.call_tool(
                mcp_tool.name,
                arguments=kwargs,
            )

            if result.is_error:
                errors = [
                    item.text
                    for item in result.content
                    if hasattr(item, "text")
                ]

                raise RuntimeError(
                    "; ".join(errors) or "Unknown MCP tool error."
                )

            if result.structured_content is not None:
                return result.structured_content

            return [
                item.text if hasattr(item, "text") else str(item)
                for item in result.content
            ]

        except Exception as error:
            raise RuntimeError(
                f"Tool '{mcp_tool.name}' failed on "
                f"'{server_name}' MCP server: {error}"
            ) from error

    return StructuredTool.from_function(
        coroutine=execute_tool,
        name=mcp_tool.name,
        description=(
            f"[{server_name} MCP server] "
            f"{mcp_tool.description or mcp_tool.name}"
        ),
        args_schema=args_schema,
    )


# --------------------------------------------------
# MULTI-SERVER TOOL DISCOVERY
# --------------------------------------------------

async def discover_langchain_tools(server_clients: dict):
    """
    Discover tools independently from each connected MCP server.

    A discovery failure on one server does not prevent
    discovery from other connected servers.
    """

    all_tools = []
    registered_names = set()
    failed_servers = []

    for server_name, client in server_clients.items():

        print(f"\nDiscovering tools from {server_name} server...")

        try:
            response = await client.list_tools()

            for mcp_tool in response.tools:

                if mcp_tool.name in registered_names:
                    print(
                        f"  ! Duplicate tool skipped: {mcp_tool.name}"
                    )
                    continue

                langchain_tool = convert_mcp_tool_to_langchain(
                    client,
                    mcp_tool,
                    server_name,
                )

                all_tools.append(langchain_tool)
                registered_names.add(mcp_tool.name)

                print(f"  + {mcp_tool.name}")

            print(f"{server_name} tool discovery completed.")

        except Exception as error:
            failed_servers.append(server_name)

            print(
                f"  ! Could not discover tools from "
                f"{server_name}: {error}"
            )

    return all_tools, failed_servers
