from pathlib import Path

from mcp.server import MCPServer

# Server Configuration

mcp = MCPServer("FileSystem MCP Server")

BASE_DIR = Path(__file__).resolve().parent.parent / "workspace"
BASE_DIR.mkdir(parents=True, exist_ok=True)

def get_safe_path(file_path: str) -> Path:
  """
  Resolve a requested path and prevent access outside the workspace directory.

  """

  target = (BASE_DIR / file_path).resolve()
  base = BASE_DIR.resolve()

  if not target.is_relative_to(base):
    raise ValueError("Access denied: Path is outside the workspace.")

  return target


# Tool 1: LIST FILES

@mcp.tool()

@mcp.tool()
def list_files(directory: str = ".") -> dict:
    """
    List files and directories inside the workspace.

    Args:
        directory: Relative directory path.
    """
    target = get_safe_path(directory)

    if not target.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    if not target.is_dir():
        raise NotADirectoryError(
            f"Not a directory: {directory}"
        )

    files = []

    for item in sorted(target.iterdir()):

        files.append({
            "name": item.name,
            "type": (
                "directory" if item.is_dir()
                else "file"
            ),
            "size_bytes": (
                item.stat().st_size
                if item.is_file()
                else None
            ),
        })

    return {
        "directory": directory,
        "total_items": len(files),
        "files": files,
    }




# TOOL 2: Read FILE

@mcp.tool()
def read_file(file_path: str)-> str:
  """
  Read a UTF-8 text file from the workspace

  Args:
      file_path: Relative file path

  """
  target = get_safe_path(file_path)

  if not target.exists():
    raise FileNotFoundError(f"File Not found: {file_path}") 

  if not target.is_file():
    raise ValueError(f"Not a file: {file_path}")

  return target.read_text(encoding="utf-8")

# TOOL 3: Write File
@mcp.tool()
def write_file(file_path: str, content: str) -> str:
  """
  Create or update a UTF-8 text file in the workspace.

  Parent directories are created automatically.

  Args: 
      file_path: Relative file path.
      content: Text content to write.
  """ 

  target = get_safe_path(file_path)

  if target.exists() and not target.is_file():
    raise ValueError("The requested path is not a File.")

  target.parent.mkdir(parents=True, exist_ok=True)

  # Re-check after creating parents directories.
  target = get_safe_path(file_path)

  target.write_text(content, encoding="utf-8")

  return f"Successfully saved: {file_path}"

# START MCP SERVER

if __name__ == "__main__":
  mcp.run()