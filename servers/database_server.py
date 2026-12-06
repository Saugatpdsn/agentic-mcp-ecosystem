
from pathlib import Path
import sqlite3
from datetime import datetime, timezone

from mcp.server import MCPServer


# --------------------------------------------------
# SERVER CONFIGURATION
# --------------------------------------------------

mcp = MCPServer("SQLite Database MCP Server")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATA_DIR / "tasks.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)

VALID_STATUSES = {"pending", "in_progress", "completed"}
VALID_PRIORITIES = {"low", "medium", "high"}


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT DEFAULT '',
                priority TEXT NOT NULL DEFAULT 'medium',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)


initialize_database()


# --------------------------------------------------
# TOOL 1: CREATE TASK
# --------------------------------------------------

@mcp.tool()
def create_task(
    title: str,
    description: str = "",
    priority: str = "medium",
) -> dict:
    """Create a new task in the SQLite database."""

    title = title.strip()

    if not title:
        raise ValueError("Task title cannot be empty.")

    if priority not in VALID_PRIORITIES:
        raise ValueError(
            f"Invalid priority. Choose from: {sorted(VALID_PRIORITIES)}"
        )

    now = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO tasks (
                title, description, priority,
                status, created_at, updated_at
            )
            VALUES (?, ?, ?, 'pending', ?, ?)
            """,
            (title, description, priority, now, now),
        )

        task_id = cursor.lastrowid

    return {
        "success": True,
        "message": "Task created successfully.",
        "task_id": task_id,
        "title": title,
    }


# --------------------------------------------------
# TOOL 2: LIST TASKS
# --------------------------------------------------

@mcp.tool()
def list_tasks(status: str = "all") -> dict:
    """List tasks. Optionally filter by pending, in_progress or completed."""

    if status != "all" and status not in VALID_STATUSES:
        raise ValueError(
            f"Invalid status. Choose from: {sorted(VALID_STATUSES)} or all."
        )

    with get_connection() as connection:
        if status == "all":
            rows = connection.execute(
                "SELECT * FROM tasks ORDER BY id DESC"
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM tasks WHERE status = ? ORDER BY id DESC",
                (status,),
            ).fetchall()

    tasks = [dict(row) for row in rows]

    return {
        "success": True,
        "total_tasks": len(tasks),
        "tasks": tasks,
    }


# --------------------------------------------------
# TOOL 3: UPDATE TASK
# --------------------------------------------------

@mcp.tool()
def update_task(
    task_id: int,
    title: str = "",
    description: str = "",
    priority: str = "",
    status: str = "",
) -> dict:
    """Update supplied fields of an existing task."""

    updates = {}

    if title:
        updates["title"] = title.strip()

        if not updates["title"]:
            raise ValueError("Task title cannot be empty.")

    if description:
        updates["description"] = description

    if priority:
        if priority not in VALID_PRIORITIES:
            raise ValueError(
                f"Invalid priority. Choose from: {sorted(VALID_PRIORITIES)}"
            )
        updates["priority"] = priority

    if status:
        if status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status. Choose from: {sorted(VALID_STATUSES)}"
            )
        updates["status"] = status

    if not updates:
        raise ValueError("Provide at least one field to update.")

    updates["updated_at"] = datetime.now(timezone.utc).isoformat()

    # Column names are selected only from this fixed allowlist.
    columns = ", ".join(f"{column} = ?" for column in updates)
    values = list(updates.values())
    values.append(task_id)

    with get_connection() as connection:
        cursor = connection.execute(
            f"UPDATE tasks SET {columns} WHERE id = ?",
            values,
        )

        if cursor.rowcount == 0:
            raise ValueError(f"Task with ID {task_id} was not found.")

        row = connection.execute(
            "SELECT * FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()

    return {
        "success": True,
        "message": "Task updated successfully.",
        "task": dict(row),
    }


# --------------------------------------------------
# TOOL 4: DELETE TASK
# --------------------------------------------------

@mcp.tool()
def delete_task(task_id: int) -> dict:
    """Delete a task using its ID."""

    with get_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM tasks WHERE id = ?",
            (task_id,),
        )

        if cursor.rowcount == 0:
            raise ValueError(f"Task with ID {task_id} was not found.")

    return {
        "success": True,
        "message": f"Task {task_id} deleted successfully.",
    }


# --------------------------------------------------
# START MCP SERVER
# --------------------------------------------------

if __name__ == "__main__":
    mcp.run()
