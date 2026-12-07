
# Agentic MCP Ecosystem

An AI-powered workspace that combines **Model Context Protocol (MCP), LangGraph, LangChain, and Google Gemini** to enable an AI agent to interact with multiple independent MCP servers.

The application provides a Streamlit interface where users can manage workspace files, interact with a SQLite database, and execute multi-step tasks through natural-language instructions.

## Overview

The Agentic MCP Ecosystem demonstrates how an AI agent can connect to multiple MCP servers, dynamically discover their tools, and execute operations across different services.

Instead of manually selecting tools, users can describe what they want to accomplish. The agent determines which tools are required, executes them, and generates a natural-language response based on the actual results.

## Features

### AI Agent
- Google Gemini integration.
- LangGraph-based agent orchestration.
- Dynamic MCP tool discovery.
- Automatic tool selection and execution.
- Multi-step tool workflows.
- Natural-language responses.
- Error handling for failed tool executions.

### Filesystem MCP Server
- List files and directories.
- Read file contents.
- Create and update files.
- Workspace-level path restrictions.

### Database MCP Server
- Create tasks.
- Retrieve tasks.
- Update task details.
- Delete tasks.
- SQLite persistence.
- Input validation and parameterized SQL queries.

### Multi-Server Integration
- Connect to multiple independent MCP servers.
- Discover tools dynamically.
- Route tool calls to the appropriate server.
- Handle individual server connection failures.

### Streamlit Dashboard
- Overview dashboard.
- AI Assistant chat interface.
- Filesystem browser.
- File reading and writing.
- Task management.
- Activity and tool execution history.
- MCP server connection status.

## Architecture

```text
                  USER
                   |
                   v
           STREAMLIT DASHBOARD
                   |
                   v
              AI AGENT
                   |
              GOOGLE GEMINI
                   |
                   v
              LANGGRAPH
                   |
             TOOL SELECTION
                   |
                   v
          LANGCHAIN MCP TOOLS
                   |
          +--------+--------+
          |                 |
          v                 v
   FILESYSTEM MCP      DATABASE MCP
       SERVER              SERVER
          |                 |
          v                 v
     WORKSPACE           SQLITE
       FILES             DATABASE
          |                 |
          +--------+--------+
                   |
                   v
             TOOL RESULTS
                   |
                   v
           NATURAL LANGUAGE
               RESPONSE
```

## Technology Stack

| Category | Technology |
|---|---|
| Programming language | Python 3.12 |
| AI model | Google Gemini |
| Agent orchestration | LangGraph |
| AI framework | LangChain |
| Protocol | Model Context Protocol (MCP) |
| Frontend | Streamlit |
| Database | SQLite |
| Data handling | Pandas |
| Configuration | Python Dotenv |

## Project Structure

```text
agentic-mcp-ecosystem/
│
├── agent/
│   ├── __init__.py
│   ├── graph.py
│   ├── main.py
│   └── mcp_tools.py
│
├── client/
│   ├── __init__.py
│   ├── mcp_client.py
│   ├── database_client.py
│   └── multi_server_client.py
│
├── servers/
│   ├── __init__.py
│   ├── filesystem_server.py
│   └── database_server.py
│
├── workspace/
│   ├── sample.txt
│   ├── agent_test.txt
│   └── client_test.txt
│
├── data/
│   └── tasks.db
│
├── logs/
│   └── agent.log
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Getting Started

### 1. Prerequisites

- Python 3.12
- Git
- A Google Gemini API key
- PowerShell (for Windows commands)

### 2. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd agentic-mcp-ecosystem
```

Replace `YOUR_REPOSITORY_URL` with your Git repository URL.

### 3. Create a Virtual Environment

```powershell
py -3.12 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
GEMINI_MODEL=your_configured_gemini_model

# Optional application password
APP_PASSWORD=
```

Use your own Gemini API key. Never commit your actual `.env` file to Git.

### 6. Run the Streamlit Application

```powershell
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Available MCP Tools

### Filesystem Server

| Tool | Description |
|---|---|
| `list_files` | Lists files in a workspace directory |
| `read_file` | Reads a file from the workspace |
| `write_file` | Creates or updates a workspace file |

### Database Server

| Tool | Description |
|---|---|
| `create_task` | Creates a new task |
| `list_tasks` | Retrieves tasks by status |
| `update_task` | Updates an existing task |
| `delete_task` | Deletes a task |

## Example Interactions

Users can interact with the AI agent using natural language.

### Filesystem Operations

```text
List all files in my workspace.
```

```text
Read sample.txt and summarize its contents.
```

```text
Create a file named notes.txt containing my project ideas.
```

### Database Operations

```text
Show all pending tasks.
```

```text
Create a high-priority task to review the MCP architecture.
```

```text
Update task 3 and mark it as completed.
```

### Multi-Server Operations

```text
Read sample.txt and create a database task
based on the main points in the file.
```

The agent can use multiple MCP tools to complete a single request.

## Security Considerations

- Filesystem operations are restricted to the authorized workspace directory.
- File paths are resolved and validated before access.
- SQLite queries use parameterized values.
- Database inputs are validated.
- API credentials are stored in environment variables.
- The optional application password can restrict access to the Streamlit interface.

The application password is a basic access gate, not a replacement for production-grade user authentication.

## Running the Agent from the Terminal

The Streamlit interface is the primary user interface. The command-line agent can also be started independently:

```powershell
python -m agent.main
```

## Future Improvements

- Persistent conversation history.
- Authentication and role-based access control.
- MCP server health monitoring and reconnection.
- Improved observability and tracing.
- Docker-based deployment.
- Production hosting with HTTPS.
- More MCP server integrations.
- Automated agent evaluation.

## Project Goals

This project explores practical applications of the Model Context Protocol and agentic AI architecture.

Its primary goals are:

1. Understand how MCP clients and servers communicate.
2. Build an agent that dynamically discovers and uses external tools.
3. Integrate multiple independent MCP servers.
4. Enable coordinated operations across different services.
5. Build a usable interface for interacting with an agentic system.

---

**Built with Python, Google Gemini, LangGraph, LangChain, MCP, and Streamlit.**
