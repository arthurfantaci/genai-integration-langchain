# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a course repository for the Neo4j GraphAcademy course "Using Neo4j with LangChain". It contains hands-on exercises demonstrating LangChain integration with Neo4j graph databases for building GenAI applications.

## Development Commands

```bash
# Install all dependencies including dev tools
uv sync --group dev

# Run the environment test to verify setup
python genai-integration-langchain/test_environment.py

# Run solution tests
uv run pytest genai-integration-langchain/solutions

# Run a single Python file
uv run python genai-integration-langchain/<filename>.py

# === Linting & Formatting (ruff) ===
uv run ruff check .                    # Check for issues
uv run ruff check . --fix              # Auto-fix issues
uv run ruff format .                   # Format code (Black-compatible)
uv run ruff format --check .           # Check formatting without changing

# === Type Checking (ty) ===
uv run ty check .                      # Full type check
uv run ty check <file.py>              # Check single file
```

## Architecture

The project uses **LangGraph** as the orchestration framework for building retrieval-augmented generation (RAG) workflows. Each exercise file follows a consistent pattern:

1. Load environment variables with `dotenv`
2. Initialize LLM via `init_chat_model()` (OpenAI GPT-4o)
3. Connect to Neo4j using `Neo4jGraph` from `langchain_neo4j`
4. Define a `State` TypedDict for workflow state management
5. Implement `retrieve()` and `generate()` functions as workflow steps
6. Compile and run with `StateGraph`

### Key Integration Patterns

- **Vector Search**: Uses Neo4j vector indexes with `langchain_neo4j` for semantic search
- **Cypher QA**: Natural language to Cypher query generation for graph queries
- **Graph Retrieval**: Combines vector similarity with graph traversal

### Directory Structure

- `genai-integration-langchain/` - Exercise starter files (incomplete implementations)
- `genai-integration-langchain/solutions/` - Complete reference implementations
- `conftest.py` - Pytest fixtures including `TestHelpers` for running modules with mocked I/O

## Code Style

This project uses **strict linting** with ruff and ty. Key conventions:

- **Docstrings**: Google style (see `pyproject.toml` for example format)
- **Formatting**: ruff format (Black-compatible, 88 char line length)
- **Type hints**: Required on all public functions
- **Imports**: Auto-sorted by ruff (stdlib → third-party → first-party)

The `solutions/` directory is excluded from linting to preserve reference implementations.

## VS Code Setup

The `.vscode/` directory contains IDE configuration for optimal Python development:

- **settings.json** - Python interpreter, Ruff linting, format-on-save
- **extensions.json** - Recommended extensions (install prompt on open)
- **launch.json** - Debug configurations for running/testing files

If you see "Cannot resolve imported module" errors, the Python interpreter isn't set correctly:
1. Press `Cmd+Shift+P` → "Python: Select Interpreter"
2. Choose `.venv/bin/python` from this project

## Environment Variables

Required in `.env` file (see `.env.example`):
- `OPENAI_API_KEY` - OpenAI API key
- `NEO4J_URI` - Neo4j connection URI
- `NEO4J_USERNAME` - Neo4j username
- `NEO4J_PASSWORD` - Neo4j password
- `NEO4J_DATABASE` - Neo4j database name

## Production Patterns Reference

The `schema_agent.py` module has been refactored to demonstrate production-ready Python patterns. When asked to apply similar patterns to other exercise files, use these conventions:

### 1. Module Structure (10 sections)
```
1. MODULE DOCSTRING - Purpose, patterns, usage examples
2. IMPORTS - Runtime imports, then TYPE_CHECKING block
3. LOGGING CONFIGURATION - Module-level logger
4. CONSTANTS - Final types for immutable values
5. EXCEPTIONS - Custom exception hierarchy
6. CONFIGURATION - Immutable dataclass with validation
7. STATE DEFINITION - TypedDict for workflow state
8. INPUT VALIDATION - Security-conscious validation
9. RESOURCE FACTORIES - Dependency injection setup
10. WORKFLOW NODES - Closure-based DI
11. APPLICATION FACTORY - Main composition root
12. CONVENIENCE FUNCTIONS - Simple API for common use cases
13. MAIN ENTRY POINT - CLI execution with proper error handling
```

### 2. Exception Hierarchy Pattern
```python
class ModuleError(Exception):
    """Base exception for module errors."""

class ConfigurationError(ModuleError):
    """Invalid configuration."""

class RetrievalError(ModuleError):
    """Data retrieval failed."""

class GenerationError(ModuleError):
    """LLM generation failed."""

class InputValidationError(ModuleError):
    """User input validation failed."""
```

### 3. Configuration Dataclass Pattern
```python
@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration with validation."""
    field: str
    optional_field: str = "default"

    def __post_init__(self) -> None:
        """Validate on creation."""
        if not self.field:
            raise ConfigurationError("field cannot be empty")

    @classmethod
    def from_env(cls) -> AppConfig:
        """Factory method to load from environment."""
        load_dotenv()
        return cls(field=get_required_env("FIELD"))
```

### 4. Closure-Based Dependency Injection
```python
def create_retrieve(graph: Neo4jGraph) -> Callable[[State], dict[str, Any]]:
    """Create retrieve function with graph bound."""
    def retrieve(state: State) -> dict[str, Any]:
        # graph captured in closure - enables testing with mocks
        return {"context": graph.query("...")}
    return retrieve
```

### 5. try/except/else Pattern (TRY300)
```python
try:
    result = risky_operation()
except SpecificError as e:
    logger.exception("Operation failed")
    raise CustomError("message") from e
else:
    # Only runs if no exception - clearer intent
    logger.debug("Success")
    return result
```

### 6. TYPE_CHECKING Block
```python
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langgraph.graph.state import CompiledStateGraph
```

### 7. Logging Best Practices
- Use `logger = logging.getLogger(__name__)` at module level
- Use `%s` formatting, not f-strings: `logger.info("Value: %s", value)`
- Use `logger.exception()` inside except blocks (auto-includes traceback)
- Don't pass exception object to `logger.exception()` (TRY401)

### 8. Input Validation Pattern
```python
MAX_LENGTH: Final[int] = 2000
VALID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[\w\s]+$")

def validate_input(value: str) -> str:
    """Validate and sanitize input."""
    if not isinstance(value, str):
        raise InputValidationError(f"Expected str, got {type(value).__name__}")
    cleaned = value.strip()
    if len(cleaned) > MAX_LENGTH:
        raise InputValidationError(f"Exceeds {MAX_LENGTH} chars")
    if not VALID_PATTERN.match(cleaned):
        raise InputValidationError("Invalid characters")
    return cleaned
```

### 9. Application Factory Pattern
```python
def create_app(config: AppConfig) -> CompiledStateGraph:
    """Create and compile the application."""
    graph = create_graph(config)
    model = create_model(config)
    retrieve = create_retrieve(graph)
    generate = create_generate(model, prompt)

    # Note: StateGraph and CompiledStateGraph are not open generics
    # Don't use StateGraph[State] or CompiledStateGraph[State]
    workflow: StateGraph = StateGraph(State).add_sequence([retrieve, generate])
    workflow.add_edge(START, "retrieve")
    return workflow.compile()
```

### 10. Main Entry Point Pattern
```python
def main() -> None:
    """CLI entry point with proper error handling."""
    config = get_config()
    logging.basicConfig(level=getattr(logging, config.log_level.upper()))

    try:
        app = create_app(config)
        result = app.invoke({"question": "..."})
        print(result["answer"])
    except ModuleError:
        logger.exception("Application error occurred")
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        raise SystemExit(0) from None
```
