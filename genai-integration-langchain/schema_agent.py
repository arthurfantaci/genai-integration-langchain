"""Schema-aware agent exercise using Neo4j graph schema for context.

This module demonstrates how to build a production-ready RAG application that
uses Neo4j's graph schema information to inform responses.

Type Annotation Style:
    This module uses explicit type annotations on all local variables for
    documentation purposes, even where type inference would suffice. This
    approach improves code readability and serves as inline documentation
    for developers unfamiliar with the LangChain/LangGraph type system.

Production Patterns Demonstrated:
    - Structured logging with context
    - Custom exception hierarchy with exception chaining
    - Configuration management with validation
    - Dependency injection for testability
    - Input validation and sanitization
    - Resource lifecycle management
    - Protocol-based abstractions for loose coupling

Example:
    Run the module directly to see the schema agent in action::

        $ python -m genai_integration_langchain.schema_agent

    Or import and use programmatically::

        from schema_agent import create_app, AppConfig

        config = AppConfig.from_env()
        app = create_app(config)
        result = app.invoke({"question": "What entities exist?"})
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import logging
import os
import re
from typing import TYPE_CHECKING, Any, Final

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_neo4j import Neo4jGraph
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import BaseMessage
    from langchain_core.prompt_values import PromptValue
    from langgraph.graph.state import CompiledStateGraph


# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

logger: logging.Logger = logging.getLogger(__name__)


# =============================================================================
# CONSTANTS
# =============================================================================

# Prompt template for question answering
PROMPT_TEMPLATE: Final[str] = """\
Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know.
Don't try to make up an answer.

{context}

Question: {question}

Answer:"""

# Input validation constants
MAX_QUESTION_LENGTH: Final[int] = 2000
QUESTION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[\w\s\?\.,!'\-:;\"()\[\]@#$%&*+=/<>]+$",
    re.UNICODE,
)


# =============================================================================
# EXCEPTIONS
# =============================================================================


class SchemaAgentError(Exception):
    """Base exception for schema agent errors.

    All custom exceptions in this module inherit from this class,
    enabling catch-all error handling when needed.
    """


class ConfigurationError(SchemaAgentError):
    """Raised when application configuration is invalid or missing.

    Examples:
        - Missing required environment variables
        - Invalid Neo4j URI format
        - Invalid model configuration
    """


class SchemaRetrievalError(SchemaAgentError):
    """Raised when schema retrieval from Neo4j fails.

    This may be caused by:
        - Network connectivity issues
        - Authentication failures
        - Database unavailability
        - Invalid Cypher queries
    """


class InputValidationError(SchemaAgentError):
    """Raised when user input fails validation.

    This includes:
        - Questions exceeding length limits
        - Questions containing disallowed characters
        - Empty or whitespace-only questions
    """


class GenerationError(SchemaAgentError):
    """Raised when LLM response generation fails.

    This may be caused by:
        - API rate limiting
        - Invalid API credentials
        - Model unavailability
        - Context length exceeded
    """


# =============================================================================
# CONFIGURATION
# =============================================================================


@dataclass(frozen=True)
class AppConfig:
    """Immutable application configuration with validation.

    This dataclass holds all configuration required by the schema agent.
    Using frozen=True ensures the configuration cannot be accidentally
    modified after creation, preventing subtle bugs.

    Attributes:
        neo4j_uri: The Neo4j connection URI (bolt://, neo4j://, or neo4j+s://).
        neo4j_username: Username for Neo4j authentication.
        neo4j_password: Password for Neo4j authentication.
        neo4j_database: The Neo4j database name to connect to.
        openai_model: The OpenAI model identifier to use.
        log_level: Logging level for the application.

    Example:
        >>> config = AppConfig.from_env()
        >>> print(config.openai_model)
        gpt-4o
    """

    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    neo4j_database: str
    openai_model: str = "gpt-4o"
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        """Validate configuration values after initialization.

        Raises:
            ConfigurationError: If any configuration value is invalid.
        """
        # Validate Neo4j URI scheme
        valid_schemes: tuple[str, ...] = ("bolt://", "neo4j://", "neo4j+s://")
        if not self.neo4j_uri.startswith(valid_schemes):
            msg = (
                f"Invalid Neo4j URI scheme: {self.neo4j_uri}. "
                f"Must start with one of: {', '.join(valid_schemes)}"
            )
            raise ConfigurationError(msg)

        # Validate required fields are not empty
        required_fields: dict[str, str] = {
            "neo4j_username": self.neo4j_username,
            "neo4j_password": self.neo4j_password,
            "neo4j_database": self.neo4j_database,
        }
        for field_name, field_value in required_fields.items():
            if not field_value or not field_value.strip():
                msg = f"Configuration field '{field_name}' cannot be empty"
                raise ConfigurationError(msg)

        # Validate log level
        valid_levels: set[str] = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.log_level.upper() not in valid_levels:
            msg = f"Invalid log level: {self.log_level}. Must be one of: {valid_levels}"
            raise ConfigurationError(msg)

    @classmethod
    def from_env(cls) -> AppConfig:
        """Create configuration from environment variables.

        This factory method loads the .env file and creates a validated
        configuration instance from environment variables.

        Returns:
            A validated AppConfig instance.

        Raises:
            ConfigurationError: If required environment variables are missing
                or if validation fails.

        Example:
            >>> config = AppConfig.from_env()
            >>> app = create_app(config)
        """
        load_dotenv()

        def get_required(name: str) -> str:
            value: str | None = os.getenv(name)
            if value is None:
                msg = f"Required environment variable '{name}' is not set"
                raise ConfigurationError(msg)
            return value

        return cls(
            neo4j_uri=get_required("NEO4J_URI"),
            neo4j_username=get_required("NEO4J_USERNAME"),
            neo4j_password=get_required("NEO4J_PASSWORD"),
            neo4j_database=get_required("NEO4J_DATABASE"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Get the cached application configuration.

    This function caches the configuration after the first load,
    ensuring environment variables are only read once.

    Returns:
        The cached AppConfig instance.

    Raises:
        ConfigurationError: If configuration loading or validation fails.
    """
    return AppConfig.from_env()


# =============================================================================
# STATE DEFINITION
# =============================================================================


class State(TypedDict):
    """Application state for the schema agent workflow.

    This TypedDict defines the shape of data flowing through the
    LangGraph workflow. Each key represents a piece of state that
    can be read or updated by workflow nodes.

    Attributes:
        question: The user's input question (validated).
        context: Retrieved schema context as a list of dictionaries.
        answer: The generated answer from the LLM.
    """

    question: str
    context: list[dict[str, Any]]
    answer: str


# =============================================================================
# INPUT VALIDATION
# =============================================================================


def validate_question(question: str) -> str:
    """Validate and sanitize a user question.

    This function ensures the question meets security and format
    requirements before processing. It strips whitespace and
    validates against length and character pattern constraints.

    Args:
        question: The raw user question to validate.

    Returns:
        The validated and sanitized question.

    Raises:
        InputValidationError: If the question fails validation.

    Example:
        >>> validated = validate_question("What entities exist?")
        >>> print(validated)
        What entities exist?
    """
    # Handle None or non-string input
    if not isinstance(question, str):
        msg = f"Question must be a string, got {type(question).__name__}"
        raise InputValidationError(msg)

    # Strip and check for empty
    cleaned: str = question.strip()
    if not cleaned:
        msg = "Question cannot be empty or whitespace-only"
        raise InputValidationError(msg)

    # Check length
    if len(cleaned) > MAX_QUESTION_LENGTH:
        msg = (
            f"Question exceeds maximum length of {MAX_QUESTION_LENGTH} characters "
            f"(got {len(cleaned)})"
        )
        raise InputValidationError(msg)

    # Check for valid characters (permissive but blocks control characters)
    if not QUESTION_PATTERN.match(cleaned):
        msg = "Question contains invalid characters"
        raise InputValidationError(msg)

    logger.debug("Question validated successfully: %s", cleaned[:50])
    return cleaned


# =============================================================================
# RESOURCE FACTORIES
# =============================================================================


def create_graph(config: AppConfig) -> Neo4jGraph:
    """Create a Neo4j graph connection from configuration.

    This factory function creates a new Neo4jGraph instance using
    the provided configuration. Each call creates a new connection.

    Args:
        config: The application configuration containing Neo4j credentials.

    Returns:
        A configured Neo4jGraph instance.

    Note:
        For production use with high concurrency, consider implementing
        connection pooling or using a connection manager.
    """
    logger.debug("Creating Neo4j graph connection to %s", config.neo4j_uri)
    return Neo4jGraph(
        url=config.neo4j_uri,
        username=config.neo4j_username,
        password=config.neo4j_password,
        database=config.neo4j_database,
    )


def create_model(config: AppConfig) -> BaseChatModel:
    """Create a language model from configuration.

    This factory function initializes the chat model specified
    in the configuration.

    Args:
        config: The application configuration containing model settings.

    Returns:
        A configured chat model instance.
    """
    logger.debug("Creating language model: %s", config.openai_model)
    return init_chat_model(config.openai_model, model_provider="openai")


# =============================================================================
# WORKFLOW NODES
# =============================================================================


def create_retrieve(
    graph: Neo4jGraph,
) -> Callable[[State], dict[str, list[dict[str, Any]]]]:
    """Create a retrieve function with the Neo4j graph bound.

    This factory function creates a retrieve node for the LangGraph
    workflow with the graph connection injected. This pattern enables
    dependency injection and simplifies testing.

    Args:
        graph: The Neo4j graph connection to use for queries.

    Returns:
        A retrieve function that fetches schema context.

    Example:
        >>> graph = create_graph(config)
        >>> retrieve = create_retrieve(graph)
        >>> result = retrieve({"question": "What entities?"})
    """

    def retrieve(state: State) -> dict[str, list[dict[str, Any]]]:
        """Retrieve schema context from Neo4j.

        This function queries the Neo4j database for schema visualization
        data, which includes node labels, relationship types, and their
        connections.

        Args:
            state: Current application state containing the question.

        Returns:
            Dictionary with 'context' key containing schema data.

        Raises:
            SchemaRetrievalError: If the database query fails.
        """
        logger.info(
            "Retrieving schema context for question: %s",
            state["question"][:50],
        )

        try:
            context: list[dict[str, Any]] = graph.query(
                "CALL db.schema.visualization()"
            )
        except Exception as e:
            logger.exception("Failed to retrieve schema from Neo4j")
            msg = f"Schema retrieval failed: {e}"
            raise SchemaRetrievalError(msg) from e
        else:
            logger.debug("Retrieved %d schema elements", len(context))
            return {"context": context}

    return retrieve


def create_generate(
    model: BaseChatModel,
    prompt: PromptTemplate,
) -> Callable[[State], dict[str, str]]:
    """Create a generate function with model and prompt bound.

    This factory function creates a generate node for the LangGraph
    workflow with dependencies injected. This pattern enables
    easy testing with mock models.

    Args:
        model: The language model to use for generation.
        prompt: The prompt template for formatting queries.

    Returns:
        A generate function that produces answers from context.

    Example:
        >>> model = create_model(config)
        >>> prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)
        >>> generate = create_generate(model, prompt)
        >>> result = generate(state)
    """

    def generate(state: State) -> dict[str, str]:
        """Generate an answer based on the question and context.

        This function formats the prompt with the current state,
        invokes the language model, and extracts the response.

        Args:
            state: Current application state with question and context.

        Returns:
            Dictionary with 'answer' key containing the generated response.

        Raises:
            GenerationError: If the LLM invocation fails.
        """
        logger.info("Generating answer for question: %s", state["question"][:50])
        logger.debug("Context size: %d elements", len(state["context"]))

        try:
            messages: PromptValue = prompt.invoke(
                {"question": state["question"], "context": state["context"]}
            )
            response: BaseMessage = model.invoke(messages)
            answer: str = str(response.content)
        except Exception as e:
            logger.exception("Failed to generate answer")
            msg = f"Answer generation failed: {e}"
            raise GenerationError(msg) from e
        else:
            logger.debug("Generated answer length: %d characters", len(answer))
            return {"answer": answer}

    return generate


# =============================================================================
# APPLICATION FACTORY
# =============================================================================


def create_app(config: AppConfig) -> CompiledStateGraph:
    """Create and compile the schema agent application.

    This factory function assembles all components of the schema agent
    into a compiled LangGraph application. It handles:
    - Resource creation (graph, model)
    - Workflow node creation with dependency injection
    - Workflow graph construction and compilation

    Args:
        config: The application configuration.

    Returns:
        A compiled LangGraph application ready for invocation.

    Example:
        >>> config = AppConfig.from_env()
        >>> app = create_app(config)
        >>> result = app.invoke({"question": "What node types exist?"})
        >>> print(result["answer"])
    """
    logger.info("Creating schema agent application")

    # Create resources
    graph: Neo4jGraph = create_graph(config)
    model: BaseChatModel = create_model(config)
    prompt: PromptTemplate = PromptTemplate.from_template(PROMPT_TEMPLATE)

    # Create workflow nodes with dependencies injected
    retrieve: Callable[[State], dict[str, list[dict[str, Any]]]] = create_retrieve(
        graph
    )
    generate: Callable[[State], dict[str, str]] = create_generate(model, prompt)

    # Build and compile workflow
    workflow: StateGraph = StateGraph(State).add_sequence([retrieve, generate])
    workflow.add_edge(START, "retrieve")

    app: CompiledStateGraph = workflow.compile()
    logger.info("Schema agent application created successfully")

    return app


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================


def run_query(question: str, config: AppConfig | None = None) -> str:
    """Run a single question through the schema agent.

    This is a convenience function for simple use cases where you
    want to ask a single question without managing the application
    lifecycle directly.

    Args:
        question: The question to ask about the schema.
        config: Optional configuration. If not provided, loads from environment.

    Returns:
        The generated answer as a string.

    Raises:
        InputValidationError: If the question is invalid.
        SchemaRetrievalError: If schema retrieval fails.
        GenerationError: If answer generation fails.
        ConfigurationError: If configuration is invalid.

    Example:
        >>> answer = run_query("What types of nodes exist in the database?")
        >>> print(answer)
    """
    # Validate input
    validated_question: str = validate_question(question)

    # Get or create configuration
    effective_config: AppConfig = config if config is not None else get_config()

    # Create and run application
    app: CompiledStateGraph = create_app(effective_config)
    result: dict[str, Any] = app.invoke({"question": validated_question})

    return result["answer"]


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================


def main() -> None:
    """Run the schema agent demonstration.

    This function serves as the main entry point when running the module
    directly. It configures logging, creates the application, and runs
    a sample query.
    """
    # Configure logging based on environment
    config: AppConfig = get_config()
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    logger.info("Starting schema agent demonstration")

    try:
        # Create and run application
        app: CompiledStateGraph = create_app(config)

        # Run sample query
        question: str = "How is the graph structured?"
        validated_question: str = validate_question(question)

        logger.info("Running query: %s", validated_question)
        response: dict[str, Any] = app.invoke({"question": validated_question})

        print("\n" + "=" * 60)
        print("QUESTION:", validated_question)
        print("=" * 60)
        print("ANSWER:", response["answer"])
        print("=" * 60 + "\n")

    except SchemaAgentError as e:
        logger.exception("Schema agent error occurred")
        raise SystemExit(1) from e

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        raise SystemExit(0) from None


if __name__ == "__main__":
    main()
