"""Vector retriever exercise using Neo4j vector indexes for semantic search.

This module demonstrates how to build a production-ready RAG application that
uses Neo4j's vector similarity search for retrieving relevant documents.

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
    - Closure-based abstractions for loose coupling

Example:
    Run the module directly to see the vector retriever in action::

        $ python -m genai_integration_langchain.vector_retriever

    Or import and use programmatically::

        from vector_retriever import create_app, AppConfig

        config = AppConfig.from_env()
        app = create_app(config)
        result = app.invoke({"question": "Movies about toys coming alive"})
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import logging
import os
import re
from typing import TYPE_CHECKING, Any, Final

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.documents import (
    Document,  # noqa: TC002 - Required at runtime for StateGraph
)
from langchain_core.prompts import PromptTemplate
from langchain_neo4j import Neo4jGraph, Neo4jVector
from langchain_openai import OpenAIEmbeddings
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

# Vector search configuration
DEFAULT_VECTOR_INDEX: Final[str] = "moviePlots"
DEFAULT_EMBEDDING_PROPERTY: Final[str] = "plotEmbedding"
DEFAULT_TEXT_PROPERTY: Final[str] = "plot"
DEFAULT_SIMILARITY_K: Final[int] = 6

# Input validation constants
MAX_QUESTION_LENGTH: Final[int] = 2000
QUESTION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[\w\s\?\.,!'\-:;\"()\[\]@#$%&*+=/<>]+$",
    re.UNICODE,
)


# =============================================================================
# EXCEPTIONS
# =============================================================================


class VectorRetrieverError(Exception):
    """Base exception for vector retriever errors.

    All custom exceptions in this module inherit from this class,
    enabling catch-all error handling when needed.
    """


class ConfigurationError(VectorRetrieverError):
    """Raised when application configuration is invalid or missing.

    Examples:
        - Missing required environment variables
        - Invalid Neo4j URI format
        - Invalid model configuration
    """


class VectorSearchError(VectorRetrieverError):
    """Raised when vector similarity search fails.

    This may be caused by:
        - Network connectivity issues
        - Vector index not found
        - Embedding generation failures
        - Database unavailability
    """


class InputValidationError(VectorRetrieverError):
    """Raised when user input fails validation.

    This includes:
        - Questions exceeding length limits
        - Questions containing disallowed characters
        - Empty or whitespace-only questions
    """


class GenerationError(VectorRetrieverError):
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

    This dataclass holds all configuration required by the vector retriever.
    Using frozen=True ensures the configuration cannot be accidentally
    modified after creation, preventing subtle bugs.

    Attributes:
        neo4j_uri: The Neo4j connection URI (bolt://, neo4j://, or neo4j+s://).
        neo4j_username: Username for Neo4j authentication.
        neo4j_password: Password for Neo4j authentication.
        neo4j_database: The Neo4j database name to connect to.
        openai_model: The OpenAI model identifier to use for chat.
        embedding_model: The OpenAI model identifier for embeddings.
        vector_index_name: Name of the Neo4j vector index to use.
        similarity_k: Number of similar documents to retrieve.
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
    embedding_model: str = "text-embedding-ada-002"
    vector_index_name: str = DEFAULT_VECTOR_INDEX
    similarity_k: int = DEFAULT_SIMILARITY_K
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

        # Validate similarity_k is positive
        if self.similarity_k < 1:
            msg = f"similarity_k must be at least 1, got {self.similarity_k}"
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

        # Parse optional integer with default
        similarity_k_str: str = os.getenv("SIMILARITY_K", str(DEFAULT_SIMILARITY_K))
        try:
            similarity_k: int = int(similarity_k_str)
        except ValueError as e:
            msg = f"SIMILARITY_K must be an integer, got '{similarity_k_str}'"
            raise ConfigurationError(msg) from e

        return cls(
            neo4j_uri=get_required("NEO4J_URI"),
            neo4j_username=get_required("NEO4J_USERNAME"),
            neo4j_password=get_required("NEO4J_PASSWORD"),
            neo4j_database=get_required("NEO4J_DATABASE"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002"),
            vector_index_name=os.getenv("VECTOR_INDEX_NAME", DEFAULT_VECTOR_INDEX),
            similarity_k=similarity_k,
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
    """Application state for the vector retriever workflow.

    This TypedDict defines the shape of data flowing through the
    LangGraph workflow. Each key represents a piece of state that
    can be read or updated by workflow nodes.

    Attributes:
        question: The user's input question (validated).
        context: Retrieved documents from vector similarity search.
        answer: The generated answer from the LLM.
    """

    question: str
    context: list[Document]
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
        >>> validated = validate_question("What movies are about space?")
        >>> print(validated)
        What movies are about space?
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


def create_vector_store(config: AppConfig, graph: Neo4jGraph) -> Neo4jVector:
    """Create a Neo4j vector store from configuration.

    This factory function creates a Neo4jVector instance connected to
    an existing vector index in the Neo4j database.

    Args:
        config: The application configuration containing vector settings.
        graph: The Neo4j graph connection to use.

    Returns:
        A configured Neo4jVector instance for similarity search.

    Raises:
        VectorSearchError: If the vector index cannot be accessed.
    """
    logger.debug(
        "Creating vector store with index '%s'",
        config.vector_index_name,
    )

    try:
        embedding_model: OpenAIEmbeddings = OpenAIEmbeddings(
            model=config.embedding_model
        )
        vector_store: Neo4jVector = Neo4jVector.from_existing_index(
            embedding_model,
            graph=graph,
            index_name=config.vector_index_name,
            embedding_node_property=DEFAULT_EMBEDDING_PROPERTY,
            text_node_property=DEFAULT_TEXT_PROPERTY,
        )
    except Exception as e:
        logger.exception("Failed to create vector store")
        msg = f"Vector store creation failed: {e}"
        raise VectorSearchError(msg) from e
    else:
        logger.debug("Vector store created successfully")
        return vector_store


# =============================================================================
# WORKFLOW NODES
# =============================================================================


def create_retrieve(
    vector_store: Neo4jVector,
    similarity_k: int,
) -> Callable[[State], dict[str, list[Document]]]:
    """Create a retrieve function with the vector store bound.

    This factory function creates a retrieve node for the LangGraph
    workflow with the vector store injected. This pattern enables
    dependency injection and simplifies testing.

    Args:
        vector_store: The Neo4j vector store to use for similarity search.
        similarity_k: Number of similar documents to retrieve.

    Returns:
        A retrieve function that fetches similar documents.

    Example:
        >>> vector_store = create_vector_store(config, graph)
        >>> retrieve = create_retrieve(vector_store, k=6)
        >>> result = retrieve({"question": "Movies about robots"})
    """

    def retrieve(state: State) -> dict[str, list[Document]]:
        """Retrieve relevant documents using vector similarity search.

        This function performs semantic similarity search against the
        Neo4j vector index to find documents relevant to the question.

        Args:
            state: Current application state containing the question.

        Returns:
            Dictionary with 'context' key containing retrieved documents.

        Raises:
            VectorSearchError: If the similarity search fails.
        """
        logger.info(
            "Retrieving similar documents for question: %s",
            state["question"][:50],
        )

        try:
            context: list[Document] = vector_store.similarity_search(
                state["question"],
                k=similarity_k,
            )
        except Exception as e:
            logger.exception("Failed to perform vector similarity search")
            msg = f"Vector search failed: {e}"
            raise VectorSearchError(msg) from e
        else:
            logger.debug("Retrieved %d documents", len(context))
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
        logger.debug("Context size: %d documents", len(state["context"]))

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
    """Create and compile the vector retriever application.

    This factory function assembles all components of the vector retriever
    into a compiled LangGraph application. It handles:
    - Resource creation (graph, model, vector store)
    - Workflow node creation with dependency injection
    - Workflow graph construction and compilation

    Args:
        config: The application configuration.

    Returns:
        A compiled LangGraph application ready for invocation.

    Example:
        >>> config = AppConfig.from_env()
        >>> app = create_app(config)
        >>> result = app.invoke({"question": "Movies about time travel"})
        >>> print(result["answer"])
    """
    logger.info("Creating vector retriever application")

    # Create resources
    graph: Neo4jGraph = create_graph(config)
    model: BaseChatModel = create_model(config)
    vector_store: Neo4jVector = create_vector_store(config, graph)
    prompt: PromptTemplate = PromptTemplate.from_template(PROMPT_TEMPLATE)

    # Create workflow nodes with dependencies injected
    retrieve: Callable[[State], dict[str, list[Document]]] = create_retrieve(
        vector_store,
        config.similarity_k,
    )
    generate: Callable[[State], dict[str, str]] = create_generate(model, prompt)

    # Build and compile workflow
    workflow: StateGraph = StateGraph(State).add_sequence([retrieve, generate])
    workflow.add_edge(START, "retrieve")

    app: CompiledStateGraph = workflow.compile()
    logger.info("Vector retriever application created successfully")

    return app


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================


def run_query(question: str, config: AppConfig | None = None) -> str:
    """Run a single question through the vector retriever.

    This is a convenience function for simple use cases where you
    want to ask a single question without managing the application
    lifecycle directly.

    Args:
        question: The question to ask about movies.
        config: Optional configuration. If not provided, loads from environment.

    Returns:
        The generated answer as a string.

    Raises:
        InputValidationError: If the question is invalid.
        VectorSearchError: If vector search fails.
        GenerationError: If answer generation fails.
        ConfigurationError: If configuration is invalid.

    Example:
        >>> answer = run_query("What movie is about a pig who wants to be a sheepdog?")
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
# DEBUG UTILITIES
# =============================================================================


def format_documents_debug(
    documents: list[Document],
    *,
    max_content_length: int = 200,
    include_full_content: bool = False,
) -> str:
    """Format a list of Documents for debug output.

    This utility function converts Document objects into a readable
    JSON-like format suitable for development debugging and logging.

    Args:
        documents: List of Document objects to format.
        max_content_length: Maximum characters of content to show per document.
        include_full_content: If True, show complete content without truncation.

    Returns:
        A formatted string representation of the documents.

    Example:
        >>> docs = vector_store.similarity_search("query", k=3)
        >>> print(format_documents_debug(docs))
    """
    formatted: list[dict[str, Any]] = []

    for i, doc in enumerate(documents, 1):
        content: str = doc.page_content
        if not include_full_content and len(content) > max_content_length:
            content = content[:max_content_length] + "..."

        formatted.append(
            {
                "index": i,
                "content": content,
                "content_length": len(doc.page_content),
                "metadata": doc.metadata,
            }
        )

    return json.dumps(formatted, indent=2, default=str)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================


def main() -> None:
    """Run the vector retriever demonstration.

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

    logger.info("Starting vector retriever demonstration")

    try:
        # Create and run application
        app: CompiledStateGraph = create_app(config)

        # Run sample query
        question: str = "What is the movie with the pig who wants to be a sheep dog?"
        validated_question: str = validate_question(question)

        logger.info("Running query: %s", validated_question)
        response: dict[str, Any] = app.invoke({"question": validated_question})

        print("\n" + "=" * 60)
        print("QUESTION:", validated_question)
        print("=" * 60)
        print("ANSWER:", response["answer"])
        print("=" * 60)
        print("\nRETRIEVED DOCUMENTS:")
        for i, doc in enumerate(response["context"], 1):
            print(f"\n{i}. {doc.metadata.get('title', 'Unknown')}")
            print(f"   {doc.page_content[:100]}...")
        print("=" * 60 + "\n")

        # Debug output - formatted context for development
        logger.debug(
            "Retrieved context:\n%s",
            format_documents_debug(response["context"]),
        )

    except VectorRetrieverError:
        logger.exception("Vector retriever error occurred")
        raise SystemExit(1) from None

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        raise SystemExit(0) from None


if __name__ == "__main__":
    main()
