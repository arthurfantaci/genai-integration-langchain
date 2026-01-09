"""Shared infrastructure for RAG applications.

This module provides the foundational components shared across all retrieval
strategies: configuration management, exception hierarchies, input validation,
resource factories, and common constants.

Production Patterns:
    - Immutable configuration with validation (frozen dataclass)
    - Custom exception hierarchy with exception chaining
    - Input validation and sanitization
    - Resource factories for dependency injection
    - Structured logging with module-level loggers

Example:
    >>> from rag_base import AppConfig, create_graph, create_model
    >>> config = AppConfig.from_env()
    >>> graph = create_graph(config)
    >>> model = create_model(config)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
import logging
import os
import re
from typing import TYPE_CHECKING, Any, Final

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_neo4j import Neo4jGraph

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel


# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

logger: logging.Logger = logging.getLogger(__name__)


# =============================================================================
# CONSTANTS
# =============================================================================

# Default prompt template for question answering
PROMPT_TEMPLATE: Final[str] = """\
Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know.
Don't try to make up an answer.

{context}

Question: {question}

Answer:"""

# Vector search defaults
DEFAULT_VECTOR_INDEX: Final[str] = "moviePlots"
DEFAULT_EMBEDDING_PROPERTY: Final[str] = "plotEmbedding"
DEFAULT_TEXT_PROPERTY: Final[str] = "plot"
DEFAULT_SIMILARITY_K: Final[int] = 6
DEFAULT_EMBEDDING_MODEL: Final[str] = "text-embedding-ada-002"
DEFAULT_OPENAI_MODEL: Final[str] = "gpt-4o"

# Input validation constants
MAX_QUESTION_LENGTH: Final[int] = 2000
QUESTION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[\w\s\?\.,!'\-:;\"()\[\]@#$%&*+=/<>]+$",
    re.UNICODE,
)

# Valid Neo4j URI schemes
VALID_NEO4J_SCHEMES: Final[tuple[str, ...]] = ("bolt://", "neo4j://", "neo4j+s://")

# Valid log levels
VALID_LOG_LEVELS: Final[set[str]] = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


# =============================================================================
# EXCEPTIONS
# =============================================================================


class RAGError(Exception):
    """Base exception for all RAG application errors.

    All custom exceptions inherit from this class, enabling catch-all
    error handling when needed.
    """


class ConfigurationError(RAGError):
    """Raised when application configuration is invalid or missing.

    Examples:
        - Missing required environment variables
        - Invalid Neo4j URI format
        - Invalid model configuration
    """


class RetrievalError(RAGError):
    """Raised when context retrieval fails.

    This may be caused by:
        - Network connectivity issues
        - Database unavailability
        - Invalid queries
    """


class VectorSearchError(RetrievalError):
    """Raised when vector similarity search fails.

    This may be caused by:
        - Vector index not found
        - Embedding generation failures
        - Database unavailability
    """


class GraphTraversalError(RetrievalError):
    """Raised when graph traversal or Cypher queries fail.

    This may be caused by:
        - Invalid Cypher syntax
        - Missing relationships or properties
        - Database schema changes
    """


class SchemaRetrievalError(RetrievalError):
    """Raised when schema retrieval from Neo4j fails.

    This may be caused by:
        - Network connectivity issues
        - Authentication failures
        - Database unavailability
    """


class InputValidationError(RAGError):
    """Raised when user input fails validation.

    This includes:
        - Questions exceeding length limits
        - Questions containing disallowed characters
        - Empty or whitespace-only questions
    """


class GenerationError(RAGError):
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

    This dataclass holds all configuration required by RAG applications.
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
    openai_model: str = DEFAULT_OPENAI_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    vector_index_name: str = DEFAULT_VECTOR_INDEX
    similarity_k: int = DEFAULT_SIMILARITY_K
    log_level: str = "INFO"
    # Additional retrieval-specific configuration
    retrieval_query: str | None = field(default=None)

    def __post_init__(self) -> None:
        """Validate configuration values after initialization.

        Raises:
            ConfigurationError: If any configuration value is invalid.
        """
        # Validate Neo4j URI scheme
        if not self.neo4j_uri.startswith(VALID_NEO4J_SCHEMES):
            msg = (
                f"Invalid Neo4j URI scheme: {self.neo4j_uri}. "
                f"Must start with one of: {', '.join(VALID_NEO4J_SCHEMES)}"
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
        if self.log_level.upper() not in VALID_LOG_LEVELS:
            msg = (
                f"Invalid log level: {self.log_level}. "
                f"Must be one of: {VALID_LOG_LEVELS}"
            )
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
            openai_model=os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
            embedding_model=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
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


# =============================================================================
# LOGGING UTILITIES
# =============================================================================


def configure_logging(config: AppConfig) -> None:
    """Configure logging based on application configuration.

    Args:
        config: The application configuration containing log level.
    """
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


# =============================================================================
# DEBUG UTILITIES
# =============================================================================


def format_documents_debug(
    documents: list[Any],
    *,
    max_content_length: int = 200,
    include_full_content: bool = False,
    include_metadata: bool = True,
) -> str:
    """Format a list of Documents for debug output.

    This utility function converts Document objects into a readable
    JSON-like format suitable for development debugging and logging.

    Args:
        documents: List of Document objects to format.
        max_content_length: Maximum characters of content to show per document.
        include_full_content: If True, show complete content without truncation.
        include_metadata: If True, include the full metadata dictionary.

    Returns:
        A formatted string representation of the documents.
    """
    formatted: list[dict[str, Any]] = []

    for i, doc in enumerate(documents, 1):
        # Handle both Document objects and dicts
        if hasattr(doc, "page_content"):
            content: str = doc.page_content
            metadata = doc.metadata if include_metadata else {}
        elif isinstance(doc, dict):
            content = str(doc)
            metadata = {}
        else:
            content = str(doc)
            metadata = {}

        if not include_full_content and len(content) > max_content_length:
            content = content[:max_content_length] + "..."

        entry: dict[str, Any] = {
            "index": i,
            "content": content,
            "content_length": len(content),
        }

        if include_metadata and metadata:
            entry["metadata"] = metadata

        formatted.append(entry)

    return json.dumps(formatted, indent=2, default=str)
