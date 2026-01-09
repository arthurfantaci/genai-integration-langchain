"""Vector + Graph retriever combining semantic search with graph traversal.

This module demonstrates how to build a production-ready RAG application that
combines Neo4j vector similarity search with graph relationship traversal
for richer context retrieval. The hybrid approach provides semantic matching
via embeddings while enriching results with structured graph data.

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
    - Graph traversal via Cypher pattern comprehensions

Example:
    Run the module directly to see the vector+graph retriever in action::

        $ python -m genai_integration_langchain.vector_graph_retriever

    Or import and use programmatically::

        from vector_graph_retriever import create_app, AppConfig

        config = AppConfig.from_env()
        app = create_app(config)
        result = app.invoke({"question": "Who acts in romantic comedies?"})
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

# Graph-enriched retrieval query using Cypher pattern comprehensions
# This query runs after vector similarity finds matching nodes, enriching
# each result with graph traversal data (relationships, connected nodes)
RETRIEVAL_QUERY: Final[str] = """
MATCH (node)<-[r:RATED]-()
WITH node, score, avg(r.rating) AS userRating
RETURN
    "Title: " + node.title + ", Plot: " + node.plot AS text,
    score,
    {
        title: node.title,
        year: node.year,
        released: node.released,
        genres: [(node)-[:IN_GENRE]->(g) | g.name],
        actors: [(person)-[r:ACTED_IN]->(node) | [person.name, r.role]],
        directors: [(person)-[:DIRECTED]->(node) | person.name],
        revenue: node.revenue,
        budget: node.budget,
        languages: node.languages,
        countries: node.countries,
        runtime: node.runtime,
        imdbRating: node.imdbRating,
        userRating: userRating
    } AS metadata
ORDER BY userRating DESC
"""

# Display formatting constants
MAX_ACTORS_DISPLAY: Final[int] = 3

# Input validation constants
MAX_QUESTION_LENGTH: Final[int] = 2000
QUESTION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[\w\s\?\.,!'\-:;\"()\[\]@#$%&*+=/<>]+$",
    re.UNICODE,
)


# =============================================================================
# EXCEPTIONS
# =============================================================================


class VectorGraphRetrieverError(Exception):
    """Base exception for vector+graph retriever errors.

    All custom exceptions in this module inherit from this class,
    enabling catch-all error handling when needed.
    """


class ConfigurationError(VectorGraphRetrieverError):
    """Raised when application configuration is invalid or missing.

    Examples:
        - Missing required environment variables
        - Invalid Neo4j URI format
        - Invalid model configuration
    """


class VectorSearchError(VectorGraphRetrieverError):
    """Raised when vector similarity search fails.

    This may be caused by:
        - Network connectivity issues
        - Vector index not found
        - Embedding generation failures
        - Database unavailability
    """


class GraphTraversalError(VectorGraphRetrieverError):
    """Raised when graph traversal in the retrieval query fails.

    This may be caused by:
        - Invalid Cypher syntax in retrieval query
        - Missing relationships or properties
        - Database schema changes
    """


class InputValidationError(VectorGraphRetrieverError):
    """Raised when user input fails validation.

    This includes:
        - Questions exceeding length limits
        - Questions containing disallowed characters
        - Empty or whitespace-only questions
    """


class GenerationError(VectorGraphRetrieverError):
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

    This dataclass holds all configuration required by the vector+graph
    retriever. Using frozen=True ensures the configuration cannot be
    accidentally modified after creation, preventing subtle bugs.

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
    """Application state for the vector+graph retriever workflow.

    This TypedDict defines the shape of data flowing through the
    LangGraph workflow. Each key represents a piece of state that
    can be read or updated by workflow nodes.

    Attributes:
        question: The user's input question (validated).
        context: Retrieved documents enriched with graph traversal data.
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
        >>> validated = validate_question("Who acts in romantic movies?")
        >>> print(validated)
        Who acts in romantic movies?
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
    """Create a Neo4j vector store with graph-enriched retrieval.

    This factory function creates a Neo4jVector instance that combines
    vector similarity search with graph traversal. The retrieval_query
    parameter specifies a Cypher query that enriches each vector search
    result with additional data from graph relationships.

    The query uses Cypher pattern comprehensions to traverse:
    - IN_GENRE: Movie genres
    - ACTED_IN: Actors and their roles
    - DIRECTED: Movie directors
    - RATED: User ratings for computing averages

    Args:
        config: The application configuration containing vector settings.
        graph: The Neo4j graph connection to use.

    Returns:
        A configured Neo4jVector instance for similarity search with
        graph enrichment.

    Raises:
        VectorSearchError: If the vector index cannot be accessed.
        GraphTraversalError: If the retrieval query is invalid.
    """
    logger.debug(
        "Creating vector store with index '%s' and graph enrichment",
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
            retrieval_query=RETRIEVAL_QUERY,
        )
    except Exception as e:
        logger.exception("Failed to create vector store with graph enrichment")
        # Determine error type based on message content
        error_msg: str = str(e).lower()
        if "cypher" in error_msg or "syntax" in error_msg:
            msg = f"Graph traversal query failed: {e}"
            raise GraphTraversalError(msg) from e
        msg = f"Vector store creation failed: {e}"
        raise VectorSearchError(msg) from e
    else:
        logger.debug("Vector store with graph enrichment created successfully")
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
    workflow with the vector store injected. The retrieve function
    performs hybrid vector+graph retrieval:
    1. Vector similarity search finds semantically similar movies
    2. Graph traversal enriches each result with relationship data

    Args:
        vector_store: The Neo4j vector store configured with retrieval query.
        similarity_k: Number of similar documents to retrieve.

    Returns:
        A retrieve function that fetches graph-enriched documents.

    Example:
        >>> vector_store = create_vector_store(config, graph)
        >>> retrieve = create_retrieve(vector_store, k=6)
        >>> result = retrieve({"question": "Movies about love"})
    """

    def retrieve(state: State) -> dict[str, list[Document]]:
        """Retrieve documents using vector similarity with graph enrichment.

        This function performs semantic similarity search against the
        Neo4j vector index, then enriches each result with graph
        traversal data including actors, directors, genres, and ratings.

        Args:
            state: Current application state containing the question.

        Returns:
            Dictionary with 'context' key containing enriched documents.

        Raises:
            VectorSearchError: If the similarity search fails.
            GraphTraversalError: If graph enrichment fails.
        """
        logger.info(
            "Retrieving graph-enriched documents for question: %s",
            state["question"][:50],
        )

        try:
            context: list[Document] = vector_store.similarity_search(
                state["question"],
                k=similarity_k,
            )
        except Exception as e:
            logger.exception("Failed to perform vector+graph search")
            error_msg: str = str(e).lower()
            if "cypher" in error_msg or "relationship" in error_msg:
                msg = f"Graph traversal failed: {e}"
                raise GraphTraversalError(msg) from e
            msg = f"Vector search failed: {e}"
            raise VectorSearchError(msg) from e
        else:
            logger.debug(
                "Retrieved %d graph-enriched documents",
                len(context),
            )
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
        """Generate an answer based on the question and graph-enriched context.

        This function formats the prompt with the current state,
        invokes the language model, and extracts the response.
        The context includes rich metadata from graph traversal.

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
    """Create and compile the vector+graph retriever application.

    This factory function assembles all components of the vector+graph
    retriever into a compiled LangGraph application. It handles:
    - Resource creation (graph, model, vector store with retrieval query)
    - Workflow node creation with dependency injection
    - Workflow graph construction and compilation

    Args:
        config: The application configuration.

    Returns:
        A compiled LangGraph application ready for invocation.

    Example:
        >>> config = AppConfig.from_env()
        >>> app = create_app(config)
        >>> result = app.invoke({"question": "Who directed Inception?"})
        >>> print(result["answer"])
    """
    logger.info("Creating vector+graph retriever application")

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
    logger.info("Vector+graph retriever application created successfully")

    return app


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================


def run_query(question: str, config: AppConfig | None = None) -> str:
    """Run a single question through the vector+graph retriever.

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
        GraphTraversalError: If graph enrichment fails.
        GenerationError: If answer generation fails.
        ConfigurationError: If configuration is invalid.

    Example:
        >>> answer = run_query("Who acts in movies about Love and Romance?")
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
    include_metadata: bool = True,
) -> str:
    """Format a list of Documents for debug output.

    This utility function converts Document objects into a readable
    JSON-like format suitable for development debugging and logging.
    For vector+graph retrieval, the metadata includes rich graph data.

    Args:
        documents: List of Document objects to format.
        max_content_length: Maximum characters of content to show per document.
        include_full_content: If True, show complete content without truncation.
        include_metadata: If True, include the full metadata dictionary.

    Returns:
        A formatted string representation of the documents.

    Example:
        >>> docs = vector_store.similarity_search("romantic movies", k=3)
        >>> print(format_documents_debug(docs))
    """
    formatted: list[dict[str, Any]] = []

    for i, doc in enumerate(documents, 1):
        content: str = doc.page_content
        if not include_full_content and len(content) > max_content_length:
            content = content[:max_content_length] + "..."

        entry: dict[str, Any] = {
            "index": i,
            "content": content,
            "content_length": len(doc.page_content),
        }

        if include_metadata:
            entry["metadata"] = doc.metadata

        formatted.append(entry)

    return json.dumps(formatted, indent=2, default=str)


def format_movie_summary(doc: Document) -> str:
    """Format a single movie document as a human-readable summary.

    This utility function extracts key information from graph-enriched
    movie documents and formats them for display.

    Args:
        doc: A Document containing movie data from graph retrieval.

    Returns:
        A formatted multi-line string summary of the movie.

    Example:
        >>> for doc in response["context"]:
        ...     print(format_movie_summary(doc))
    """
    metadata: dict[str, Any] = doc.metadata
    lines: list[str] = []

    # Title and year
    title: str = metadata.get("title", "Unknown")
    year: Any = metadata.get("year", "")
    lines.append(f"{title} ({year})" if year else title)

    # Directors
    directors: list[str] = metadata.get("directors", [])
    if directors:
        lines.append(f"  Directed by: {', '.join(directors)}")

    # Actors (show first few)
    actors: list[list[str]] = metadata.get("actors", [])
    if actors:
        actor_names: list[str] = [a[0] for a in actors[:MAX_ACTORS_DISPLAY]]
        if len(actors) > MAX_ACTORS_DISPLAY:
            actor_names.append(f"and {len(actors) - MAX_ACTORS_DISPLAY} more")
        lines.append(f"  Starring: {', '.join(actor_names)}")

    # Genres
    genres: list[str] = metadata.get("genres", [])
    if genres:
        lines.append(f"  Genres: {', '.join(genres)}")

    # Ratings
    imdb: Any = metadata.get("imdbRating")
    user: Any = metadata.get("userRating")
    if imdb or user:
        ratings: list[str] = []
        if imdb:
            ratings.append(f"IMDB: {imdb}")
        if user:
            ratings.append(f"User: {user:.1f}")
        lines.append(f"  Ratings: {', '.join(ratings)}")

    return "\n".join(lines)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================


def main() -> None:
    """Run the vector+graph retriever demonstration.

    This function serves as the main entry point when running the module
    directly. It configures logging, creates the application, and runs
    a sample query that demonstrates the hybrid vector+graph approach.
    """
    # Configure logging based on environment
    config: AppConfig = get_config()
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    logger.info("Starting vector+graph retriever demonstration")

    try:
        # Create and run application
        app: CompiledStateGraph = create_app(config)

        # Run sample query
        question: str = "Who acts in movies about Love and Romance?"
        validated_question: str = validate_question(question)

        logger.info("Running query: %s", validated_question)
        response: dict[str, Any] = app.invoke({"question": validated_question})

        print("\n" + "=" * 70)
        print("QUESTION:", validated_question)
        print("=" * 70)
        print("\nANSWER:", response["answer"])
        print("\n" + "=" * 70)
        print("RETRIEVED MOVIES (with graph-enriched metadata):")
        print("=" * 70)

        for doc in response["context"]:
            print(f"\n{format_movie_summary(doc)}")

        print("\n" + "=" * 70)

        # Debug output - formatted context for development
        logger.debug(
            "Retrieved context:\n%s",
            format_documents_debug(response["context"]),
        )

    except VectorGraphRetrieverError:
        logger.exception("Vector+graph retriever error occurred")
        raise SystemExit(1) from None

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        raise SystemExit(0) from None


if __name__ == "__main__":
    main()
