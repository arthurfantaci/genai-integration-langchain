"""Retrieval strategies for RAG applications.

This module implements the Strategy pattern for different retrieval approaches:
- VectorRetriever: Pure vector similarity search
- VectorGraphRetriever: Vector search + graph enrichment via Cypher
- SchemaRetriever: Graph schema introspection
- CypherRetriever: LLM-generated Cypher queries

Each retriever conforms to the Retriever protocol, enabling interchangeable
use in the RAG application framework.

Example:
    >>> from rag_base import AppConfig, create_graph
    >>> from rag_retrievers import VectorRetriever
    >>>
    >>> config = AppConfig.from_env()
    >>> graph = create_graph(config)
    >>> retriever = VectorRetriever(config, graph)
    >>> context = retriever.retrieve("Movies about space")
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from typing import TYPE_CHECKING, Any, Final

from langchain_core.documents import Document  # noqa: TC002 - needed at runtime
from langchain_core.prompts import PromptTemplate
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph, Neo4jVector
from langchain_openai import OpenAIEmbeddings
from rag_base import (
    DEFAULT_EMBEDDING_PROPERTY,
    DEFAULT_TEXT_PROPERTY,
    AppConfig,
    GraphTraversalError,
    SchemaRetrievalError,
    VectorSearchError,
)

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel


# =============================================================================
# LOGGING
# =============================================================================

logger: logging.Logger = logging.getLogger(__name__)


# =============================================================================
# RETRIEVAL QUERY FOR GRAPH ENRICHMENT
# =============================================================================

# Graph-enriched retrieval query using Cypher pattern comprehensions
# This query runs after vector similarity finds matching nodes, enriching
# each result with graph traversal data (relationships, connected nodes)
DEFAULT_GRAPH_ENRICHMENT_QUERY: Final[str] = """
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

# Cypher template for LLM-generated queries
DEFAULT_CYPHER_TEMPLATE: Final[str] = """\
Task: Generate Cypher statement to query a graph database.
Instructions:
Use only the provided relationship types and properties in the schema.
Do not use any other relationship types or properties that are not provided.
For movie titles that begin with "The", move "the" to the end,
for example "The 39 Steps" becomes "39 Steps, The".

Schema:
{schema}
Examples:
1. Question: Get user ratings?
   Cypher: MATCH (u:User)-[r:RATED]->(m:Movie) WHERE u.name = "User name"
   RETURN r.rating AS userRating
2. Question: Get average rating for a movie?
   Cypher: MATCH (m:Movie)<-[r:RATED]-(u:User) WHERE m.title = 'Movie Title'
   RETURN avg(r.rating) AS userRating
3. Question: Get movies for a genre?
   Cypher: MATCH (m:Movie)-[:IN_GENRE]->(g:Genre)
   WHERE g.name = 'Genre Name'
   RETURN m.title AS movieTitle
4. Question: Get highest rated movie in a Genre?
   Cypher: MATCH (u:User)-[r:RATED]->(m:Movie)-[:IN_GENRE]->(g:Genre)
   WHERE g.name = 'Horror'
   RETURN m.title AS movieTitle, max(r.rating) AS highestRating
   ORDER BY highestRating DESC
   LIMIT 1

Note: Do not include any explanations or apologies in your responses.
Do not respond to any questions that might ask anything else than
for you to construct a Cypher statement.
Do not include any text except the generated Cypher statement.

The question is:
{question}"""


# =============================================================================
# RETRIEVER PROTOCOL
# =============================================================================


class BaseRetriever(ABC):
    """Abstract base class for retrieval strategies.

    All retriever implementations must inherit from this class and
    implement the retrieve() method. This enables the Strategy pattern
    for interchangeable retrieval approaches.

    Attributes:
        config: Application configuration.
        graph: Neo4j graph connection.
    """

    def __init__(self, config: AppConfig, graph: Neo4jGraph) -> None:
        """Initialize the retriever with configuration and graph connection.

        Args:
            config: Application configuration.
            graph: Neo4j graph connection.
        """
        self.config = config
        self.graph = graph

    @abstractmethod
    def retrieve(self, question: str) -> list[Any] | dict[str, Any]:
        """Retrieve context for the given question.

        Args:
            question: The user's question.

        Returns:
            Retrieved context (format varies by implementation).
            May return list[Document], list[dict], or dict depending on
            the retriever type.

        Raises:
            RetrievalError: If retrieval fails.
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the retriever's name for logging and display."""


# =============================================================================
# VECTOR RETRIEVER
# =============================================================================


class VectorRetriever(BaseRetriever):
    """Retriever using pure vector similarity search.

    This retriever performs semantic similarity search against a Neo4j
    vector index to find documents relevant to the question.

    Attributes:
        vector_store: The Neo4j vector store for similarity search.
    """

    def __init__(self, config: AppConfig, graph: Neo4jGraph) -> None:
        """Initialize the vector retriever.

        Args:
            config: Application configuration with vector settings.
            graph: Neo4j graph connection.

        Raises:
            VectorSearchError: If the vector store cannot be created.
        """
        super().__init__(config, graph)
        self.vector_store = self._create_vector_store()

    def _create_vector_store(self) -> Neo4jVector:
        """Create the Neo4j vector store.

        Returns:
            Configured Neo4jVector instance.

        Raises:
            VectorSearchError: If vector store creation fails.
        """
        logger.debug(
            "Creating vector store with index '%s'",
            self.config.vector_index_name,
        )

        try:
            embedding_model = OpenAIEmbeddings(model=self.config.embedding_model)
            vector_store = Neo4jVector.from_existing_index(
                embedding_model,
                graph=self.graph,
                index_name=self.config.vector_index_name,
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

    def retrieve(self, question: str) -> list[Document]:
        """Retrieve documents using vector similarity search.

        Args:
            question: The user's question.

        Returns:
            List of Document objects with similar content.

        Raises:
            VectorSearchError: If the similarity search fails.
        """
        logger.info("Retrieving similar documents for question: %s", question[:50])

        try:
            context = self.vector_store.similarity_search(
                question,
                k=self.config.similarity_k,
            )
        except Exception as e:
            logger.exception("Failed to perform vector similarity search")
            msg = f"Vector search failed: {e}"
            raise VectorSearchError(msg) from e
        else:
            logger.debug("Retrieved %d documents", len(context))
            return context

    @property
    def name(self) -> str:
        """Return the retriever's name."""
        return "VectorRetriever"


# =============================================================================
# VECTOR + GRAPH RETRIEVER
# =============================================================================


class VectorGraphRetriever(BaseRetriever):
    """Retriever combining vector similarity with graph enrichment.

    This retriever performs semantic similarity search, then enriches
    each result with additional data from graph relationships using
    a Cypher retrieval query.

    The retrieval query uses Cypher pattern comprehensions to traverse:
    - IN_GENRE: Movie genres
    - ACTED_IN: Actors and their roles
    - DIRECTED: Movie directors
    - RATED: User ratings for computing averages
    """

    def __init__(
        self,
        config: AppConfig,
        graph: Neo4jGraph,
        retrieval_query: str | None = None,
    ) -> None:
        """Initialize the vector+graph retriever.

        Args:
            config: Application configuration with vector settings.
            graph: Neo4j graph connection.
            retrieval_query: Custom Cypher query for graph enrichment.
                If not provided, uses the default movie enrichment query.

        Raises:
            VectorSearchError: If the vector store cannot be created.
        """
        super().__init__(config, graph)
        self.retrieval_query = (
            retrieval_query or config.retrieval_query or DEFAULT_GRAPH_ENRICHMENT_QUERY
        )
        self.vector_store = self._create_vector_store()

    def _create_vector_store(self) -> Neo4jVector:
        """Create the Neo4j vector store with graph enrichment.

        Returns:
            Configured Neo4jVector instance with retrieval query.

        Raises:
            VectorSearchError: If vector store creation fails.
            GraphTraversalError: If the retrieval query is invalid.
        """
        logger.debug(
            "Creating vector store with index '%s' and graph enrichment",
            self.config.vector_index_name,
        )

        try:
            embedding_model = OpenAIEmbeddings(model=self.config.embedding_model)
            vector_store = Neo4jVector.from_existing_index(
                embedding_model,
                graph=self.graph,
                index_name=self.config.vector_index_name,
                embedding_node_property=DEFAULT_EMBEDDING_PROPERTY,
                text_node_property=DEFAULT_TEXT_PROPERTY,
                retrieval_query=self.retrieval_query,
            )
        except Exception as e:
            logger.exception("Failed to create vector store with graph enrichment")
            error_msg = str(e).lower()
            if "cypher" in error_msg or "syntax" in error_msg:
                msg = f"Graph traversal query failed: {e}"
                raise GraphTraversalError(msg) from e
            msg = f"Vector store creation failed: {e}"
            raise VectorSearchError(msg) from e
        else:
            logger.debug("Vector store with graph enrichment created successfully")
            return vector_store

    def retrieve(self, question: str) -> list[Document]:
        """Retrieve documents with graph-enriched metadata.

        Args:
            question: The user's question.

        Returns:
            List of Document objects enriched with graph data.

        Raises:
            VectorSearchError: If the similarity search fails.
            GraphTraversalError: If graph enrichment fails.
        """
        logger.info(
            "Retrieving graph-enriched documents for question: %s",
            question[:50],
        )

        try:
            context = self.vector_store.similarity_search(
                question,
                k=self.config.similarity_k,
            )
        except Exception as e:
            logger.exception("Failed to perform vector+graph search")
            error_msg = str(e).lower()
            if "cypher" in error_msg or "relationship" in error_msg:
                msg = f"Graph traversal failed: {e}"
                raise GraphTraversalError(msg) from e
            msg = f"Vector search failed: {e}"
            raise VectorSearchError(msg) from e
        else:
            logger.debug("Retrieved %d graph-enriched documents", len(context))
            return context

    @property
    def name(self) -> str:
        """Return the retriever's name."""
        return "VectorGraphRetriever"


# =============================================================================
# SCHEMA RETRIEVER
# =============================================================================


class SchemaRetriever(BaseRetriever):
    """Retriever using graph schema introspection.

    This retriever queries the Neo4j database for schema visualization
    data, which includes node labels, relationship types, and their
    connections. Useful for answering questions about the data model.
    """

    def retrieve(self, question: str) -> list[dict[str, Any]]:
        """Retrieve schema context from Neo4j.

        Args:
            question: The user's question (used for logging).

        Returns:
            List of dictionaries containing schema data.

        Raises:
            SchemaRetrievalError: If the database query fails.
        """
        logger.info("Retrieving schema context for question: %s", question[:50])

        try:
            context = self.graph.query("CALL db.schema.visualization()")
        except Exception as e:
            logger.exception("Failed to retrieve schema from Neo4j")
            msg = f"Schema retrieval failed: {e}"
            raise SchemaRetrievalError(msg) from e
        else:
            logger.debug("Retrieved %d schema elements", len(context))
            return context

    @property
    def name(self) -> str:
        """Return the retriever's name."""
        return "SchemaRetriever"


# =============================================================================
# CYPHER RETRIEVER
# =============================================================================


class CypherRetriever(BaseRetriever):
    """Retriever using LLM-generated Cypher queries.

    This retriever uses a GraphCypherQAChain to convert natural language
    questions into Cypher queries, execute them against Neo4j, and
    return the results.

    Note:
        This retriever requires a language model for Cypher generation.
    """

    def __init__(
        self,
        config: AppConfig,
        graph: Neo4jGraph,
        model: BaseChatModel,
        cypher_template: str | None = None,
    ) -> None:
        """Initialize the Cypher retriever.

        Args:
            config: Application configuration.
            graph: Neo4j graph connection.
            model: Language model for Cypher generation.
            cypher_template: Custom prompt template for Cypher generation.
                If not provided, uses the default template.
        """
        super().__init__(config, graph)
        self.model = model
        self.cypher_template = cypher_template or DEFAULT_CYPHER_TEMPLATE
        self.cypher_qa = self._create_cypher_qa()

    def _create_cypher_qa(self) -> GraphCypherQAChain:
        """Create the GraphCypherQAChain.

        Returns:
            Configured GraphCypherQAChain instance.
        """
        logger.debug("Creating GraphCypherQAChain")

        cypher_prompt = PromptTemplate(
            input_variables=["schema", "question"],
            template=self.cypher_template,
        )

        return GraphCypherQAChain.from_llm(
            graph=self.graph,
            llm=self.model,
            cypher_llm=self.model,
            cypher_prompt=cypher_prompt,
            allow_dangerous_requests=True,
            return_direct=True,
        )

    def retrieve(self, question: str) -> dict[str, Any]:
        """Retrieve context using LLM-generated Cypher.

        Args:
            question: The user's question.

        Returns:
            Dictionary containing query results.

        Raises:
            GraphTraversalError: If Cypher execution fails.
        """
        logger.info("Generating Cypher for question: %s", question[:50])

        try:
            context = self.cypher_qa.invoke({"query": question})
        except Exception as e:
            logger.exception("Failed to execute Cypher query")
            msg = f"Cypher query failed: {e}"
            raise GraphTraversalError(msg) from e
        else:
            logger.debug("Cypher query executed successfully")
            return context

    @property
    def name(self) -> str:
        """Return the retriever's name."""
        return "CypherRetriever"


# =============================================================================
# RETRIEVER FACTORY
# =============================================================================


def create_retriever(
    retriever_type: str,
    config: AppConfig,
    graph: Neo4jGraph,
    model: BaseChatModel | None = None,
    **kwargs: Any,  # noqa: ANN401
) -> BaseRetriever:
    """Factory function to create retrievers by type.

    This factory enables creating retrievers by name, useful for
    configuration-driven retriever selection.

    Args:
        retriever_type: Type of retriever ("vector", "vector_graph",
            "schema", or "cypher").
        config: Application configuration.
        graph: Neo4j graph connection.
        model: Language model (required for "cypher" type).
        **kwargs: Additional arguments passed to the retriever constructor.

    Returns:
        A configured retriever instance.

    Raises:
        ValueError: If retriever_type is unknown.
        ValueError: If model is required but not provided.

    Example:
        >>> retriever = create_retriever("vector", config, graph)
    """
    retriever_classes: dict[str, type[BaseRetriever]] = {
        "vector": VectorRetriever,
        "vector_graph": VectorGraphRetriever,
        "schema": SchemaRetriever,
        "cypher": CypherRetriever,
    }

    if retriever_type not in retriever_classes:
        valid_types = ", ".join(retriever_classes.keys())
        msg = f"Unknown retriever type: {retriever_type}. Valid types: {valid_types}"
        raise ValueError(msg)

    # CypherRetriever requires a model and has different signature
    if retriever_type == "cypher":
        if model is None:
            msg = "CypherRetriever requires a language model"
            raise ValueError(msg)
        return CypherRetriever(config, graph, model, **kwargs)

    retriever_class = retriever_classes[retriever_type]
    return retriever_class(config, graph, **kwargs)


# =============================================================================
# DISPLAY UTILITIES
# =============================================================================


def format_movie_summary(doc: Document, max_actors: int = 3) -> str:
    """Format a single movie document as a human-readable summary.

    This utility function extracts key information from graph-enriched
    movie documents and formats them for display.

    Args:
        doc: A Document containing movie data from graph retrieval.
        max_actors: Maximum number of actors to display.

    Returns:
        A formatted multi-line string summary of the movie.
    """
    metadata: dict[str, Any] = doc.metadata
    lines: list[str] = []

    # Title and year
    title: str = metadata.get("title", "Unknown")
    year = metadata.get("year", "")
    lines.append(f"{title} ({year})" if year else title)

    # Directors
    directors = metadata.get("directors", [])
    if directors:
        lines.append(f"  Directed by: {', '.join(directors)}")

    # Actors (show first few)
    actors = metadata.get("actors", [])
    if actors:
        actor_names = [a[0] for a in actors[:max_actors]]
        if len(actors) > max_actors:
            actor_names.append(f"and {len(actors) - max_actors} more")
        lines.append(f"  Starring: {', '.join(actor_names)}")

    # Genres
    genres = metadata.get("genres", [])
    if genres:
        lines.append(f"  Genres: {', '.join(genres)}")

    # Ratings
    imdb = metadata.get("imdbRating")
    user = metadata.get("userRating")
    if imdb or user:
        ratings: list[str] = []
        if imdb:
            ratings.append(f"IMDB: {imdb}")
        if user:
            ratings.append(f"User: {user:.1f}")
        lines.append(f"  Ratings: {', '.join(ratings)}")

    return "\n".join(lines)
