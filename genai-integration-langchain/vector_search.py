"""Vector search exercise for semantic similarity search in Neo4j.

This module demonstrates how to use Neo4j's vector indexes for semantic
similarity search on movie plot embeddings, without the full RAG workflow.

Example:
    Run the module directly::

        $ python -m vector_search

    Or use programmatically::

        from vector_search import search_similar_plots

        results = search_similar_plots("Toys come alive", k=5)
"""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document  # noqa: TC002 - needed at runtime
from langchain_neo4j import Neo4jVector
from langchain_openai import OpenAIEmbeddings
from rag_base import (
    DEFAULT_EMBEDDING_PROPERTY,
    DEFAULT_TEXT_PROPERTY,
    AppConfig,
    create_graph,
    get_config,
)

__all__ = [
    "AppConfig",
    "create_vector_store",
    "search_similar_plots",
]


def create_vector_store(config: AppConfig | None = None) -> Neo4jVector:
    """Create a Neo4jVector store connected to the moviePlots index.

    Args:
        config: Optional configuration. Defaults to environment.

    Returns:
        Configured Neo4jVector instance.
    """
    effective_config = config if config is not None else get_config()
    graph = create_graph(effective_config)
    embedding_model = OpenAIEmbeddings(model=effective_config.embedding_model)

    return Neo4jVector.from_existing_index(
        embedding=embedding_model,
        graph=graph,
        index_name=effective_config.vector_index_name,
        embedding_node_property=DEFAULT_EMBEDDING_PROPERTY,
        text_node_property=DEFAULT_TEXT_PROPERTY,
    )


def search_similar_plots(
    query: str,
    k: int = 3,
    config: AppConfig | None = None,
    filter_dict: dict[str, Any] | None = None,
) -> list[Document]:
    """Search for movies with similar plots.

    Args:
        query: The plot description to search for.
        k: Number of results to return.
        config: Optional configuration. Defaults to environment.
        filter_dict: Optional metadata filter (e.g., {"revenue": {"$gte": 200000000}}).

    Returns:
        List of Document objects with matching plots.
    """
    vector_store = create_vector_store(config)

    if filter_dict:
        return vector_store.similarity_search(query, k=k, filter=filter_dict)
    return vector_store.similarity_search(query, k=k)


def main() -> None:
    """Run the vector search demonstration."""
    config = get_config()
    vector_store = create_vector_store(config)

    # Search for movies about toys coming alive with high revenue
    plot = "Toys come alive"
    results = vector_store.similarity_search(
        plot,
        k=3,
        filter={"revenue": {"$gte": 200000000}},
    )

    print("\n" + "=" * 60)
    print(f"QUERY: '{plot}' (revenue >= $200M)")
    print("=" * 60)
    for doc in results:
        print(f"\nTitle: {doc.metadata['title']}")
        print(f"Plot: {doc.page_content}")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
