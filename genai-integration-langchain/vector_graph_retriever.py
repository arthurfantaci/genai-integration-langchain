"""Vector + Graph retriever combining semantic search with graph traversal.

This module demonstrates hybrid retrieval that combines Neo4j vector
similarity search with graph relationship traversal for richer context.
The approach provides semantic matching via embeddings while enriching
results with structured graph data.

Example:
    Run the module directly::

        $ python -m vector_graph_retriever

    Or use programmatically::

        from vector_graph_retriever import run_query

        answer = run_query("Who acts in romantic comedies?")
"""

from __future__ import annotations

from rag_application import create_app, run_query, run_query_with_context
from rag_base import (
    AppConfig,
    RAGError,
    configure_logging,
    get_config,
    validate_question,
)
from rag_retrievers import VectorGraphRetriever, format_movie_summary

# Re-export for backward compatibility
__all__ = [
    "AppConfig",
    "VectorGraphRetriever",
    "create_app",
    "format_movie_summary",
    "run_query",
    "run_query_with_context",
]


def main() -> None:
    """Run the vector+graph retriever demonstration."""
    config = get_config()
    configure_logging(config)

    try:
        question = "Who acts in movies about Love and Romance?"
        validated_question = validate_question(question)

        app = create_app(config, retriever_type="vector_graph")
        response = app.invoke({"question": validated_question})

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

    except RAGError:
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        raise SystemExit(0) from None


if __name__ == "__main__":
    main()
