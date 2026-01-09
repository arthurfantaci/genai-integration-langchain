"""Vector retriever exercise using Neo4j vector indexes for semantic search.

This module demonstrates semantic similarity search using Neo4j's vector
indexes. It uses the consolidated RAG framework for a clean implementation.

Example:
    Run the module directly::

        $ python -m vector_retriever

    Or use programmatically::

        from vector_retriever import run_query

        answer = run_query("Movies about toys coming alive")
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
from rag_retrievers import VectorRetriever

# Re-export for backward compatibility
__all__ = [
    "AppConfig",
    "VectorRetriever",
    "create_app",
    "run_query",
    "run_query_with_context",
]


def main() -> None:
    """Run the vector retriever demonstration."""
    config = get_config()
    configure_logging(config)

    try:
        question = "What is the movie with the pig who wants to be a sheep dog?"
        validated_question = validate_question(question)

        app = create_app(config, retriever_type="vector")
        response = app.invoke({"question": validated_question})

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

    except RAGError:
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        raise SystemExit(0) from None


if __name__ == "__main__":
    main()
