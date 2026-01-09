"""Cypher retriever using LangGraph for Neo4j-based RAG.

This module demonstrates LLM-generated Cypher queries within a LangGraph
workflow. The LLM converts natural language questions into Cypher queries
that are executed against the Neo4j database.

Example:
    Run the module directly::

        $ python -m cypher_retriever

    Or use programmatically::

        from cypher_retriever import run_query

        answer = run_query("What movies has Tom Hanks acted in?")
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
from rag_retrievers import CypherRetriever

# Re-export for backward compatibility
__all__ = [
    "AppConfig",
    "CypherRetriever",
    "create_app",
    "run_query",
    "run_query_with_context",
]


def main() -> None:
    """Run the Cypher retriever demonstration."""
    config = get_config()
    configure_logging(config)

    try:
        question = "What movies has Tom Hanks acted in?"
        validated_question = validate_question(question)

        app = create_app(config, retriever_type="cypher")
        response = app.invoke({"question": validated_question})

        print("\n" + "=" * 60)
        print("QUESTION:", validated_question)
        print("=" * 60)
        print("ANSWER:", response["answer"])
        print("=" * 60)
        print("CONTEXT:", response["context"])
        print("=" * 60 + "\n")

    except RAGError:
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        raise SystemExit(0) from None


if __name__ == "__main__":
    main()
