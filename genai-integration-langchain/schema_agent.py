"""Schema-aware agent using Neo4j graph schema for context.

This module demonstrates using Neo4j's graph schema information to inform
responses. It retrieves the database schema visualization to answer
questions about the data model structure.

Example:
    Run the module directly::

        $ python -m schema_agent

    Or use programmatically::

        from schema_agent import run_query

        answer = run_query("What types of nodes exist in the database?")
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
from rag_retrievers import SchemaRetriever

# Re-export for backward compatibility
__all__ = [
    "AppConfig",
    "SchemaRetriever",
    "create_app",
    "run_query",
    "run_query_with_context",
]


def main() -> None:
    """Run the schema agent demonstration."""
    config = get_config()
    configure_logging(config)

    try:
        question = "How is the graph structured?"
        validated_question = validate_question(question)

        app = create_app(config, retriever_type="schema")
        response = app.invoke({"question": validated_question})

        print("\n" + "=" * 60)
        print("QUESTION:", validated_question)
        print("=" * 60)
        print("ANSWER:", response["answer"])
        print("=" * 60 + "\n")

    except RAGError:
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        raise SystemExit(0) from None


if __name__ == "__main__":
    main()
