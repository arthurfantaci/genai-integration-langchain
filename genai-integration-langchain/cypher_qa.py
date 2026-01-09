"""Cypher QA chain for natural language to Cypher query generation.

This module demonstrates using GraphCypherQAChain directly (without LangGraph)
to convert natural language questions into Cypher queries. This is a simpler
approach compared to the full LangGraph workflow in cypher_retriever.py.

Example:
    Run the module directly::

        $ python -m cypher_qa

    Or use programmatically::

        from cypher_qa import create_cypher_chain, run_cypher_query

        answer = run_cypher_query("How many movies are in the Sci-Fi genre?")
"""

from __future__ import annotations

from typing import Any

from langchain_core.prompts import PromptTemplate
from langchain_neo4j import GraphCypherQAChain
from rag_base import (
    AppConfig,
    RAGError,
    configure_logging,
    create_graph,
    create_model,
    get_config,
)
from rag_retrievers import DEFAULT_CYPHER_TEMPLATE

__all__ = [
    "DEFAULT_CYPHER_TEMPLATE",
    "AppConfig",
    "create_cypher_chain",
    "run_cypher_query",
]


def create_cypher_chain(
    config: AppConfig,
    cypher_template: str | None = None,
    verbose: bool = True,
) -> GraphCypherQAChain:
    """Create a GraphCypherQAChain for natural language to Cypher.

    Args:
        config: Application configuration.
        cypher_template: Custom Cypher generation prompt template.
        verbose: Whether to print intermediate steps.

    Returns:
        Configured GraphCypherQAChain instance.
    """
    graph = create_graph(config)
    model = create_model(config)

    cypher_prompt = PromptTemplate(
        input_variables=["schema", "question"],
        template=cypher_template or DEFAULT_CYPHER_TEMPLATE,
    )

    return GraphCypherQAChain.from_llm(
        graph=graph,
        llm=model,
        cypher_llm=model,
        cypher_prompt=cypher_prompt,
        allow_dangerous_requests=True,
        verbose=verbose,
    )


def run_cypher_query(
    question: str,
    config: AppConfig | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run a question through the Cypher QA chain.

    Args:
        question: The question to ask.
        config: Optional configuration. Defaults to environment.
        verbose: Whether to print intermediate steps.

    Returns:
        Dictionary with 'query' and 'result' keys.
    """
    effective_config = config if config is not None else get_config()
    chain = create_cypher_chain(effective_config, verbose=verbose)
    return chain.invoke({"query": question})


def main() -> None:
    """Run the Cypher QA demonstration."""
    config = get_config()
    configure_logging(config)

    try:
        question = "How many movies are in the Sci-Fi genre?"
        chain = create_cypher_chain(config, verbose=True)
        response = chain.invoke({"query": question})

        print("\n" + "=" * 60)
        print("QUESTION:", question)
        print("=" * 60)
        print("RESULT:", response["result"])
        print("=" * 60 + "\n")

    except RAGError:
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        raise SystemExit(0) from None


if __name__ == "__main__":
    main()
