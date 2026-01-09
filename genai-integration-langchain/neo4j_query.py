"""Neo4j query exercise for basic graph database operations.

This module demonstrates how to connect to Neo4j and execute
basic Cypher queries using the LangChain Neo4j integration.

Example:
    Run the module directly::

        $ python -m neo4j_query

    Or use programmatically::

        from neo4j_query import run_query

        result = run_query("MATCH (m:Movie) RETURN m.title LIMIT 5")
"""

from __future__ import annotations

from typing import Any

from rag_base import AppConfig, create_graph, get_config

__all__ = [
    "AppConfig",
    "create_graph",
    "run_query",
]


def run_query(
    cypher: str,
    config: AppConfig | None = None,
) -> list[dict[str, Any]]:
    """Run a Cypher query against Neo4j.

    Args:
        cypher: The Cypher query to execute.
        config: Optional configuration. Defaults to environment.

    Returns:
        List of result dictionaries.
    """
    effective_config = config if config is not None else get_config()
    graph = create_graph(effective_config)
    return graph.query(cypher)


def main() -> None:
    """Run a basic Neo4j query demonstration."""
    config = get_config()
    graph = create_graph(config)

    result = graph.query("""
    MATCH (m:Movie {title: "Mission: Impossible"})<-[a:ACTED_IN]-(p:Person)
    RETURN p.name AS actor, a.role AS role
    """)

    print("\n" + "=" * 60)
    print("QUERY: Actors in Mission: Impossible")
    print("=" * 60)
    for row in result:
        print(f"  {row['actor']} as {row['role']}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
