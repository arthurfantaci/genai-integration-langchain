"""Vector search exercise for semantic similarity search in Neo4j.

This module demonstrates how to set up and use Neo4j's vector indexes
for semantic similarity search on movie plot embeddings.
"""

import os

from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph, Neo4jVector
from langchain_openai import OpenAIEmbeddings


def get_required_env(name: str) -> str:
    """Get a required environment variable, raising if not set.

    Args:
        name: The name of the environment variable.

    Returns:
        The value of the environment variable.

    Raises:
        ValueError: If the environment variable is not set.
    """
    value = os.getenv(name)
    if value is None:
        msg = f"Required environment variable {name} is not set"
        raise ValueError(msg)
    return value


def get_graph() -> Neo4jGraph:
    """Create and return a Neo4j graph connection.

    Returns:
        A configured Neo4jGraph instance connected to the database.
    """
    load_dotenv()
    return Neo4jGraph(
        url=get_required_env("NEO4J_URI"),
        username=get_required_env("NEO4J_USERNAME"),
        password=get_required_env("NEO4J_PASSWORD"),
        database=get_required_env("NEO4J_DATABASE"),
    )


def main() -> None:
    """Run the vector search demonstration."""
    # Connect to Neo4j
    graph = get_graph()

    # Initialize OpenAIEmbeddings and create the embedding model
    embedding_model = OpenAIEmbeddings(model="text-embedding-ada-002")

    # Create Neo4jVector from existing "moviePlots" vector index
    plot_vector = Neo4jVector.from_existing_index(
        embedding=embedding_model,
        graph=graph,
        index_name="moviePlots",
        embedding_node_property="plotEmbedding",
        text_node_property="plot",
    )

    # Perform similarity search for similar movie plots
    plot = "Toys come alive"
    result = plot_vector.similarity_search(
        plot, k=3, filter={"revenue": {"$gte": 200000000}}
    )

    # Parse the documents
    for doc in result:
        print(f"Title: {doc.metadata['title']}")
        print(f"Plot: {doc.page_content}\n")


if __name__ == "__main__":
    main()
