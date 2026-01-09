"""Cypher QA chain exercise for natural language to Cypher query generation.

This module demonstrates how to create a question-answering chain that
converts natural language questions into Cypher queries for Neo4j.
"""

import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts.prompt import PromptTemplate
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph

# Cypher template with examples
cypher_template = """Task: Generate Cypher statement to query a graph database.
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

cypher_prompt = PromptTemplate(
    input_variables=["schema", "question"], template=cypher_template
)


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
    """Run the Cypher QA chain demonstration."""
    load_dotenv()

    # Initialize the LLM
    model = init_chat_model("gpt-4o", model_provider="openai", temperature=0.0)

    # Initialize the Cypher LLM
    cypher_model = init_chat_model("gpt-4o", model_provider="openai", temperature=0.0)

    # Connect to Neo4j
    graph = get_graph()

    # Create the Cypher QA chain
    cypher_qa = GraphCypherQAChain.from_llm(
        graph=graph,
        llm=model,
        cypher_llm=cypher_model,
        cypher_prompt=cypher_prompt,
        allow_dangerous_requests=True,
        verbose=True,
    )

    # Invoke the chain
    question = "How many movies are in the Sci-Fi genre?"
    response = cypher_qa.invoke({"query": question})
    print(response["result"])

    # Placeholder to use variables (remove when implementing)
    _ = model
    _ = graph


if __name__ == "__main__":
    main()
