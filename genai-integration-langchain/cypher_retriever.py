"""Cypher retriever exercise using LangGraph for Neo4j-based RAG.

This module demonstrates how to build a RAG application that retrieves
context from Neo4j using Cypher queries within a LangGraph workflow.
"""

import os
from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable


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


# Prompt template for question answering
PROMPT_TEMPLATE = """\
Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know.
Don't try to make up an answer.

{context}

Question: {question}

Answer:"""


class State(TypedDict):
    """Application state for the Cypher retriever workflow.

    Attributes:
        question: The user's input question.
        context: Retrieved context from Neo4j as a list of dictionaries.
        answer: The generated answer from the LLM.
    """

    question: str
    context: list[dict]
    answer: str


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


def create_model() -> BaseChatModel:
    """Initialize and return the language model.

    Returns:
        A configured chat model instance.
    """
    load_dotenv()
    return init_chat_model("gpt-4o", model_provider="openai")


def create_retrieve(
    cypher_qa: GraphCypherQAChain,
) -> "Callable[[State], dict[str, Any]]":
    """Create a retrieve function with the Cypher QA chain bound.

    Args:
        cypher_qa: The GraphCypherQAChain instance to use for queries.

    Returns:
        A function that retrieves context for a given state.
    """

    def retrieve(state: State) -> dict[str, Any]:
        """Retrieve context from Neo4j for the given question.

        Args:
            state: Current application state with the question.

        Returns:
            Dictionary with context key containing query results.
        """
        context: dict[str, Any] = cypher_qa.invoke({"query": state["question"]})
        return {"context": context}

    return retrieve


def generate(
    state: State, model: BaseChatModel, prompt: PromptTemplate
) -> dict[str, str]:
    """Generate an answer based on the question and context.

    Args:
        state: Current application state with question and context.
        model: The language model to use for generation.
        prompt: The prompt template for formatting the query.

    Returns:
        Dictionary with the generated answer.
    """
    messages = prompt.invoke(
        {"question": state["question"], "context": state["context"]}
    )
    response = model.invoke(messages)
    answer: str = str(response.content)
    return {"answer": answer}


def main() -> None:
    """Run the Cypher retriever demonstration."""
    model: BaseChatModel = create_model()
    prompt: PromptTemplate = PromptTemplate.from_template(PROMPT_TEMPLATE)
    graph: Neo4jGraph = get_graph()

    # Create the Cypher QA chain
    cypher_qa: GraphCypherQAChain = GraphCypherQAChain.from_llm(
        graph=graph,
        llm=model,
        allow_dangerous_requests=True,
        return_direct=True,
    )

    # Create workflow node functions with dependencies bound
    retrieve: Callable[[State], dict[str, Any]] = create_retrieve(cypher_qa)

    def generate_with_deps(state: State) -> dict[str, str]:
        return generate(state, model, prompt)

    # Define application steps
    workflow: StateGraph = StateGraph(State).add_sequence(
        [retrieve, generate_with_deps]
    )
    workflow.add_edge(START, "retrieve")
    app = workflow.compile()

    # Run the application
    question: str = "What movies has Tom Hanks acted in?"
    response: dict[str, Any] = app.invoke({"question": question})
    print("Answer:", response["answer"])
    print("Context:", response["context"])


if __name__ == "__main__":
    main()
