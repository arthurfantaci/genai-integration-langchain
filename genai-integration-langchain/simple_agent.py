"""Simple LangGraph agent exercise demonstrating basic RAG workflow.

This module shows how to build a simple retrieval-augmented generation (RAG)
application using LangGraph's StateGraph for workflow orchestration.

Type Annotation Style:
    This module uses explicit type annotations on all local variables for
    documentation purposes, even where type inference would suffice. This
    approach improves code readability and serves as inline documentation
    for developers unfamiliar with the LangChain/LangGraph type system.
"""

from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict

if TYPE_CHECKING:
    from langchain_core.messages import BaseMessage
    from langchain_core.prompt_values import PromptValue
    from langgraph.graph.state import CompiledStateGraph

# Prompt template for question answering
PROMPT_TEMPLATE = """\
Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know.
Don't try to make up an answer.

{context}

Question: {question}

Answer:"""


class State(TypedDict):
    """Application state for the RAG workflow.

    Attributes:
        question: The user's input question.
        context: Retrieved context information as a list of dictionaries.
        answer: The generated answer from the LLM.
    """

    question: str
    context: list[dict[str, str]]
    answer: str


def create_model() -> BaseChatModel:
    """Initialize and return the language model.

    Returns:
        A configured chat model instance.
    """
    load_dotenv()
    return init_chat_model("gpt-4o", model_provider="openai")


def retrieve(_state: State) -> dict[str, list[dict[str, str]]]:
    """Retrieve context for the given question.

    Args:
        _state: Current application state (unused in this stub).

    Returns:
        Dictionary with context key containing mock weather data.
    """
    context: list[dict[str, str]] = [
        {"location": "London", "weather": "Cloudy, sunny skies later"},
        {"location": "San Francisco", "weather": "Sunny skies, raining overnight."},
    ]
    return {"context": context}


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
    messages: PromptValue = prompt.invoke(
        {"question": state["question"], "context": state["context"]}
    )
    response: BaseMessage = model.invoke(messages)
    return {"answer": str(response.content)}


def main() -> None:
    """Run the simple agent demonstration."""
    model: BaseChatModel = create_model()
    prompt: PromptTemplate = PromptTemplate.from_template(PROMPT_TEMPLATE)

    # Create generate function with model and prompt bound
    def generate_with_deps(state: State) -> dict[str, str]:
        return generate(state, model, prompt)

    # Define application steps
    workflow: StateGraph = StateGraph(State).add_sequence(
        [retrieve, generate_with_deps]
    )
    workflow.add_edge(START, "retrieve")
    app: CompiledStateGraph = workflow.compile()

    # Run the application
    question: str = "What is the weather in San Francisco?"
    response: dict[str, Any] = app.invoke({"question": question})
    print("Answer:", response["answer"])


if __name__ == "__main__":
    main()
