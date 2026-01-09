"""Simple LangGraph agent demonstrating basic RAG workflow.

This module shows how to build a simple retrieval-augmented generation (RAG)
application using LangGraph's StateGraph for workflow orchestration.

Unlike other modules that connect to Neo4j, this uses mock data to teach
LangGraph workflow basics without requiring a database connection.

Example:
    Run the module directly::

        $ python -m simple_agent

    Or use programmatically::

        from simple_agent import create_app

        app = create_app()
        result = app.invoke({"question": "What's the weather?"})
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.prompts import PromptTemplate
from langgraph.graph import START, StateGraph
from rag_base import (
    PROMPT_TEMPLATE,
    AppConfig,
    GenerationError,
    RAGError,
    configure_logging,
    create_model,
    get_config,
)
from typing_extensions import TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import BaseMessage
    from langchain_core.prompt_values import PromptValue
    from langgraph.graph.state import CompiledStateGraph


__all__ = [
    "AppConfig",
    "State",
    "create_app",
    "main",
]


# =============================================================================
# STATE DEFINITION
# =============================================================================


class State(TypedDict):
    """Application state for the simple RAG workflow.

    Attributes:
        question: The user's input question.
        context: Retrieved context (mock data in this example).
        answer: The generated answer from the LLM.
    """

    question: str
    context: list[dict[str, str]]
    answer: str


# =============================================================================
# MOCK DATA
# =============================================================================

MOCK_WEATHER_DATA: list[dict[str, str]] = [
    {"location": "London", "weather": "Cloudy, sunny skies later"},
    {"location": "San Francisco", "weather": "Sunny skies, raining overnight."},
]


# =============================================================================
# WORKFLOW FUNCTIONS
# =============================================================================


def retrieve(_state: State) -> dict[str, list[dict[str, str]]]:
    """Retrieve mock context data.

    In a real application, this would query a database or API.
    Here we return mock weather data for educational purposes.

    Args:
        _state: Current application state (unused in this stub).

    Returns:
        Dictionary with 'context' key containing mock data.
    """
    return {"context": MOCK_WEATHER_DATA}


def create_generate(
    model: BaseChatModel,
    prompt: PromptTemplate,
) -> Callable[[State], dict[str, str]]:
    """Create a generate function with model and prompt bound.

    Args:
        model: The language model to use.
        prompt: The prompt template.

    Returns:
        A generate function for the workflow.
    """

    def generate(state: State) -> dict[str, str]:
        """Generate an answer based on the question and context.

        Args:
            state: Current application state.

        Returns:
            Dictionary with 'answer' key.

        Raises:
            GenerationError: If LLM invocation fails.
        """
        try:
            messages: PromptValue = prompt.invoke(
                {"question": state["question"], "context": state["context"]}
            )
            response: BaseMessage = model.invoke(messages)
            answer: str = str(response.content)
        except Exception as e:
            msg = f"Answer generation failed: {e}"
            raise GenerationError(msg) from e
        else:
            return {"answer": answer}

    return generate


def create_app(config: AppConfig | None = None) -> CompiledStateGraph:
    """Create and compile the simple agent application.

    Args:
        config: Optional configuration. Defaults to environment.

    Returns:
        A compiled LangGraph application.
    """
    effective_config = config if config is not None else get_config()
    model = create_model(effective_config)
    prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)

    generate = create_generate(model, prompt)

    workflow: StateGraph = StateGraph(State).add_sequence([retrieve, generate])
    workflow.add_edge(START, "retrieve")

    return workflow.compile()


def main() -> None:
    """Run the simple agent demonstration."""
    config = get_config()
    configure_logging(config)

    try:
        question = "What's the weather in London?"
        app = create_app(config)
        response = app.invoke({"question": question})

        print("\n" + "=" * 60)
        print("QUESTION:", question)
        print("=" * 60)
        print("CONTEXT:", response["context"])
        print("=" * 60)
        print("ANSWER:", response["answer"])
        print("=" * 60 + "\n")

    except RAGError:
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        raise SystemExit(0) from None


if __name__ == "__main__":
    main()
