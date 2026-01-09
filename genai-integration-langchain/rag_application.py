"""RAG Application Framework.

This module provides the application framework for building RAG workflows
with LangGraph. It handles workflow construction, state management, and
provides convenience functions for common use cases.

The framework supports pluggable retrieval strategies via the Retriever
protocol defined in rag_retrievers.

Example:
    >>> from rag_application import create_app, run_query
    >>> from rag_base import AppConfig
    >>>
    >>> # Quick usage with defaults
    >>> answer = run_query("What movies star Tom Hanks?")
    >>>
    >>> # Custom configuration
    >>> config = AppConfig.from_env()
    >>> app = create_app(config, retriever_type="vector_graph")
    >>> result = app.invoke({"question": "Movies about love"})
    >>> print(result["answer"])
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from typing import TYPE_CHECKING, Any

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langgraph.graph import START, StateGraph
from rag_base import (
    PROMPT_TEMPLATE,
    AppConfig,
    GenerationError,
    RAGError,
    configure_logging,
    create_graph,
    create_model,
    get_config,
    validate_question,
)
from rag_retrievers import (
    BaseRetriever,
    create_retriever,
    format_movie_summary,
)
from typing_extensions import TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import BaseMessage
    from langchain_core.prompt_values import PromptValue
    from langgraph.graph.state import CompiledStateGraph


# =============================================================================
# LOGGING
# =============================================================================

logger: logging.Logger = logging.getLogger(__name__)


# =============================================================================
# STATE DEFINITION
# =============================================================================


class State(TypedDict):
    """Application state for RAG workflows.

    This TypedDict defines the shape of data flowing through the
    LangGraph workflow. Each key represents a piece of state that
    can be read or updated by workflow nodes.

    Attributes:
        question: The user's input question (validated).
        context: Retrieved context (format varies by retriever).
        answer: The generated answer from the LLM.
    """

    question: str
    context: list[Any]
    answer: str


# =============================================================================
# WORKFLOW NODE FACTORIES
# =============================================================================


def create_retrieve_node(
    retriever: BaseRetriever,
) -> Callable[[State], dict[str, list[Any] | dict[str, Any]]]:
    """Create a retrieve workflow node with the retriever bound.

    This factory function creates a retrieve node for the LangGraph
    workflow with the retriever injected. This pattern enables
    dependency injection and simplifies testing.

    Args:
        retriever: The retriever instance to use.

    Returns:
        A retrieve function for use as a LangGraph node.

    Example:
        >>> retriever = VectorRetriever(config, graph)
        >>> retrieve = create_retrieve_node(retriever)
        >>> result = retrieve({"question": "Movies about robots"})
    """

    def retrieve(state: State) -> dict[str, list[Any] | dict[str, Any]]:
        """Retrieve context for the given question.

        Args:
            state: Current application state containing the question.

        Returns:
            Dictionary with 'context' key containing retrieved data.
        """
        logger.info(
            "Retrieving context using %s for: %s",
            retriever.name,
            state["question"][:50],
        )
        context = retriever.retrieve(state["question"])
        return {"context": context}

    return retrieve


def create_generate_node(
    model: BaseChatModel,
    prompt: PromptTemplate,
) -> Callable[[State], dict[str, str]]:
    """Create a generate workflow node with model and prompt bound.

    This factory function creates a generate node for the LangGraph
    workflow with dependencies injected. This pattern enables
    easy testing with mock models.

    Args:
        model: The language model to use for generation.
        prompt: The prompt template for formatting queries.

    Returns:
        A generate function for use as a LangGraph node.

    Example:
        >>> model = create_model(config)
        >>> prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)
        >>> generate = create_generate_node(model, prompt)
        >>> result = generate(state)
    """

    def generate(state: State) -> dict[str, str]:
        """Generate an answer based on the question and context.

        This function formats the prompt with the current state,
        invokes the language model, and extracts the response.

        Args:
            state: Current application state with question and context.

        Returns:
            Dictionary with 'answer' key containing the generated response.

        Raises:
            GenerationError: If the LLM invocation fails.
        """
        logger.info("Generating answer for question: %s", state["question"][:50])
        logger.debug("Context size: %d items", len(state["context"]))

        try:
            messages: PromptValue = prompt.invoke(
                {"question": state["question"], "context": state["context"]}
            )
            response: BaseMessage = model.invoke(messages)
            answer: str = str(response.content)
        except Exception as e:
            logger.exception("Failed to generate answer")
            msg = f"Answer generation failed: {e}"
            raise GenerationError(msg) from e
        else:
            logger.debug("Generated answer length: %d characters", len(answer))
            return {"answer": answer}

    return generate


# =============================================================================
# APPLICATION FACTORY
# =============================================================================


def create_app(
    config: AppConfig,
    retriever_type: str = "vector",
    retriever: BaseRetriever | None = None,
    prompt_template: str | None = None,
    **retriever_kwargs: Any,  # noqa: ANN401
) -> CompiledStateGraph:
    """Create and compile a RAG application.

    This factory function assembles all components of a RAG application
    into a compiled LangGraph workflow. It handles:
    - Resource creation (graph, model, retriever)
    - Workflow node creation with dependency injection
    - Workflow graph construction and compilation

    Args:
        config: The application configuration.
        retriever_type: Type of retriever to use ("vector", "vector_graph",
            "schema", or "cypher"). Ignored if retriever is provided.
        retriever: Optional pre-configured retriever instance.
        prompt_template: Optional custom prompt template string.
        **retriever_kwargs: Additional arguments passed to the retriever.

    Returns:
        A compiled LangGraph application ready for invocation.

    Example:
        >>> config = AppConfig.from_env()
        >>> app = create_app(config, retriever_type="vector_graph")
        >>> result = app.invoke({"question": "Movies about time travel"})
        >>> print(result["answer"])
    """
    logger.info("Creating RAG application with %s retriever", retriever_type)

    # Create resources
    graph = create_graph(config)
    model = create_model(config)
    prompt = PromptTemplate.from_template(prompt_template or PROMPT_TEMPLATE)

    # Create or use provided retriever
    if retriever is None:
        retriever = create_retriever(
            retriever_type,
            config,
            graph,
            model=model,  # Required for cypher retriever
            **retriever_kwargs,
        )

    # Create workflow nodes
    retrieve = create_retrieve_node(retriever)
    generate = create_generate_node(model, prompt)

    # Build and compile workflow
    workflow: StateGraph = StateGraph(State).add_sequence([retrieve, generate])
    workflow.add_edge(START, "retrieve")

    app: CompiledStateGraph = workflow.compile()
    logger.info("RAG application created successfully with %s", retriever.name)

    return app


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================


def run_query(
    question: str,
    config: AppConfig | None = None,
    retriever_type: str = "vector",
    **kwargs: Any,  # noqa: ANN401
) -> str:
    """Run a single question through a RAG application.

    This is a convenience function for simple use cases where you
    want to ask a single question without managing the application
    lifecycle directly.

    Args:
        question: The question to ask.
        config: Optional configuration. If not provided, loads from environment.
        retriever_type: Type of retriever to use.
        **kwargs: Additional arguments passed to create_app.

    Returns:
        The generated answer as a string.

    Raises:
        InputValidationError: If the question is invalid.
        RetrievalError: If context retrieval fails.
        GenerationError: If answer generation fails.
        ConfigurationError: If configuration is invalid.

    Example:
        >>> answer = run_query("What movie is about a pig who wants to be a sheepdog?")
        >>> print(answer)
    """
    # Validate input
    validated_question = validate_question(question)

    # Get or create configuration
    effective_config = config if config is not None else get_config()

    # Create and run application
    app = create_app(effective_config, retriever_type=retriever_type, **kwargs)
    result = app.invoke({"question": validated_question})

    return result["answer"]


def run_query_with_context(
    question: str,
    config: AppConfig | None = None,
    retriever_type: str = "vector",
    **kwargs: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Run a query and return both answer and context.

    Similar to run_query but returns the full result including
    retrieved context, useful for debugging or displaying sources.

    Args:
        question: The question to ask.
        config: Optional configuration. If not provided, loads from environment.
        retriever_type: Type of retriever to use.
        **kwargs: Additional arguments passed to create_app.

    Returns:
        Dictionary with 'question', 'context', and 'answer' keys.

    Example:
        >>> result = run_query_with_context("Movies about space")
        >>> print(f"Answer: {result['answer']}")
        >>> print(f"Sources: {len(result['context'])} documents")
    """
    # Validate input
    validated_question = validate_question(question)

    # Get or create configuration
    effective_config = config if config is not None else get_config()

    # Create and run application
    app = create_app(effective_config, retriever_type=retriever_type, **kwargs)
    return app.invoke({"question": validated_question})


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================


def main() -> None:
    """Run a RAG application demonstration.

    This function serves as the main entry point when running the module
    directly. It demonstrates using different retrieval strategies.
    """
    parser = argparse.ArgumentParser(
        description="Run a RAG query against Neo4j",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m rag_application --retriever vector "Movies about space"
  python -m rag_application --retriever vector_graph "Romantic comedies?"
  python -m rag_application --retriever schema "What types of nodes exist?"
  python -m rag_application --retriever cypher "How many Sci-Fi movies?"
        """,
    )
    parser.add_argument(
        "question",
        nargs="?",
        default="What is the movie with the pig who wants to be a sheep dog?",
        help="The question to ask",
    )
    parser.add_argument(
        "--retriever",
        "-r",
        choices=["vector", "vector_graph", "schema", "cypher"],
        default="vector",
        help="Retrieval strategy to use (default: vector)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose output",
    )

    args = parser.parse_args()

    # Configure logging
    config = get_config()
    if args.verbose:
        # Override log level for verbose mode
        config = dataclasses.replace(config, log_level="DEBUG")
    configure_logging(config)

    logger.info("Starting RAG application demonstration")
    logger.info("Using retriever: %s", args.retriever)

    try:
        # Validate question
        validated_question = validate_question(args.question)

        # Create and run application
        app = create_app(config, retriever_type=args.retriever)
        response = app.invoke({"question": validated_question})

        # Display results
        print("\n" + "=" * 70)
        print(f"RETRIEVER: {args.retriever}")
        print("=" * 70)
        print(f"QUESTION: {validated_question}")
        print("=" * 70)
        print(f"\nANSWER: {response['answer']}")
        print("\n" + "=" * 70)

        # Show context for vector-based retrievers
        if args.retriever in ("vector", "vector_graph"):
            print("RETRIEVED DOCUMENTS:")
            print("=" * 70)
            for i, doc in enumerate(response["context"], 1):
                if isinstance(doc, Document):
                    if args.retriever == "vector_graph" and doc.metadata:
                        print(f"\n{format_movie_summary(doc)}")
                    else:
                        title = doc.metadata.get("title", "Unknown")
                        print(f"\n{i}. {title}")
                        print(f"   {doc.page_content[:100]}...")
            print("\n" + "=" * 70)

    except RAGError:
        logger.exception("RAG application error occurred")
        raise SystemExit(1) from None

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        raise SystemExit(0) from None


if __name__ == "__main__":
    main()
