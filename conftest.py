"""Pytest configuration and shared test fixtures.

This module provides fixtures and helper utilities for testing LangChain
applications with Neo4j integration. It handles environment setup and
provides utilities for running modules with mocked I/O.
"""

import builtins
import importlib
import io
import sys
from typing import Any

from dotenv import load_dotenv
import pytest


@pytest.fixture(autouse=True)
def load_env_vars() -> None:
    """Load environment variables from .env file before each test."""
    load_dotenv()


class TestHelpers:
    """Utility class providing helper methods for testing LangChain modules.

    This class contains static methods for running Python modules with mocked
    input/output and executing Cypher queries against Neo4j.
    """

    @staticmethod
    def run_module(
        monkeypatch: pytest.MonkeyPatch,
        module_name: str,
        input_values: list[str] | None = None,
    ) -> str:
        """Run a Python module to completion with mocked stdin/stdout.

        Args:
            monkeypatch: Pytest monkeypatch fixture for mocking.
            module_name: The name of the module to import and run.
            input_values: Optional list of strings to use as stdin input.
                Each call to input() will consume one value from this list.

        Returns:
            The captured stdout output as a string.

        Raises:
            RuntimeError: If the module requests more input than provided.
        """
        if input_values is None:
            input_values = []

        # Create a copy to avoid mutating the original list
        remaining_inputs = input_values.copy()

        def mocked_input(_prompt: str = "") -> str:
            if len(remaining_inputs) == 0:
                msg = "Test error - Ran out of input values"
                raise RuntimeError(msg)
            return remaining_inputs.pop(0)

        mocked_stdout = io.StringIO()

        with monkeypatch.context() as m:
            m.setattr(builtins, "input", mocked_input)
            m.setattr(sys, "stdout", mocked_stdout)

            sys.modules.pop(module_name, None)
            importlib.import_module(name=module_name, package="files")

        return mocked_stdout.getvalue().strip()

    @staticmethod
    def run_cypher_file(graph: Any, file_path: str) -> list[Any]:
        """Execute all Cypher statements from a file.

        Args:
            graph: A Neo4j graph connection object with a query() method.
            file_path: Path to a file containing semicolon-separated Cypher statements.

        Returns:
            A list of results from each executed Cypher statement.
        """
        with open(file_path) as file:
            cyphers = file.read()
            result = []
            for cypher in cyphers.split(";"):
                if cypher.strip() != "":
                    result.append(TestHelpers.run_cypher(graph, cypher))
            return result

    @staticmethod
    def run_cypher(graph: Any, cypher: str) -> Any:
        """Execute a single Cypher query.

        Args:
            graph: A Neo4j graph connection object with a query() method.
            cypher: The Cypher query string to execute.

        Returns:
            The result of the query execution.
        """
        return graph.query(cypher)


@pytest.fixture
def test_helpers() -> type[TestHelpers]:
    """Provide access to TestHelpers class in tests.

    Returns:
        The TestHelpers class for use in test functions.
    """
    return TestHelpers
