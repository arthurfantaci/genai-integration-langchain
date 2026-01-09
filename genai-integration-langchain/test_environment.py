"""Environment validation tests for the LangChain + Neo4j integration.

This module tests that the .env file is properly configured and that
connections to OpenAI and Neo4j are working correctly. Run this before
starting the course exercises to verify your setup.
"""

import os
import unittest

from dotenv import find_dotenv, load_dotenv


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


class TestEnvironment(unittest.TestCase):
    """Test suite for validating environment configuration.

    This test class verifies that all required environment variables are set
    and that connections to external services (OpenAI, Neo4j) work correctly.

    Attributes:
        skip_env_variable_tests: Whether to skip env variable tests.
        skip_openai_test: Whether to skip OpenAI connection test.
        skip_neo4j_test: Whether to skip Neo4j connection test.
    """

    skip_env_variable_tests = True
    skip_openai_test = True
    skip_neo4j_test = True

    def test_env_file_exists(self) -> None:
        """Verify that a .env file exists in the project."""
        load_dotenv()
        env_file_exists = bool(find_dotenv())
        if env_file_exists:
            TestEnvironment.skip_env_variable_tests = False
        self.assertTrue(env_file_exists, ".env file not found.")

    def env_variable_exists(self, variable_name: str) -> None:
        """Assert that a specific environment variable is set.

        Args:
            variable_name: The name of the environment variable to check.
        """
        self.assertIsNotNone(
            os.getenv(variable_name), f"{variable_name} not found in .env file"
        )

    def test_openai_variables(self) -> None:
        """Verify that OpenAI API key is configured."""
        if TestEnvironment.skip_env_variable_tests:
            self.skipTest("Skipping OpenAI env variable test")

        self.env_variable_exists("OPENAI_API_KEY")
        TestEnvironment.skip_openai_test = False

    def test_neo4j_variables(self) -> None:
        """Verify that all Neo4j connection variables are configured."""
        if TestEnvironment.skip_env_variable_tests:
            self.skipTest("Skipping Neo4j env variables test")

        self.env_variable_exists("NEO4J_URI")
        self.env_variable_exists("NEO4J_USERNAME")
        self.env_variable_exists("NEO4J_PASSWORD")
        self.env_variable_exists("NEO4J_DATABASE")
        TestEnvironment.skip_neo4j_test = False

    def test_openai_connection(self) -> None:
        """Verify that the OpenAI API connection works."""
        if TestEnvironment.skip_openai_test:
            self.skipTest("Skipping OpenAI test")

        from openai import AuthenticationError, OpenAI

        llm = OpenAI()

        try:
            models = llm.models.list()
        except AuthenticationError:
            models = None
        self.assertIsNotNone(
            models,
            "OpenAI connection failed. Check the OPENAI_API_KEY key in .env file.",
        )

    def test_neo4j_connection(self) -> None:
        """Verify that the Neo4j database connection works."""
        msg = (
            "Neo4j connection failed. Check the NEO4J_URI, NEO4J_USERNAME, "
            "NEO4J_PASSWORD, NEO4j_DATABASE values in .env file."
        )
        connected = False

        if TestEnvironment.skip_neo4j_test:
            self.skipTest("Skipping Neo4j connection test")

        from neo4j import GraphDatabase

        # Use get_required_env for type-safe access (returns str, not str | None)
        uri = get_required_env("NEO4J_URI")
        username = get_required_env("NEO4J_USERNAME")
        password = get_required_env("NEO4J_PASSWORD")
        database = get_required_env("NEO4J_DATABASE")

        driver = GraphDatabase.driver(uri, auth=(username, password))
        try:
            driver.verify_connectivity()
            try:
                driver.execute_query("RETURN true", database_=database)
                connected = True

            except Exception:
                msg = (
                    "Neo4j database query failed. "
                    "Check the NEO4J_DATABASE value in .env file."
                )

        except Exception:
            msg = (
                "Neo4j verify connection failed. Check the NEO4J_URI, "
                "NEO4J_USERNAME, and NEO4J_PASSWORD values in .env file."
            )

        driver.close()

        self.assertTrue(connected, msg)


def suite() -> unittest.TestSuite:
    """Create and return the test suite with all environment tests.

    Returns:
        A TestSuite containing all environment validation tests in order.
    """
    test_suite = unittest.TestSuite()
    test_suite.addTest(TestEnvironment("test_env_file_exists"))
    test_suite.addTest(TestEnvironment("test_openai_variables"))
    test_suite.addTest(TestEnvironment("test_neo4j_variables"))
    test_suite.addTest(TestEnvironment("test_openai_connection"))
    test_suite.addTest(TestEnvironment("test_neo4j_connection"))
    return test_suite


if __name__ == "__main__":
    runner = unittest.TextTestRunner()
    runner.run(suite())
