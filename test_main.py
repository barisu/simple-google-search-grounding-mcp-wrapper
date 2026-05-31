from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import anyio
from google.genai import types
from mcp.server.fastmcp.exceptions import ToolError

from main import (
    DEFAULT_HTTP_HOST,
    DEFAULT_HTTP_PATH,
    DEFAULT_HTTP_PORT,
    _build_result,
    _resolve_api_key,
    create_server,
    parse_server_config,
)


class ResolveApiKeyTests(unittest.TestCase):
    def test_prefers_gemini_api_key(self) -> None:
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "gemini-key", "GOOGLE_API_KEY": "google-key"},
            clear=False,
        ):
            self.assertEqual(_resolve_api_key(), "gemini-key")

    def test_falls_back_to_google_api_key(self) -> None:
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "google-key"}, clear=True):
            self.assertEqual(_resolve_api_key(), "google-key")

    def test_raises_when_no_api_key_is_configured(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ToolError):
                _resolve_api_key()


class BuildResultTests(unittest.TestCase):
    def test_extracts_queries_and_deduplicated_sources(self) -> None:
        response = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    finish_reason="STOP",
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text="Grounded answer")],
                    ),
                    grounding_metadata=types.GroundingMetadata(
                        web_search_queries=["latest release date"],
                        grounding_chunks=[
                            types.GroundingChunk(
                                web=types.GroundingChunkWeb(
                                    uri="https://example.com/a",
                                    title="Example A",
                                    domain="example.com",
                                )
                            ),
                            types.GroundingChunk(
                                web=types.GroundingChunkWeb(
                                    uri="https://example.com/a",
                                    title="Example A",
                                    domain="example.com",
                                )
                            ),
                        ],
                    ),
                )
            ]
        )

        result = _build_result(response, model="gemini-3.5-flash")

        self.assertEqual(result.answer, "Grounded answer")
        self.assertTrue(result.grounded)
        self.assertEqual(result.search_queries, ["latest release date"])
        self.assertEqual(len(result.sources), 1)
        self.assertEqual(result.sources[0].uri, "https://example.com/a")
        self.assertEqual(result.finish_reason, "STOP")

    def test_handles_missing_grounding_metadata(self) -> None:
        response = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text="Ungrounded answer")],
                    )
                )
            ]
        )

        result = _build_result(response, model="gemini-3.5-flash")

        self.assertFalse(result.grounded)
        self.assertEqual(result.search_queries, [])
        self.assertEqual(result.sources, [])


class ServerConfigTests(unittest.TestCase):
    def test_defaults_to_stdio(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            config = parse_server_config([])

        self.assertEqual(config.transport, "stdio")
        self.assertEqual(config.host, DEFAULT_HTTP_HOST)
        self.assertEqual(config.port, DEFAULT_HTTP_PORT)
        self.assertEqual(config.http_path, DEFAULT_HTTP_PATH)

    def test_accepts_http_cli_arguments(self) -> None:
        config = parse_server_config(
            ["--transport", "http", "--host", "0.0.0.0", "--port", "9000", "--http-path", "grounded"]
        )

        self.assertEqual(config.transport, "streamable-http")
        self.assertEqual(config.host, "0.0.0.0")
        self.assertEqual(config.port, 9000)
        self.assertEqual(config.http_path, "/grounded")

    def test_reads_http_defaults_from_environment(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MCP_TRANSPORT": "streamable-http",
                "MCP_HOST": "0.0.0.0",
                "MCP_PORT": "7000",
                "MCP_HTTP_PATH": "/grounding",
            },
            clear=True,
        ):
            config = parse_server_config([])

        self.assertEqual(config.transport, "streamable-http")
        self.assertEqual(config.host, "0.0.0.0")
        self.assertEqual(config.port, 7000)
        self.assertEqual(config.http_path, "/grounding")

    def test_create_server_registers_tool_and_http_settings(self) -> None:
        server = create_server(parse_server_config(["--transport", "http", "--port", "8100"]))

        async def list_tools() -> list[str]:
            tools = await server.list_tools()
            return [tool.name for tool in tools]

        self.assertEqual(server.settings.port, 8100)
        self.assertEqual(server.settings.streamable_http_path, DEFAULT_HTTP_PATH)
        self.assertEqual(anyio.run(list_tools), ["grounded_web_search"])


if __name__ == "__main__":
    unittest.main()
