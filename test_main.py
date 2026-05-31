from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from google.genai import types
from mcp.server.fastmcp.exceptions import ToolError

from main import _build_result, _resolve_api_key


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


if __name__ == "__main__":
    unittest.main()
