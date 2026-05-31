from __future__ import annotations

import argparse
import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, Literal

from google import genai
from google.genai import errors, types
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field

DEFAULT_MODEL = "gemini-3.5-flash"
DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 8000
DEFAULT_HTTP_PATH = "/mcp"
Transport = Literal["stdio", "streamable-http"]


class GroundingSource(BaseModel):
    title: str | None = Field(default=None, description="Page title from the grounding result")
    uri: str | None = Field(default=None, description="Canonical source URL")
    domain: str | None = Field(default=None, description="Source domain")


class GroundedWebSearchResult(BaseModel):
    answer: str = Field(description="Gemini answer text")
    model: str = Field(description="Gemini model used to generate the answer")
    grounded: bool = Field(description="Whether the response included grounding metadata")
    search_queries: list[str] = Field(
        default_factory=list,
        description="Search queries Gemini issued while grounding the answer",
    )
    sources: list[GroundingSource] = Field(
        default_factory=list,
        description="Web sources returned in grounding metadata",
    )
    finish_reason: str | None = Field(
        default=None,
        description="Gemini finish reason for the first candidate, if available",
    )


@dataclass(frozen=True)
class ServerConfig:
    transport: Transport = "stdio"
    host: str = DEFAULT_HTTP_HOST
    port: int = DEFAULT_HTTP_PORT
    http_path: str = DEFAULT_HTTP_PATH


def _resolve_api_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if api_key:
        return api_key

    raise ToolError(
        "Gemini API key is missing. Set GEMINI_API_KEY or GOOGLE_API_KEY before starting the server."
    )


def _extract_response_text(response: types.GenerateContentResponse) -> str:
    if response.text:
        return response.text

    if not response.candidates:
        return ""

    parts = response.candidates[0].content.parts if response.candidates[0].content else []
    return "\n".join(part.text for part in parts if getattr(part, "text", None))


def _extract_sources(
    grounding_chunks: Iterable[types.GroundingChunk] | None,
) -> list[GroundingSource]:
    if not grounding_chunks:
        return []

    seen: set[tuple[str | None, str | None, str | None]] = set()
    sources: list[GroundingSource] = []

    for chunk in grounding_chunks:
        if not chunk.web:
            continue

        key = (chunk.web.uri, chunk.web.title, chunk.web.domain)
        if key in seen:
            continue

        seen.add(key)
        sources.append(
            GroundingSource(
                title=chunk.web.title,
                uri=chunk.web.uri,
                domain=chunk.web.domain,
            )
        )

    return sources


def _extract_finish_reason(candidate: types.Candidate | None) -> str | None:
    if candidate is None or candidate.finish_reason is None:
        return None

    finish_reason = candidate.finish_reason
    return finish_reason.name if hasattr(finish_reason, "name") else str(finish_reason)


def _build_result(
    response: types.GenerateContentResponse,
    model: str,
) -> GroundedWebSearchResult:
    candidate = response.candidates[0] if response.candidates else None
    grounding_metadata = candidate.grounding_metadata if candidate else None
    search_queries = list(grounding_metadata.web_search_queries or []) if grounding_metadata else []
    sources = _extract_sources(grounding_metadata.grounding_chunks if grounding_metadata else None)

    return GroundedWebSearchResult(
        answer=_extract_response_text(response),
        model=model,
        grounded=bool(search_queries or sources),
        search_queries=search_queries,
        sources=sources,
        finish_reason=_extract_finish_reason(candidate),
    )


def grounded_web_search(
    query: Annotated[
        str,
        Field(description="Question or prompt to answer with Gemini web search grounding"),
    ],
    model: Annotated[
        str,
        Field(description="Gemini model name to use for generation"),
    ] = DEFAULT_MODEL,
    system_instruction: Annotated[
        str | None,
        Field(description="Optional system instruction passed to Gemini"),
    ] = None,
    temperature: Annotated[
        float | None,
        Field(description="Optional sampling temperature", ge=0.0, le=2.0),
    ] = None,
    max_output_tokens: Annotated[
        int | None,
        Field(description="Optional maximum number of output tokens", gt=0),
    ] = None,
) -> GroundedWebSearchResult:
    """Run a Gemini grounded web search and return the answer with extracted sources."""

    config_kwargs: dict[str, object] = {
        "tools": [types.Tool(google_search=types.GoogleSearch())],
    }
    if system_instruction is not None:
        config_kwargs["system_instruction"] = system_instruction
    if temperature is not None:
        config_kwargs["temperature"] = temperature
    if max_output_tokens is not None:
        config_kwargs["max_output_tokens"] = max_output_tokens

    try:
        with genai.Client(api_key=_resolve_api_key()) as client:
            response = client.models.generate_content(
                model=model,
                contents=query,
                config=types.GenerateContentConfig(**config_kwargs),
            )
    except errors.APIError as exc:
        raise ToolError(f"Gemini API request failed: {exc}") from exc

    return _build_result(response, model=model)


def _normalize_transport(transport: str) -> Transport:
    if transport == "http":
        return "streamable-http"
    if transport in {"stdio", "streamable-http"}:
        return transport

    raise ValueError(f"Unsupported transport: {transport}")


def _normalize_http_path(path: str) -> str:
    normalized = path.strip() or DEFAULT_HTTP_PATH
    return normalized if normalized.startswith("/") else f"/{normalized}"


def parse_server_config(argv: list[str] | None = None) -> ServerConfig:
    parser = argparse.ArgumentParser(
        description="Run the Gemini web grounding MCP server over stdio or streamable HTTP."
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "http", "streamable-http"),
        default=os.environ.get("MCP_TRANSPORT", "stdio"),
        help="Server transport. Use 'stdio' for local MCP clients or 'http' for streamable HTTP.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("MCP_HOST", DEFAULT_HTTP_HOST),
        help="Host to bind in HTTP mode.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=os.environ.get("MCP_PORT", str(DEFAULT_HTTP_PORT)),
        help="Port to bind in HTTP mode.",
    )
    parser.add_argument(
        "--http-path",
        default=os.environ.get("MCP_HTTP_PATH", DEFAULT_HTTP_PATH),
        help="Streamable HTTP endpoint path.",
    )

    args = parser.parse_args(argv)
    return ServerConfig(
        transport=_normalize_transport(args.transport),
        host=args.host,
        port=args.port,
        http_path=_normalize_http_path(args.http_path),
    )


def create_server(config: ServerConfig) -> FastMCP:
    server = FastMCP(
        "Gemini Web Grounding",
        instructions="Use grounded_web_search to answer questions with Gemini web search grounding.",
        host=config.host,
        port=config.port,
        streamable_http_path=config.http_path,
        json_response=True,
        log_level="ERROR",
    )
    server.tool()(grounded_web_search)
    return server


def main(argv: list[str] | None = None) -> None:
    config = parse_server_config(argv)
    create_server(config).run(transport=config.transport)


if __name__ == "__main__":
    main()
