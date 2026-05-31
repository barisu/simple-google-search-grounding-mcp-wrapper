# Gemini Web Grounding MCP Server

Gemini の web search grounding を stdio で使える、最小構成の MCP サーバーです。

## セットアップ

```bash
uv sync
export GEMINI_API_KEY="your-api-key"
```

`GEMINI_API_KEY` を優先し、未設定なら `GOOGLE_API_KEY` も使えます。

## 起動

```bash
uv run python main.py
```

このサーバーは stdio 専用です。HTTP/SSE は公開しません。

## 公開ツール

### `grounded_web_search`

Gemini に web search grounding を有効化して問い合わせ、回答と抽出済みの参照元を返します。

入力:

- `query` (required): 質問文
- `model` (optional): 既定値は `gemini-2.5-flash`
- `system_instruction` (optional)
- `temperature` (optional)
- `max_output_tokens` (optional)

返却例:

```json
{
  "answer": "....",
  "model": "gemini-2.5-flash",
  "grounded": true,
  "search_queries": ["..."],
  "sources": [
    {
      "title": "Example title",
      "uri": "https://example.com/article",
      "domain": "example.com"
    }
  ],
  "finish_reason": "STOP"
}
```

`grounded` が `false` の場合、Gemini が検索を実行せず、通常回答のみ返した状態です。

## MCP 設定例

```json
{
  "mcpServers": {
    "gemini-web-grounding": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/absolute/path/to/gemini-web-grounding-wrapper",
        "python",
        "main.py"
      ],
      "env": {
        "GEMINI_API_KEY": "your-api-key"
      }
    }
  }
}
```