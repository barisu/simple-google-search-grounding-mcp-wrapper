# Gemini Web Grounding MCP Server

Gemini の web search grounding を使える、最小構成の MCP サーバーです。stdio と streamable HTTP の両方に対応します。

## セットアップ

```bash
uv sync
export GEMINI_API_KEY="your-api-key"
```

`GEMINI_API_KEY` を優先し、未設定なら `GOOGLE_API_KEY` も使えます。

## 起動

### stdio

```bash
uv run python main.py
```

既定の transport は stdio です。

### HTTP

```bash
uv run python main.py --transport http --host 127.0.0.1 --port 8000 --http-path /mcp
```

HTTP モードでは `http://127.0.0.1:8000/mcp` で streamable HTTP endpoint を公開します。

環境変数でも切り替えできます。

```bash
export MCP_TRANSPORT=http
export MCP_HOST=127.0.0.1
export MCP_PORT=8000
export MCP_HTTP_PATH=/mcp
uv run python main.py
```

認証は未実装なので、HTTP モードをそのまま外部公開しないでください。まずは localhost 用の MVP として使う前提です。

## 公開ツール

### `grounded_web_search`

Gemini に web search grounding を有効化して問い合わせ、回答と抽出済みの参照元を返します。

入力:

- `query` (required): 質問文
- `model` (optional): 既定値は `gemini-3.5-flash`
- `system_instruction` (optional)
- `temperature` (optional)
- `max_output_tokens` (optional)

返却例:

```json
{
  "answer": "....",
  "model": "gemini-3.5-flash",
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

### stdio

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

### HTTP

MCP クライアント側は `http://127.0.0.1:8000/mcp` を streamable HTTP endpoint として参照してください。