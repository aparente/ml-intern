"""FastAPI server exposing OpenAI-compatible endpoints backed by Claude Agent SDK."""

from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any

from claude_agent_sdk import ClaudeAgentOptions, query
from claude_agent_sdk.types import Message
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .translate import (
    collect_assistant_text,
    extract_system_and_history,
    history_as_sdk_prompts,
    openai_response,
)

log = logging.getLogger("claude_sdk_shim")

app = FastAPI(title="claude-sdk-shim", version="0.1.0")


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    catalog = [
        "claude-opus-4-7",
        "claude-sonnet-4-6",
        "claude-haiku-4-5",
    ]
    return {
        "object": "list",
        "data": [
            {
                "id": mid,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "claude-sdk-shim",
            }
            for mid in catalog
        ],
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    has_oauth = bool(os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))
    has_api = bool(os.environ.get("ANTHROPIC_API_KEY"))
    return {"status": "ok", "oauth_token": has_oauth, "api_key": has_api}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    body = await request.json()
    messages = body.get("messages") or []
    model = body.get("model") or "claude-sonnet-4-6"
    stream = body.get("stream", False)

    if stream:
        raise HTTPException(
            status_code=400,
            detail="Streaming not supported in v0.1; invoke ml-intern with --no-stream.",
        )
    if not messages:
        raise HTTPException(status_code=400, detail="messages is required")
    if body.get("tools"):
        log.warning("Request includes tools[]; v0.1 ignores them. Tool use disabled.")

    system_prompt, history = extract_system_and_history(messages)
    if not history:
        raise HTTPException(status_code=400, detail="No non-system messages to process")

    session_id = uuid.uuid4().hex
    prompt_stream = history_as_sdk_prompts(history, session_id)

    options = ClaudeAgentOptions(
        system_prompt=system_prompt,
        model=model,
        allowed_tools=[],
        max_turns=1,
        permission_mode="bypassPermissions",
    )

    collected: list[Message] = []
    try:
        async for msg in query(prompt=prompt_stream, options=options):
            collected.append(msg)
    except Exception as exc:
        log.exception("SDK query failed")
        raise HTTPException(status_code=502, detail=f"SDK error: {exc}") from exc

    text, usage = collect_assistant_text(collected)
    return JSONResponse(openai_response(text=text, model=model, usage=usage))


def main() -> None:
    import uvicorn

    host = os.environ.get("CLAUDE_SDK_SHIM_HOST", "127.0.0.1")
    port = int(os.environ.get("CLAUDE_SDK_SHIM_PORT", "8002"))
    logging.basicConfig(
        level=os.environ.get("CLAUDE_SDK_SHIM_LOG", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log.info("starting claude-sdk-shim on http://%s:%s", host, port)
    uvicorn.run(app, host=host, port=port, log_level="info")
