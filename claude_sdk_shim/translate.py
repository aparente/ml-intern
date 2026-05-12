"""Translate between OpenAI chat-completions shapes and Claude Agent SDK messages."""

from __future__ import annotations

import time
import uuid
from typing import Any

from claude_agent_sdk.types import AssistantMessage, Message, ResultMessage


def extract_system_and_history(
    messages: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Split OpenAI message list into (system_prompt, non-system messages)."""
    system_parts: list[str] = []
    non_system: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if role == "system":
            if content:
                system_parts.append(content)
        else:
            non_system.append({"role": role, "content": content})
    system_prompt = "\n\n".join(system_parts) if system_parts else None
    return system_prompt, non_system


async def history_as_sdk_prompts(history: list[dict[str, Any]], session_id: str):
    """Yield SDK streaming-mode prompt dicts for each non-system message.

    Assistant messages in the history are passed back to Claude so prior context
    is preserved across turns within a single completion.
    """
    for m in history:
        role = m["role"]
        content = m["content"]
        if role == "assistant":
            yield {
                "type": "assistant",
                "message": {"role": "assistant", "content": content},
                "parent_tool_use_id": None,
                "session_id": session_id,
            }
        else:
            yield {
                "type": "user",
                "message": {"role": "user", "content": content},
                "parent_tool_use_id": None,
                "session_id": session_id,
            }


def collect_assistant_text(sdk_messages: list[Message]) -> tuple[str, dict[str, int]]:
    """Walk SDK messages, concat text from assistant blocks, pull token usage."""
    text_parts: list[str] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for msg in sdk_messages:
        if isinstance(msg, AssistantMessage):
            for block in msg.content:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    text_parts.append(text)
        elif isinstance(msg, ResultMessage):
            u = getattr(msg, "usage", None)
            if u:
                in_t = u.get("input_tokens", 0) or 0
                out_t = u.get("output_tokens", 0) or 0
                usage["prompt_tokens"] = in_t
                usage["completion_tokens"] = out_t
                usage["total_tokens"] = in_t + out_t
    return "".join(text_parts), usage


def openai_response(
    *,
    text: str,
    model: str,
    usage: dict[str, int],
    finish_reason: str = "stop",
) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }
