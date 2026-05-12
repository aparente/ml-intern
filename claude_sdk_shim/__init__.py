"""OpenAI-compatible HTTP shim that wraps the Claude Agent SDK.

Lets agents that speak OpenAI chat-completions (like ml-intern) use a Claude Code
subscription token (CLAUDE_CODE_OAUTH_TOKEN) as their backing model — the SDK
subprocesses the local `claude` CLI, which handles auth.
"""

__version__ = "0.1.0"
