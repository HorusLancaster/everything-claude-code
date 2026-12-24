"""Claude provider adapter."""

from __future__ import annotations

import os
from typing import Any

from anthropic import Anthropic

from llm.core.interface import (
    AuthenticationError,
    ContextLengthError,
    LLMProvider,
    RateLimitError,
)
from llm.core.types import (
    LLMInput,
    LLMOutput,
    Message,
    ModelInfo,
    ProviderType,
    Role,
    ToolCall,
)

_DEFAULT_MODEL = "claude-sonnet-4-6"
# These models run without thinking unless it is requested. Later ones (Opus 5
# and up) think by default, so the parameter is left out for them.
_EXPLICIT_ADAPTIVE_THINKING_PREFIXES = ("claude-opus-4-7", "claude-opus-4-8")


def _needs_explicit_adaptive_thinking(model: str) -> bool:
    return model.startswith(_EXPLICIT_ADAPTIVE_THINKING_PREFIXES)


def _assistant_content(msg: Message) -> str | list[Any]:
    # Thinking blocks must go back unchanged, so prefer the original blocks.
    if msg.raw_content:
        return msg.raw_content
    if not msg.tool_calls:
        return msg.content
    blocks: list[Any] = [{"type": "text", "text": msg.content}] if msg.content else []
    blocks.extend(
        {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
        for tc in msg.tool_calls
    )
    return blocks


def _tool_result(msg: Message) -> dict[str, Any]:
    block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": msg.tool_call_id,
        "content": msg.content,
    }
    if msg.is_error:
        block["is_error"] = True
    return block


def _to_api_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert to Messages API shape; system messages are sent separately."""
    result: list[dict[str, Any]] = []
    previous_role: Role | None = None
    for msg in messages:
        if msg.role == Role.SYSTEM:
            continue
        if msg.role == Role.TOOL:
            # All results of one assistant turn belong in a single user message.
            if previous_role == Role.TOOL:
                result[-1]["content"].append(_tool_result(msg))
            else:
                result.append({"role": "user", "content": [_tool_result(msg)]})
        elif msg.role == Role.ASSISTANT:
            result.append({"role": "assistant", "content": _assistant_content(msg)})
        else:
            result.append({"role": "user", "content": msg.content})
        previous_role = msg.role
    return result


class ClaudeProvider(LLMProvider):
    provider_type = ProviderType.CLAUDE

    def __init__(self, api_key: str | None = None, base_url: str | None = None) -> None:
        self.client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"), base_url=base_url)
        self._models = [
            ModelInfo(
                name="claude-opus-5-6",
                provider=ProviderType.CLAUDE,
                supports_tools=True,
                supports_vision=True,
                max_tokens=128_000,
                context_window=1_000_000,
            ),
            ModelInfo(
                name="claude-opus-4-8",
                provider=ProviderType.CLAUDE,
                supports_tools=True,
                supports_vision=True,
                max_tokens=64000,
                context_window=1_000_000,
            ),
            ModelInfo(
                name="claude-sonnet-4-6",
                provider=ProviderType.CLAUDE,
                supports_tools=True,
                supports_vision=True,
                max_tokens=64000,
                context_window=1_000_000,
            ),
            ModelInfo(
                name="claude-haiku-4-5",
                provider=ProviderType.CLAUDE,
                supports_tools=True,
                supports_vision=True,
                max_tokens=16000,
                context_window=200_000,
            ),
        ]

    def generate(self, input: LLMInput) -> LLMOutput:
        try:
            model = input.model or _DEFAULT_MODEL
            system_parts = [msg.content for msg in input.messages if msg.role == Role.SYSTEM]

            params: dict[str, Any] = {
                "model": model,
                "messages": _to_api_messages(input.messages),
                "max_tokens": input.max_tokens if input.max_tokens else 16000,
            }
            if system_parts:
                params["system"] = [
                    {
                        "type": "text",
                        "text": "\n\n".join(system_parts),
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            if input.tools:
                params["tools"] = [tool.to_anthropic_tool() for tool in input.tools]
            # input.temperature is not forwarded: current Anthropic SDKs have no
            # sampling arguments, and API version 2026-10-21 rejects them.
            if _needs_explicit_adaptive_thinking(model):
                params["thinking"] = {"type": "adaptive"}

            response = self.client.messages.create(**params)

            text_parts: list[str] = []
            tool_calls: list[ToolCall] = []
            for block in response.content or []:
                block_type = getattr(block, "type", None)
                if block_type == "text":
                    text = getattr(block, "text", "")
                    if text:
                        text_parts.append(text)
                elif block_type == "tool_use":
                    raw_arguments = getattr(block, "input", {})
                    arguments = (
                        raw_arguments.copy()
                        if isinstance(raw_arguments, dict)
                        else getattr(raw_arguments, "__dict__", {}).copy()
                    )
                    tool_calls.append(
                        ToolCall(
                            id=getattr(block, "id", ""),
                            name=getattr(block, "name", ""),
                            arguments=arguments,
                        )
                    )

            return LLMOutput(
                content="".join(text_parts),
                tool_calls=tool_calls or None,
                model=response.model,
                usage={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "cache_creation_input_tokens": getattr(
                        response.usage, "cache_creation_input_tokens", 0
                    ),
                    "cache_read_input_tokens": getattr(response.usage, "cache_read_input_tokens", 0),
                },
                stop_reason=response.stop_reason,
                raw_content=list(response.content or []) or None,
            )
        except Exception as e:
            msg = str(e)
            if "401" in msg or "authentication" in msg.lower():
                raise AuthenticationError(msg, provider=ProviderType.CLAUDE) from e
            if "429" in msg or "rate_limit" in msg.lower():
                raise RateLimitError(msg, provider=ProviderType.CLAUDE) from e
            if "context" in msg.lower() and "length" in msg.lower():
                raise ContextLengthError(msg, provider=ProviderType.CLAUDE) from e
            raise

    def list_models(self) -> list[ModelInfo]:
        return self._models.copy()

    def validate_config(self) -> bool:
        return bool(self.client.api_key)

    def get_default_model(self) -> str:
        return _DEFAULT_MODEL
