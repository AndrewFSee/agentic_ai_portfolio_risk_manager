"""
Unit tests for the LLM agents module.

Tests:
1. LLMConfig defaults and provider selection
2. LLMClient initialization (mocked)
3. Retry logic with exponential backoff
4. LLMMessage / LLMResponse data classes
5. Tool definition format conversion
"""

from unittest.mock import MagicMock, patch, PropertyMock
import json
import time

import pytest

from src.llm_agents.client import (
    LLMConfig,
    LLMProvider,
    LLMClient,
    LLMMessage,
    LLMResponse,
    ToolDefinition,
)


# ============================================================================
# LLMConfig Tests
# ============================================================================


class TestLLMConfig:
    """Tests for LLMConfig."""

    def test_default_openai_model(self) -> None:
        """Default OpenAI model should be gpt-4o-mini."""
        config = LLMConfig(provider=LLMProvider.OPENAI)
        assert config.model == "gpt-4o-mini"
        assert config.api_key_env == "OPENAI_API_KEY"

    def test_default_anthropic_model(self) -> None:
        """Default Anthropic model should be claude-3-haiku."""
        config = LLMConfig(provider=LLMProvider.ANTHROPIC)
        assert "claude" in config.model.lower()
        assert config.api_key_env == "ANTHROPIC_API_KEY"

    def test_custom_model(self) -> None:
        """Custom model should override default."""
        config = LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4")
        assert config.model == "gpt-4"

    def test_retry_defaults(self) -> None:
        """Default retry settings should be present."""
        config = LLMConfig()
        assert config.timeout == 30.0
        assert config.max_retries == 3
        assert config.retry_base_delay == 1.0

    def test_custom_retry_settings(self) -> None:
        """Custom retry settings should be respected."""
        config = LLMConfig(timeout=60.0, max_retries=5, retry_base_delay=2.0)
        assert config.timeout == 60.0
        assert config.max_retries == 5
        assert config.retry_base_delay == 2.0


# ============================================================================
# LLMMessage / LLMResponse Tests
# ============================================================================


class TestLLMMessage:
    """Tests for LLMMessage dataclass."""

    def test_basic_message(self) -> None:
        msg = LLMMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"
        assert msg.tool_calls == []
        assert msg.tool_call_id is None

    def test_tool_message(self) -> None:
        msg = LLMMessage(
            role="tool",
            content='{"result": 42}',
            tool_call_id="call_123",
            name="get_price",
        )
        assert msg.role == "tool"
        assert msg.tool_call_id == "call_123"


class TestLLMResponse:
    """Tests for LLMResponse dataclass."""

    def test_basic_response(self) -> None:
        resp = LLMResponse(content="Hello back", model="gpt-4o-mini")
        assert resp.content == "Hello back"
        assert resp.tool_calls == []
        assert resp.usage == {}

    def test_response_with_tools(self) -> None:
        resp = LLMResponse(
            content="",
            tool_calls=[{"id": "1", "name": "fetch", "arguments": {"url": "test"}}],
            usage={"total_tokens": 100},
        )
        assert len(resp.tool_calls) == 1
        assert resp.usage["total_tokens"] == 100


# ============================================================================
# ToolDefinition Tests
# ============================================================================


class TestToolDefinition:
    """Tests for ToolDefinition format conversions."""

    def test_openai_format(self) -> None:
        tool = ToolDefinition(
            name="get_price",
            description="Get current price for a ticker",
            parameters={
                "type": "object",
                "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"],
            },
        )
        fmt = tool.to_openai_format()
        assert fmt["type"] == "function"
        assert fmt["function"]["name"] == "get_price"
        assert "ticker" in fmt["function"]["parameters"]["properties"]

    def test_anthropic_format(self) -> None:
        tool = ToolDefinition(
            name="get_price",
            description="Get current price",
            parameters={"type": "object", "properties": {"ticker": {"type": "string"}}},
        )
        fmt = tool.to_anthropic_format()
        assert fmt["name"] == "get_price"
        assert "input_schema" in fmt


# ============================================================================
# LLMClient Retry Tests
# ============================================================================


class TestLLMClientRetry:
    """Tests for LLMClient retry logic."""

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("src.llm_agents.client.LLMClient._init_client")
    def test_retry_on_rate_limit(self, mock_init: MagicMock) -> None:
        """Should retry on rate limit errors."""
        config = LLMConfig(
            provider=LLMProvider.OPENAI,
            max_retries=2,
            retry_base_delay=0.01,  # Fast for testing
        )
        client = LLMClient(config)
        client._client = MagicMock()

        # Set up _chat_openai to fail twice then succeed
        call_count = 0
        original_chat = client._chat_openai

        def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise Exception("rate_limit_exceeded: too many requests")
            return LLMResponse(content="success", model="test")

        with patch.object(client, "_chat_openai", side_effect=side_effect):
            messages = [LLMMessage(role="user", content="test")]
            result = client.chat(messages, tools=[], auto_execute_tools=False)
            assert result.content == "success"
            assert call_count == 3

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("src.llm_agents.client.LLMClient._init_client")
    def test_no_retry_on_non_transient_error(self, mock_init: MagicMock) -> None:
        """Should not retry on non-transient errors."""
        config = LLMConfig(
            provider=LLMProvider.OPENAI,
            max_retries=3,
            retry_base_delay=0.01,
        )
        client = LLMClient(config)

        def side_effect(*args, **kwargs):
            raise ValueError("Invalid request: bad format")

        with patch.object(client, "_chat_openai", side_effect=side_effect):
            with pytest.raises(ValueError, match="Invalid request"):
                messages = [LLMMessage(role="user", content="test")]
                client.chat(messages, tools=[], auto_execute_tools=False)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("src.llm_agents.client.LLMClient._init_client")
    def test_retries_exhausted(self, mock_init: MagicMock) -> None:
        """Should raise after all retries exhausted."""
        config = LLMConfig(
            provider=LLMProvider.OPENAI,
            max_retries=2,
            retry_base_delay=0.01,
        )
        client = LLMClient(config)

        def side_effect(*args, **kwargs):
            raise Exception("429 Too Many Requests")

        with patch.object(client, "_chat_openai", side_effect=side_effect):
            with pytest.raises(Exception, match="429"):
                messages = [LLMMessage(role="user", content="test")]
                client.chat(messages, tools=[], auto_execute_tools=False)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("src.llm_agents.client.LLMClient._init_client")
    def test_simple_chat(self, mock_init: MagicMock) -> None:
        """simple_chat should return content string."""
        config = LLMConfig(provider=LLMProvider.OPENAI)
        client = LLMClient(config)

        with patch.object(
            client,
            "chat",
            return_value=LLMResponse(content="Hello!", model="test"),
        ):
            result = client.simple_chat("Hi")
            assert result == "Hello!"

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("src.llm_agents.client.LLMClient._init_client")
    def test_register_tool(self, mock_init: MagicMock) -> None:
        """Should be able to register tools."""
        client = LLMClient(LLMConfig())
        tool = ToolDefinition(
            name="test_tool",
            description="A test tool",
            parameters={"type": "object", "properties": {}},
        )
        client.register_tool(tool)
        assert "test_tool" in client._tools
