"""
LLM client with support for multiple providers and cheap models.

Supports:
- OpenAI (GPT-4o-mini) - default, cheapest option
- Anthropic (Claude 3 Haiku) - alternative cheap option
- Tool/function calling for MCP integration
- Automatic retry with exponential backoff
- Request timeouts
"""

import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable
from abc import ABC, abstractmethod

from loguru import logger


class LLMProvider(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


@dataclass
class LLMConfig:
    """
    Configuration for LLM client.
    
    Attributes:
        provider: LLM provider to use.
        model: Model name (defaults to cheap models).
        temperature: Sampling temperature (0-1).
        max_tokens: Maximum tokens in response.
        api_key_env: Environment variable name for API key.
    """
    provider: LLMProvider = LLMProvider.OPENAI
    model: str | None = None  # Auto-selects cheap model if None
    temperature: float = 0.3  # Lower for more deterministic responses
    max_tokens: int = 2000
    api_key_env: str | None = None  # Auto-detects based on provider
    timeout: float = 30.0  # Request timeout in seconds
    max_retries: int = 3  # Maximum retry attempts
    retry_base_delay: float = 1.0  # Base delay for exponential backoff (seconds)
    
    def __post_init__(self) -> None:
        # Set default cheap models
        if self.model is None:
            if self.provider == LLMProvider.OPENAI:
                self.model = "gpt-4o-mini"
            elif self.provider == LLMProvider.ANTHROPIC:
                self.model = "claude-3-haiku-20240307"
        
        # Set default API key env vars
        if self.api_key_env is None:
            if self.provider == LLMProvider.OPENAI:
                self.api_key_env = "OPENAI_API_KEY"
            elif self.provider == LLMProvider.ANTHROPIC:
                self.api_key_env = "ANTHROPIC_API_KEY"


@dataclass
class ToolDefinition:
    """
    Definition for a tool/function the LLM can call.
    
    Attributes:
        name: Tool name.
        description: What the tool does.
        parameters: JSON schema for parameters.
        handler: Function to execute when tool is called.
    """
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any] | None = None
    
    def to_openai_format(self) -> dict[str, Any]:
        """Convert to OpenAI function calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }
    
    def to_anthropic_format(self) -> dict[str, Any]:
        """Convert to Anthropic tool format."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }


@dataclass
class LLMMessage:
    """A message in the conversation."""
    role: str  # "system", "user", "assistant", "tool"
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None  # Tool name for tool results


@dataclass
class LLMResponse:
    """Response from LLM."""
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""
    finish_reason: str = ""


class LLMClient:
    """
    Unified LLM client supporting multiple providers.
    
    Features:
    - Automatic provider/model selection for cost efficiency
    - Tool/function calling support
    - Automatic tool execution loop
    - Conversation history management
    """
    
    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self._api_key = os.environ.get(self.config.api_key_env, "")
        self._client: Any = None
        self._tools: dict[str, ToolDefinition] = {}
        
        self._init_client()
    
    def _init_client(self) -> None:
        """Initialize the appropriate client."""
        if self.config.provider == LLMProvider.OPENAI:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self._api_key,
                    timeout=self.config.timeout,
                    max_retries=0,  # We handle retries ourselves
                )
                logger.info(f"Initialized OpenAI client with model {self.config.model}")
            except ImportError:
                raise ImportError("openai package not installed. Run: pip install openai")
        elif self.config.provider == LLMProvider.ANTHROPIC:
            try:
                from anthropic import Anthropic
                self._client = Anthropic(
                    api_key=self._api_key,
                    timeout=self.config.timeout,
                    max_retries=0,  # We handle retries ourselves
                )
                logger.info(f"Initialized Anthropic client with model {self.config.model}")
            except ImportError:
                raise ImportError("anthropic package not installed. Run: pip install anthropic")
    
    def register_tool(self, tool: ToolDefinition) -> None:
        """Register a tool for function calling."""
        self._tools[tool.name] = tool
        logger.debug(f"Registered tool: {tool.name}")
    
    def register_tools(self, tools: list[ToolDefinition]) -> None:
        """Register multiple tools."""
        for tool in tools:
            self.register_tool(tool)
    
    def chat(
        self,
        messages: list[LLMMessage],
        tools: list[ToolDefinition] | None = None,
        auto_execute_tools: bool = True,
        max_tool_rounds: int = 5,
        response_format: dict[str, str] | None = None,
    ) -> LLMResponse:
        """
        Send a chat request to the LLM with automatic retry.
        
        Retries on transient errors (rate limits, timeouts, server errors)
        with exponential backoff.
        
        Args:
            messages: Conversation history.
            tools: Tools available for this request (uses registered if None).
            auto_execute_tools: Whether to automatically execute tool calls.
            max_tool_rounds: Maximum rounds of tool calls.
            response_format: Optional format spec, e.g. {"type": "json_object"}.
            
        Returns:
            LLMResponse with content and any tool calls.
            
        Raises:
            Exception: After all retries exhausted.
        """
        available_tools = tools or list(self._tools.values())
        
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                if self.config.provider == LLMProvider.OPENAI:
                    return self._chat_openai(
                        messages, available_tools, auto_execute_tools, max_tool_rounds,
                        response_format=response_format,
                    )
                elif self.config.provider == LLMProvider.ANTHROPIC:
                    return self._chat_anthropic(
                        messages, available_tools, auto_execute_tools, max_tool_rounds,
                    )
                else:
                    raise ValueError(f"Unsupported provider: {self.config.provider}")
            except Exception as e:
                last_error = e
                error_str = str(e).lower()
                # Retry on transient errors
                is_retryable = any(kw in error_str for kw in [
                    "rate_limit", "rate limit", "timeout", "timed out",
                    "429", "500", "502", "503", "529",
                    "overloaded", "capacity", "connection",
                ])
                
                if not is_retryable or attempt >= self.config.max_retries:
                    logger.error(f"LLM request failed (attempt {attempt + 1}): {e}")
                    raise
                
                delay = self.config.retry_base_delay * (2 ** attempt)
                logger.warning(
                    f"LLM request failed (attempt {attempt + 1}/{self.config.max_retries + 1}): {e}. "
                    f"Retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
        
        raise last_error  # Should never reach here, but satisfies type checker
    
    def _chat_openai(
        self,
        messages: list[LLMMessage],
        tools: list[ToolDefinition],
        auto_execute_tools: bool,
        max_tool_rounds: int,
        response_format: dict[str, str] | None = None,
    ) -> LLMResponse:
        """Chat using OpenAI API."""
        # Convert messages to OpenAI format
        openai_messages = []
        for msg in messages:
            if msg.role == "tool":
                openai_messages.append({
                    "role": "tool",
                    "content": msg.content,
                    "tool_call_id": msg.tool_call_id,
                })
            elif msg.tool_calls:
                # Convert tool calls to OpenAI format with required 'type' field
                formatted_tool_calls = []
                for tc in msg.tool_calls:
                    formatted_tool_calls.append({
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"]) if isinstance(tc["arguments"], dict) else tc["arguments"],
                        }
                    })
                openai_messages.append({
                    "role": msg.role,
                    "content": msg.content or None,
                    "tool_calls": formatted_tool_calls,
                })
            else:
                openai_messages.append({
                    "role": msg.role,
                    "content": msg.content,
                })
        
        # Build request
        request_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": openai_messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        
        if tools:
            request_kwargs["tools"] = [t.to_openai_format() for t in tools]
        
        if response_format:
            request_kwargs["response_format"] = response_format
        
        # Make request
        response = self._client.chat.completions.create(**request_kwargs)
        choice = response.choices[0]
        
        # Parse response
        result = LLMResponse(
            content=choice.message.content or "",
            tool_calls=[],
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
            model=response.model,
            finish_reason=choice.finish_reason,
        )
        
        # Handle tool calls
        if choice.message.tool_calls:
            result.tool_calls = [
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": json.loads(tc.function.arguments),
                }
                for tc in choice.message.tool_calls
            ]
            
            # Auto-execute tools if requested
            if auto_execute_tools and result.tool_calls and max_tool_rounds > 0:
                result = self._execute_tools_loop(
                    messages, result, tools, max_tool_rounds
                )
        
        return result
    
    def _chat_anthropic(
        self,
        messages: list[LLMMessage],
        tools: list[ToolDefinition],
        auto_execute_tools: bool,
        max_tool_rounds: int,
    ) -> LLMResponse:
        """Chat using Anthropic API."""
        # Separate system message
        system_content = ""
        anthropic_messages = []
        
        for msg in messages:
            if msg.role == "system":
                system_content = msg.content
            elif msg.role == "tool":
                # Tool results in Anthropic format
                anthropic_messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id,
                        "content": msg.content,
                    }]
                })
            else:
                anthropic_messages.append({
                    "role": msg.role,
                    "content": msg.content,
                })
        
        # Build request
        request_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": anthropic_messages,
            "max_tokens": self.config.max_tokens,
        }
        
        if system_content:
            request_kwargs["system"] = system_content
        
        if tools:
            request_kwargs["tools"] = [t.to_anthropic_format() for t in tools]
        
        # Make request
        response = self._client.messages.create(**request_kwargs)
        
        # Parse response
        content = ""
        tool_calls = []
        
        for block in response.content:
            if block.type == "text":
                content += block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "name": block.name,
                    "arguments": block.input,
                })
        
        result = LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
            },
            model=response.model,
            finish_reason=response.stop_reason,
        )
        
        # Auto-execute tools if requested
        if auto_execute_tools and result.tool_calls and max_tool_rounds > 0:
            result = self._execute_tools_loop(
                messages, result, tools, max_tool_rounds
            )
        
        return result
    
    def _execute_tools_loop(
        self,
        messages: list[LLMMessage],
        response: LLMResponse,
        tools: list[ToolDefinition],
        max_rounds: int,
    ) -> LLMResponse:
        """Execute tools and continue conversation until done."""
        current_messages = messages.copy()
        current_response = response
        rounds = 0
        
        while current_response.tool_calls and rounds < max_rounds:
            rounds += 1
            logger.debug(f"Tool execution round {rounds}")
            
            # Add assistant message with tool calls
            current_messages.append(LLMMessage(
                role="assistant",
                content=current_response.content,
                tool_calls=current_response.tool_calls,
            ))
            
            # Execute each tool call
            for tool_call in current_response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["arguments"]
                tool_id = tool_call["id"]
                
                # Find tool handler
                tool = self._tools.get(tool_name) or next(
                    (t for t in tools if t.name == tool_name), None
                )
                
                if tool and tool.handler:
                    try:
                        result = tool.handler(**tool_args)
                        result_str = json.dumps(result) if not isinstance(result, str) else result
                    except Exception as e:
                        logger.error(f"Tool {tool_name} failed: {e}")
                        result_str = json.dumps({"error": str(e)})
                else:
                    result_str = json.dumps({"error": f"Tool {tool_name} not found or has no handler"})
                
                # Add tool result
                current_messages.append(LLMMessage(
                    role="tool",
                    content=result_str,
                    tool_call_id=tool_id,
                    name=tool_name,
                ))
            
            # Continue conversation
            current_response = self.chat(
                current_messages, tools, auto_execute_tools=False
            )
        
        return current_response
    
    def simple_chat(self, prompt: str, system: str | None = None) -> str:
        """
        Simple single-turn chat without tool calling.
        
        Args:
            prompt: User message.
            system: Optional system message.
            
        Returns:
            Assistant response text.
        """
        messages = []
        if system:
            messages.append(LLMMessage(role="system", content=system))
        messages.append(LLMMessage(role="user", content=prompt))
        
        response = self.chat(messages, tools=[], auto_execute_tools=False)
        return response.content
