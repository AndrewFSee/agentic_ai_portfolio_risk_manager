"""
Circuit breaker for LLM API calls.

Prevents cascading failures by stopping requests after repeated failures.
Auto-resets after a cooldown period.

States:
  CLOSED   – normal operation, requests pass through
  OPEN     – failures exceeded threshold, requests are immediately rejected
  HALF_OPEN – cooldown expired, one probe request is allowed through
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from loguru import logger


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreakerConfig:
    """Circuit breaker configuration."""
    
    failure_threshold: int = 5
    """Number of consecutive failures before the circuit opens."""
    
    cooldown_seconds: float = 60.0
    """How long to wait before allowing a probe request (OPEN → HALF_OPEN)."""
    
    success_threshold: int = 1
    """Successes needed in HALF_OPEN to close the circuit again."""


class CircuitBreaker:
    """
    Circuit breaker for wrapping unreliable external calls (LLM APIs).
    
    Usage::
    
        breaker = CircuitBreaker()
        
        if not breaker.allow_request():
            return fallback_result()
        
        try:
            result = llm_client.chat(...)
            breaker.record_success()
            return result
        except Exception:
            breaker.record_failure()
            return fallback_result()
    """
    
    def __init__(self, config: CircuitBreakerConfig | None = None) -> None:
        self.config = config or CircuitBreakerConfig()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time: float = 0.0
        self._total_rejected: int = 0
    
    @property
    def state(self) -> CircuitState:
        """Current circuit state (may auto-transition OPEN → HALF_OPEN)."""
        if self._state == CircuitState.OPEN:
            elapsed = time.time() - self._last_failure_time
            if elapsed >= self.config.cooldown_seconds:
                self._state = CircuitState.HALF_OPEN
                logger.info("Circuit breaker → HALF_OPEN (cooldown expired)")
        return self._state
    
    def allow_request(self) -> bool:
        """Check if a request should be allowed through."""
        state = self.state  # triggers auto-transition
        
        if state == CircuitState.CLOSED:
            return True
        
        if state == CircuitState.HALF_OPEN:
            return True  # Allow one probe request
        
        # OPEN — reject
        self._total_rejected += 1
        logger.debug(
            f"Circuit breaker OPEN: rejecting request "
            f"(failures={self._failure_count}, rejected={self._total_rejected})"
        )
        return False
    
    def record_success(self) -> None:
        """Record a successful call."""
        if self._state == CircuitState.HALF_OPEN:
            self._success_count += 1
            if self._success_count >= self.config.success_threshold:
                self._state = CircuitState.CLOSED
                self._failure_count = 0
                self._success_count = 0
                logger.info("Circuit breaker → CLOSED (probe succeeded)")
        else:
            # Reset failure count on success in CLOSED state
            self._failure_count = 0
    
    def record_failure(self) -> None:
        """Record a failed call."""
        self._failure_count += 1
        self._last_failure_time = time.time()
        
        if self._state == CircuitState.HALF_OPEN:
            # Probe failed — back to OPEN
            self._state = CircuitState.OPEN
            self._success_count = 0
            logger.warning("Circuit breaker → OPEN (probe failed)")
        elif self._failure_count >= self.config.failure_threshold:
            self._state = CircuitState.OPEN
            logger.warning(
                f"Circuit breaker → OPEN (failures={self._failure_count} "
                f">= threshold={self.config.failure_threshold})"
            )
    
    def reset(self) -> None:
        """Manually reset the circuit breaker to CLOSED."""
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._total_rejected = 0
    
    def get_stats(self) -> dict[str, Any]:
        """Get circuit breaker statistics."""
        return {
            "state": self.state.value,
            "failure_count": self._failure_count,
            "success_count": self._success_count,
            "total_rejected": self._total_rejected,
            "last_failure_time": self._last_failure_time,
        }
