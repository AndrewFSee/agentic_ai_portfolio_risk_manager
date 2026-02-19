"""
Polygon/Massive MCP integration tools.

Provides tools for LLM agents to access market data and news
via the Polygon (Massive) MCP server.
"""

import json
import subprocess
import time as _time
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable

import requests
from loguru import logger

from src.llm_agents.client import ToolDefinition


# ── TTL cache decorator ──────────────────────────────────────────────────────

def ttl_cache(ttl_seconds: int = 300):
    """
    Simple TTL (time-to-live) cache decorator.
    
    Caches function results keyed on all arguments. Entries expire after
    *ttl_seconds*. Thread-safe for reads but not for concurrent writes
    (acceptable for sequential LLM tool calls).
    
    Args:
        ttl_seconds: Cache lifetime in seconds (default 5 min).
    """
    def decorator(fn: Callable) -> Callable:
        cache: dict[str, tuple[float, Any]] = {}
        
        @wraps(fn)
        def wrapper(*args, **kwargs):
            # Build a hashable key (skip self)
            key_parts = args[1:] + tuple(sorted(kwargs.items()))
            key = str(key_parts)
            
            now = _time.time()
            if key in cache:
                ts, value = cache[key]
                if now - ts < ttl_seconds:
                    logger.debug(f"Cache hit for {fn.__name__}{key_parts}")
                    return value
            
            result = fn(*args, **kwargs)
            cache[key] = (now, result)
            return result
        
        # Expose cache for testing/clearing
        wrapper.cache = cache  # type: ignore[attr-defined]
        wrapper.cache_clear = lambda: cache.clear()  # type: ignore[attr-defined]
        return wrapper
    return decorator


@dataclass
class PolygonMCPConfig:
    """Configuration for Polygon MCP server."""
    # MCP server command (assumes Polygon MCP is installed)
    server_command: str = "npx"
    server_args: list[str] | None = None
    api_key_env: str = "POLYGON_API_KEY"
    
    def __post_init__(self) -> None:
        if self.server_args is None:
            self.server_args = ["-y", "@anthropic/mcp-polygon"]


class PolygonMCPClient:
    """
    Client for interacting with Polygon MCP server.
    
    Provides methods to fetch market data, news, and ticker info
    that can be used as tool handlers for LLM agents.
    """
    
    def __init__(self, config: PolygonMCPConfig | None = None) -> None:
        self.config = config or PolygonMCPConfig()
        self._process: subprocess.Popen | None = None
    
    @ttl_cache(ttl_seconds=300)  # 5 min TTL for news
    def get_ticker_news(
        self,
        ticker: str,
        limit: int = 5,
    ) -> dict[str, Any]:
        """
        Fetch recent news for a ticker.
        
        Args:
            ticker: Stock ticker symbol.
            limit: Maximum news items to return.
            
        Returns:
            Dict with news items including titles, summaries, and sentiment.
        """
        # For now, return a mock response structure
        # In production, this would call the actual Polygon API via MCP
        logger.info(f"Fetching news for {ticker} (limit={limit})")
        
        try:
            import os
            import requests
            
            api_key = os.environ.get(self.config.api_key_env, "")
            if not api_key:
                return {"error": "POLYGON_API_KEY not set", "articles": []}
            
            # Call Polygon API directly for news
            url = f"https://api.polygon.io/v2/reference/news"
            params = {
                "ticker": ticker,
                "limit": limit,
                "apiKey": api_key,
            }
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                articles = []
                for result in data.get("results", []):
                    articles.append({
                        "title": result.get("title", ""),
                        "summary": result.get("description", "")[:300],
                        "published": result.get("published_utc", ""),
                        "source": result.get("publisher", {}).get("name", ""),
                        "sentiment": result.get("insights", [{}])[0].get("sentiment", "neutral")
                        if result.get("insights") else "neutral",
                    })
                return {"ticker": ticker, "articles": articles}
            else:
                return {"error": f"API error: {response.status_code}", "articles": []}
                
        except (requests.RequestException, KeyError, ValueError) as e:
            logger.warning(f"Failed to fetch news for {ticker}: {e}")
            return {"error": str(e), "articles": []}
    
    @ttl_cache(ttl_seconds=3600)  # 1 hour TTL for details
    def get_ticker_details(self, ticker: str) -> dict[str, Any]:
        """
        Fetch ticker details and fundamentals.
        
        Args:
            ticker: Stock ticker symbol.
            
        Returns:
            Dict with company info, market cap, sector, etc.
        """
        logger.info(f"Fetching details for {ticker}")
        
        try:
            import os
            import requests
            
            api_key = os.environ.get(self.config.api_key_env, "")
            if not api_key:
                return {"error": "POLYGON_API_KEY not set"}
            
            url = f"https://api.polygon.io/v3/reference/tickers/{ticker}"
            params = {"apiKey": api_key}
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json().get("results", {})
                return {
                    "ticker": ticker,
                    "name": data.get("name", ""),
                    "market_cap": data.get("market_cap"),
                    "sector": data.get("sic_description", ""),
                    "description": data.get("description", "")[:500],
                }
            else:
                return {"error": f"API error: {response.status_code}"}
                
        except (requests.RequestException, KeyError, ValueError) as e:
            logger.warning(f"Failed to fetch details for {ticker}: {e}")
            return {"error": str(e)}
    
    @ttl_cache(ttl_seconds=300)  # 5 min TTL for market status
    def get_market_status(self) -> dict[str, Any]:
        """
        Get current market status.
        
        Returns:
            Dict with market open/closed status and next open time.
        """
        logger.info("Fetching market status")
        
        try:
            import os
            import requests
            
            api_key = os.environ.get(self.config.api_key_env, "")
            if not api_key:
                return {"error": "POLYGON_API_KEY not set"}
            
            url = "https://api.polygon.io/v1/marketstatus/now"
            params = {"apiKey": api_key}
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                return {
                    "market": data.get("market", "unknown"),
                    "early_hours": data.get("earlyHours", False),
                    "after_hours": data.get("afterHours", False),
                    "currencies": data.get("currencies", {}).get("fx", ""),
                }
            else:
                return {"error": f"API error: {response.status_code}"}
                
        except (requests.RequestException, KeyError, ValueError) as e:
            logger.warning(f"Failed to fetch market status: {e}")
            return {"error": str(e)}
    
    @ttl_cache(ttl_seconds=300)  # 5 min TTL for aggregates
    def get_aggregates(
        self,
        ticker: str,
        timespan: str = "day",
        limit: int = 30,
    ) -> dict[str, Any]:
        """
        Fetch aggregate bars for a ticker.
        
        Args:
            ticker: Stock ticker symbol.
            timespan: Bar timespan (minute, hour, day, week, month).
            limit: Number of bars to return.
            
        Returns:
            Dict with OHLCV data.
        """
        logger.info(f"Fetching aggregates for {ticker}")
        
        try:
            import os
            import requests
            from datetime import datetime, timedelta
            
            api_key = os.environ.get(self.config.api_key_env, "")
            if not api_key:
                return {"error": "POLYGON_API_KEY not set", "bars": []}
            
            end_date = datetime.now()
            start_date = end_date - timedelta(days=limit * 2)  # Buffer for weekends
            
            url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/{timespan}/{start_date.strftime('%Y-%m-%d')}/{end_date.strftime('%Y-%m-%d')}"
            params = {"limit": limit, "apiKey": api_key}
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                bars = []
                for result in data.get("results", [])[-limit:]:
                    bars.append({
                        "date": result.get("t"),
                        "open": result.get("o"),
                        "high": result.get("h"),
                        "low": result.get("l"),
                        "close": result.get("c"),
                        "volume": result.get("v"),
                    })
                return {"ticker": ticker, "timespan": timespan, "bars": bars}
            else:
                return {"error": f"API error: {response.status_code}", "bars": []}
                
        except (requests.RequestException, KeyError, ValueError) as e:
            logger.warning(f"Failed to fetch aggregates for {ticker}: {e}")
            return {"error": str(e), "bars": []}


def create_polygon_tools(client: PolygonMCPClient | None = None) -> list[ToolDefinition]:
    """
    Create tool definitions for Polygon MCP integration.
    
    Args:
        client: PolygonMCPClient instance (creates new if None).
        
    Returns:
        List of ToolDefinitions for LLM function calling.
    """
    if client is None:
        client = PolygonMCPClient()
    
    return [
        ToolDefinition(
            name="get_ticker_news",
            description="Fetch recent news articles for a stock ticker. Returns headlines, summaries, and sentiment.",
            parameters={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol (e.g., SPY, AAPL)",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of news items (default: 5)",
                        "default": 5,
                    },
                },
                "required": ["ticker"],
            },
            handler=client.get_ticker_news,
        ),
        ToolDefinition(
            name="get_ticker_details",
            description="Fetch company details for a ticker including name, sector, market cap, and description.",
            parameters={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol",
                    },
                },
                "required": ["ticker"],
            },
            handler=client.get_ticker_details,
        ),
        ToolDefinition(
            name="get_market_status",
            description="Get current market status (open/closed, pre-market, after-hours).",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
            handler=client.get_market_status,
        ),
        # NOTE: get_price_data / get_aggregates intentionally excluded.
        # Price data is already provided by the backtest engine; fetching it
        # again via the Polygon API would be redundant and adds latency.
    ]
