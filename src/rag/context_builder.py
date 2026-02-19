"""
RAG Context Builder.

Translates portfolio state into RAG queries, retrieves relevant chunks,
and formats them into prompt-ready context sections for LLM agents.

Each agent type gets a tailored query strategy:
- MarketContextAgent  → risk management books + recent decision memos
- RiskAnalysisAgent   → risk management + quant_algo books + crisis decisions
- StrategyTuningAgent → quant_algo + ml_finance books + performance history
- PortfolioReasoning  → recent decisions + relevant book passages
"""

from __future__ import annotations

from typing import Any

from loguru import logger

from src.rag.config import RAGConfig
from src.rag.retriever import RAGRetriever, RAGResult


# Maximum characters of RAG context to inject into a prompt
_MAX_CONTEXT_CHARS = 4000


class RAGContextBuilder:
    """
    Builds prompt-ready RAG context tailored to each agent's needs.

    Usage::

        builder = RAGContextBuilder()
        context_str = builder.build_context(
            agent_name="risk_analysis",
            tickers=["SPY", "TLT", "GLD"],
            regime="high_vol",
            query_hint="portfolio drawdown risk in high volatility",
        )
        # Inject context_str into the LLM prompt
    """

    # Agent → preferred book categories
    _AGENT_CATEGORIES: dict[str, list[str]] = {
        "market_context": ["risk_management", "macro_economics", "trading_psychology"],
        "risk_analysis": ["risk_management", "quant_algo", "quant_math"],
        "strategy_tuning": ["quant_algo", "ml_finance", "quant_math"],
        "portfolio_reasoning": ["risk_management", "quant_algo"],
    }

    def __init__(
        self,
        retriever: RAGRetriever | None = None,
        config: RAGConfig | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.retriever = retriever or RAGRetriever(self.config)

    # ── Public API ───────────────────────────────────────────────────────

    def build_context(
        self,
        agent_name: str,
        tickers: list[str] | None = None,
        regime: str | None = None,
        query_hint: str | None = None,
        weights: dict[str, float] | None = None,
        extra_queries: list[str] | None = None,
    ) -> str:
        """
        Build RAG context for a specific agent invocation.

        Args:
            agent_name: The agent requesting context
                (e.g. "risk_analysis", "market_context").
            tickers: Current portfolio tickers.
            regime: Current regime label (e.g. "crisis", "risk_on").
            query_hint: Free-text hint about what we're analysing.
            weights: Current portfolio weights.
            extra_queries: Additional search queries to run.

        Returns:
            Formatted string ready to inject into an LLM prompt,
            or empty string if RAG is disabled / nothing found.
        """
        if not self.config.enabled:
            return ""

        # Build queries tailored to the agent
        queries = self._build_queries(
            agent_name, tickers, regime, query_hint, weights, extra_queries
        )

        if not queries:
            return ""

        # Determine category filter for books
        categories = self._AGENT_CATEGORIES.get(agent_name)
        # Run multi-search (deduplicates across queries)
        all_results: list[RAGResult] = []

        for q in queries:
            # Search books with category filter (one category at a time OR all)
            if categories:
                for cat in categories:
                    hits = self.retriever.search(
                        query=q,
                        books_top_k=max(1, self.config.books_top_k // len(categories)),
                        decisions_top_k=self.config.decisions_top_k,
                        category_filter=cat,
                    )
                    all_results.extend(hits)
            else:
                hits = self.retriever.search(
                    query=q,
                    books_top_k=self.config.books_top_k,
                    decisions_top_k=self.config.decisions_top_k,
                )
                all_results.extend(hits)

        # Deduplicate
        seen: set[str] = set()
        unique: list[RAGResult] = []
        for r in all_results:
            key = r.text[:200].strip().lower()
            if key not in seen:
                seen.add(key)
                unique.append(r)

        # Sort by score and truncate
        unique.sort(key=lambda r: r.score, reverse=True)

        # Format into prompt sections
        return self._format_context(unique, agent_name)

    # ── Query construction ───────────────────────────────────────────────

    def _build_queries(
        self,
        agent_name: str,
        tickers: list[str] | None,
        regime: str | None,
        query_hint: str | None,
        weights: dict[str, float] | None,
        extra_queries: list[str] | None,
    ) -> list[str]:
        """Build a list of search queries tailored to the agent and context."""
        queries: list[str] = []

        # Always include explicit hint if provided
        if query_hint:
            queries.append(query_hint)

        # Agent-specific automatic queries
        if agent_name == "market_context":
            queries.append("market sentiment analysis and risk indicators")
            if regime:
                queries.append(f"portfolio management during {regime} regime")
            if tickers:
                queries.append(
                    f"market outlook for {', '.join(tickers[:5])}"
                )

        elif agent_name == "risk_analysis":
            queries.append("portfolio risk management volatility drawdown")
            if regime and regime in ("crisis", "high_vol", "risk_off"):
                queries.append(
                    f"managing portfolio risk during {regime} market conditions"
                )
                queries.append("tail risk hedging and drawdown protection")
            else:
                queries.append("portfolio concentration and correlation risk")

        elif agent_name == "strategy_tuning":
            queries.append(
                "portfolio optimization parameter tuning Sharpe ratio improvement"
            )
            queries.append(
                "machine learning portfolio construction model selection"
            )
            if regime:
                queries.append(
                    f"optimal portfolio strategy during {regime} regime"
                )

        elif agent_name == "portfolio_reasoning":
            queries.append("portfolio rebalancing decision rationale")
            if weights:
                # Query about the dominant asset class
                top_ticker = max(weights, key=weights.get)  # type: ignore[arg-type]
                queries.append(
                    f"investment thesis for overweighting {top_ticker}"
                )
            if regime:
                queries.append(
                    f"portfolio allocation reasoning in {regime} environment"
                )

        # Extra user-supplied queries
        if extra_queries:
            queries.extend(extra_queries)

        # Cap at 4 queries to avoid excessive API calls
        return queries[:4]

    # ── Output formatting ────────────────────────────────────────────────

    def _format_context(
        self,
        results: list[RAGResult],
        agent_name: str,
    ) -> str:
        """Format RAG results into a prompt section."""
        if not results:
            return ""

        sections: list[str] = []
        total_chars = 0

        # Separate by source
        book_results = [r for r in results if r.source == "books"]
        decision_results = [r for r in results if r.source == "decisions"]

        # Books section
        if book_results:
            book_lines = ["## Reference Knowledge (from finance books)"]
            for i, r in enumerate(book_results):
                if total_chars > _MAX_CONTEXT_CHARS:
                    break
                book_name = r.metadata.get("book_name", r.metadata.get("file_name", "Unknown"))
                category = r.metadata.get("book_category", "")
                # Truncate individual chunks
                chunk_text = r.text[:800]
                if len(r.text) > 800:
                    chunk_text += "..."
                book_lines.append(
                    f"\n### [{category}] {book_name}\n{chunk_text}"
                )
                total_chars += len(chunk_text)
            sections.append("\n".join(book_lines))

        # Decisions section
        if decision_results:
            dec_lines = ["## Historical Decisions"]
            for i, r in enumerate(decision_results):
                if total_chars > _MAX_CONTEXT_CHARS:
                    break
                date = r.metadata.get("date", "?")
                regime = r.metadata.get("regime", "?")
                chunk_text = r.text[:600]
                if len(r.text) > 600:
                    chunk_text += "..."
                dec_lines.append(
                    f"\n### Decision on {date} (regime: {regime})\n{chunk_text}"
                )
                total_chars += len(chunk_text)
            sections.append("\n".join(dec_lines))

        if not sections:
            return ""

        header = "# Relevant Context (RAG)\n"
        header += "The following passages were retrieved from finance reference books "
        header += "and historical decision records. Use them to inform your analysis.\n"

        return header + "\n\n".join(sections)
