"""
Batch ingestion of backtest decision traces into the RAG decision store.

This module provides a clean integration point between the backtest engine
(which should remain fast and ChromaDB-free) and the RAG decision store.
Call `ingest_backtest_traces` after a backtest completes.
"""

import logging
from typing import TYPE_CHECKING

from src.rag.config import RAGConfig
from src.rag.retriever import RAGRetriever

if TYPE_CHECKING:
    from src.backtest.engine_v2 import BacktestResultV2

logger = logging.getLogger(__name__)


def ingest_backtest_traces(
    result: "BacktestResultV2",
    config: RAGConfig | None = None,
) -> int:
    """
    Ingest decision trace records from a backtest into the RAG decision store.

    Args:
        result: Completed backtest result containing decision_trace_records.
        config: RAG configuration (defaults to RAGConfig()).

    Returns:
        Number of records successfully ingested.
    """
    config = config or RAGConfig()

    if not config.enabled or not config.enable_decisions:
        logger.info("RAG decisions disabled — skipping ingestion")
        return 0

    traces = result.decision_trace_records
    if not traces:
        logger.info("No decision trace records to ingest")
        return 0

    retriever = RAGRetriever(config=config)
    store = retriever.decision_store

    ingested = 0
    for trace in traces:
        try:
            # Build forecasts dict: {asset: expected_return}
            forecasts_dict: dict[str, float] = {}
            for asset, fc in trace.aggregated_forecasts.items():
                forecasts_dict[asset] = fc.mu

            # Determine regime label from regime_state
            regime = "unknown"
            if trace.regime_state:
                regime = trace.regime_state.get("regime_label", "unknown")

            # Agent rationale (if agents produced output)
            rationale = ""
            if trace.agent_outputs:
                rationale = trace.agent_outputs.get("summary", "")

            # Performance dict
            perf_dict: dict[str, float] | None = None
            if trace.realized_return is not None:
                perf_dict = {"realized_return": trace.realized_return}

            store.add_decision(
                date=trace.date.strftime("%Y-%m-%d"),
                tickers=trace.tickers,
                weights=trace.new_weights,
                regime=regime,
                forecasts=forecasts_dict or None,
                agent_rationale=rationale,
                performance_result=perf_dict,
            )
            ingested += 1
        except Exception as e:
            logger.warning(f"Failed to ingest trace for {trace.date}: {e}")

    logger.info(f"Ingested {ingested}/{len(traces)} decision traces into RAG store")
    return ingested
