"""
RAG (Retrieval-Augmented Generation) module for portfolio risk agents.

Two-layer retrieval system:
1. **Books store**: LlamaIndex vectorstore of trading/finance books
   (loaded from the agentic_ai_trader project's pre-built embeddings)
2. **Decision store**: ChromaDB collection of decision traces, agent memos,
   and backtest outcomes that accumulates over time

Both stores are queried in parallel and results are merged to provide
rich context for LLM agent prompts.
"""

from src.rag.config import RAGConfig
from src.rag.retriever import RAGRetriever, RAGResult
from src.rag.decision_store import DecisionStore
from src.rag.context_builder import RAGContextBuilder
from src.rag.ingest import ingest_backtest_traces

__all__ = [
    "RAGConfig",
    "RAGRetriever",
    "RAGResult",
    "DecisionStore",
    "RAGContextBuilder",
    "ingest_backtest_traces",
]
