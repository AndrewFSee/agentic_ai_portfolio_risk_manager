"""
Unified RAG retriever.

Queries both the books vectorstore (LlamaIndex / FAISS) and the
decision ChromaDB store, then merges results into a single ranked list.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from src.rag.config import RAGConfig
from src.rag.decision_store import DecisionStore


# ── Result container ─────────────────────────────────────────────────────────


@dataclass
class RAGResult:
    """A single retrieved chunk from either store."""

    text: str
    score: float = 0.0
    source: str = "unknown"  # "books" or "decisions"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        src = self.source
        book = self.metadata.get("book_name", self.metadata.get("agent_name", ""))
        return f"<RAGResult src={src} score={self.score:.3f} meta={book!r} len={len(self.text)}>"


# ── Retriever ────────────────────────────────────────────────────────────────


class RAGRetriever:
    """
    Two-layer RAG retriever that merges books knowledge and decision history.

    Lazy-loads both stores on first query to avoid startup overhead when
    RAG is not needed (e.g., pure backtest mode).
    """

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self._books_index: Any | None = None
        self._decision_store: DecisionStore | None = None
        self._books_loaded = False
        self._decisions_loaded = False

    # ── Lazy loading ─────────────────────────────────────────────────────

    def _load_books(self) -> None:
        """Load the LlamaIndex books vectorstore."""
        if self._books_loaded:
            return
        self._books_loaded = True  # Mark attempted even if it fails

        index_dir = self.config.books_index_dir
        if not index_dir.exists():
            logger.warning(f"Books index not found at {index_dir}. Book RAG disabled.")
            return

        try:
            from llama_index.core import Settings, StorageContext, load_index_from_storage
            from llama_index.embeddings.openai import OpenAIEmbedding

            t0 = time.time()

            # Configure embedding model (must match the index)
            embed_model = OpenAIEmbedding(
                model=self.config.embed_model,
                dimensions=self.config.embed_dimensions,
            )
            Settings.embed_model = embed_model

            # Try FAISS first, fall back to SimpleVectorStore
            try:
                from llama_index.vector_stores.faiss import FaissVectorStore

                vector_store = FaissVectorStore.from_persist_dir(str(index_dir))
                storage_context = StorageContext.from_defaults(
                    vector_store=vector_store, persist_dir=str(index_dir)
                )
                self._books_index = load_index_from_storage(storage_context)
                logger.info(f"Loaded FAISS books index from {index_dir}")
            except Exception:
                # Fallback: SimpleVectorStore (JSON)
                storage_context = StorageContext.from_defaults(persist_dir=str(index_dir))
                self._books_index = load_index_from_storage(storage_context)
                logger.info(f"Loaded SimpleVectorStore books index from {index_dir}")

            node_count = (
                len(self._books_index.docstore.docs)
                if hasattr(self._books_index, "docstore")
                else "?"
            )
            logger.info(
                f"Books index loaded: {node_count} nodes in {time.time() - t0:.1f}s"
            )

        except Exception as e:
            logger.warning(f"Failed to load books index: {e}. Book RAG disabled.")
            self._books_index = None

    def _load_decisions(self) -> None:
        """Initialise the decision ChromaDB store."""
        if self._decisions_loaded:
            return
        self._decisions_loaded = True

        try:
            self._decision_store = DecisionStore(
                persist_dir=self.config.decision_store_dir,
                collection_name=self.config.decision_collection_name,
                embed_model=self.config.embed_model,
                embed_dimensions=self.config.embed_dimensions,
            )
        except Exception as e:
            logger.warning(f"Failed to init decision store: {e}. Decision RAG disabled.")
            self._decision_store = None

    # ── Public API ───────────────────────────────────────────────────────

    @property
    def decision_store(self) -> DecisionStore | None:
        """Access the underlying decision store (for writes)."""
        if not self._decisions_loaded:
            self._load_decisions()
        return self._decision_store

    def search(
        self,
        query: str,
        books_top_k: int | None = None,
        decisions_top_k: int | None = None,
        category_filter: str | None = None,
        decision_filter: dict[str, Any] | None = None,
    ) -> list[RAGResult]:
        """
        Unified search across both stores.

        Args:
            query: Natural-language search query.
            books_top_k: Override books result count (default: config).
            decisions_top_k: Override decisions result count (default: config).
            category_filter: Restrict books to a specific category
                (e.g. "risk_management", "quant_algo").
            decision_filter: ChromaDB where-filter for decision store.

        Returns:
            Merged list of RAGResult, sorted by descending score.
        """
        results: list[RAGResult] = []

        bk = books_top_k or self.config.books_top_k
        dk = decisions_top_k or self.config.decisions_top_k

        # ── Books search ─────────────────────────────────────────────────
        if self.config.enable_books:
            results.extend(self._search_books(query, bk, category_filter))

        # ── Decision store search ────────────────────────────────────────
        if self.config.enable_decisions:
            results.extend(self._search_decisions(query, dk, decision_filter))

        # Sort by score (highest first) and return
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def multi_search(
        self,
        queries: list[str],
        books_top_k: int | None = None,
        decisions_top_k: int | None = None,
        deduplicate: bool = True,
    ) -> list[RAGResult]:
        """
        Run multiple queries and merge/deduplicate results.

        Args:
            queries: List of search queries.
            books_top_k: Per-query books limit.
            decisions_top_k: Per-query decisions limit.
            deduplicate: Remove duplicate chunks across queries.

        Returns:
            Merged, de-duplicated list of RAGResult.
        """
        all_results: list[RAGResult] = []
        seen_texts: set[str] = set()

        for q in queries:
            hits = self.search(q, books_top_k, decisions_top_k)
            for r in hits:
                key = r.text[:200].strip().lower()
                if deduplicate and key in seen_texts:
                    continue
                seen_texts.add(key)
                all_results.append(r)

        all_results.sort(key=lambda r: r.score, reverse=True)
        return all_results

    # ── Internal search helpers ──────────────────────────────────────────

    def _search_books(
        self,
        query: str,
        top_k: int,
        category_filter: str | None = None,
    ) -> list[RAGResult]:
        """Search the books vectorstore via LlamaIndex retriever."""
        if not self.config.enable_books:
            return []

        self._load_books()
        if self._books_index is None:
            return []

        try:
            retriever = self._books_index.as_retriever(similarity_top_k=top_k * 2)
            nodes = retriever.retrieve(query)

            results: list[RAGResult] = []
            for node_with_score in nodes:
                node = node_with_score.node
                meta = dict(node.metadata) if node.metadata else {}

                # Category filter
                if category_filter and meta.get("book_category") != category_filter:
                    continue

                # Score threshold
                score = node_with_score.score or 0.0
                if score < self.config.score_threshold:
                    continue

                results.append(
                    RAGResult(
                        text=node.get_content(),
                        score=score,
                        source="books",
                        metadata=meta,
                    )
                )

            return results[:top_k]

        except Exception as e:
            logger.warning(f"Books search failed: {e}")
            return []

    def _search_decisions(
        self,
        query: str,
        top_k: int,
        where_filter: dict[str, Any] | None = None,
    ) -> list[RAGResult]:
        """Search the decision ChromaDB store."""
        if not self.config.enable_decisions:
            return []

        self._load_decisions()
        if self._decision_store is None:
            return []

        try:
            docs = self._decision_store.query(
                query_text=query,
                top_k=top_k,
                where_filter=where_filter,
            )

            return [
                RAGResult(
                    text=d["text"],
                    score=d.get("score", 0.0),
                    source="decisions",
                    metadata=d.get("metadata", {}),
                )
                for d in docs
            ]

        except Exception as e:
            logger.warning(f"Decision search failed: {e}")
            return []
