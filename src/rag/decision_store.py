"""
Decision trace store backed by JSON + numpy cosine similarity.

Stores and retrieves portfolio decision memos, agent outputs, regime
classifications, and backtest outcomes so that LLM agents have "memory"
of what worked and what didn't in similar market conditions.

Uses a simple JSON file for persistence and numpy for brute-force cosine
similarity search.  This avoids ChromaDB which has native-code segfault
issues on certain Windows/Anaconda environments and keeps the dependency
footprint minimal for the small number of documents we expect (hundreds,
not millions).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger


class DecisionStore:
    """
    Persistent JSON-backed store for decision traces and agent memos.

    Each document is a decision record with:
    - text: human-readable summary of the decision
    - metadata: structured fields (date, regime, etc.)
    - embedding: computed via the OpenAI API

    Data is saved to ``{persist_dir}/{collection_name}.json``.
    """

    def __init__(
        self,
        persist_dir: str | Path = "data/rag/decisions",
        collection_name: str = "decision_traces",
        embed_model: str = "text-embedding-3-large",
        embed_dimensions: int = 1536,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.embed_model = embed_model
        self.embed_dimensions = embed_dimensions

        self._store_path = self.persist_dir / f"{collection_name}.json"
        self._docs: list[dict[str, Any]] = []  # {id, text, metadata, embedding}
        self._loaded = False

    # ── Embedding helper ─────────────────────────────────────────────────

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Compute embeddings via direct httpx call to OpenAI API.

        Uses raw httpx to avoid aiohttp SSL segfault that can occur when
        using the openai SDK inside certain Windows/Anaconda environments.
        """
        import os
        import httpx

        api_key = os.environ.get("OPENAI_API_KEY", "")

        response = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "input": texts,
                "model": self.embed_model,
                "dimensions": self.embed_dimensions,
            },
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        return [item["embedding"] for item in data["data"]]

    # ── Persistence ──────────────────────────────────────────────────────

    def _load(self) -> None:
        """Load documents from JSON file (once)."""
        if self._loaded:
            return
        self._loaded = True

        if self._store_path.exists():
            try:
                with open(self._store_path, "r") as f:
                    self._docs = json.load(f)
                logger.info(
                    f"Decision store loaded: {len(self._docs)} documents "
                    f"from {self._store_path}"
                )
            except (json.JSONDecodeError, OSError) as e:
                logger.warning(f"Failed to load decision store: {e}")
                self._docs = []
        else:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._docs = []
            logger.info(
                f"Decision store created (empty) at {self._store_path}"
            )

    def _save(self) -> None:
        """Persist documents to JSON file."""
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        with open(self._store_path, "w") as f:
            json.dump(self._docs, f)

    # ── Compatibility alias ──────────────────────────────────────────────

    def _ensure_client(self) -> None:
        """Alias kept for API compatibility with callers."""
        self._load()

    # ── Public API ───────────────────────────────────────────────────────

    def add_decision(
        self,
        date: str | datetime,
        tickers: list[str],
        weights: dict[str, float],
        regime: str = "unknown",
        forecasts: dict[str, float] | None = None,
        agent_rationale: str = "",
        performance_result: dict[str, float] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Store a single decision trace.

        Args:
            date: Rebalance date.
            tickers: Assets in the universe.
            weights: Portfolio weights assigned.
            regime: Regime label at decision time.
            forecasts: Expected return per asset.
            agent_rationale: Text rationale from agents.
            performance_result: Realised metrics (sharpe, return, etc.).
            extra_metadata: Arbitrary extra metadata.

        Returns:
            Document ID.
        """
        self._load()

        date_str = (
            date.strftime("%Y-%m-%d") if isinstance(date, datetime) else str(date)
        )

        # Build a rich text representation for embedding
        lines = [
            f"Portfolio rebalance on {date_str}.",
            f"Regime: {regime}.",
            f"Assets: {', '.join(tickers)}.",
        ]

        # Top holdings
        sorted_w = sorted(weights.items(), key=lambda x: -x[1])
        top = [f"{t} {w:.1%}" for t, w in sorted_w if w > 0.01][:5]
        lines.append(f"Top holdings: {', '.join(top)}.")

        if forecasts:
            best = max(forecasts, key=forecasts.get)  # type: ignore[arg-type]
            worst = min(forecasts, key=forecasts.get)  # type: ignore[arg-type]
            lines.append(
                f"Highest forecast: {best} ({forecasts[best]:.2%}). "
                f"Lowest: {worst} ({forecasts[worst]:.2%})."
            )

        if agent_rationale:
            lines.append(f"Agent rationale: {agent_rationale[:500]}")

        if performance_result:
            perf_parts = [
                f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                for k, v in performance_result.items()
            ]
            lines.append(f"Realised performance: {', '.join(perf_parts)}.")

        text = "\n".join(lines)

        # Metadata
        metadata: dict[str, Any] = {
            "type": "decision",
            "date": date_str,
            "regime": regime,
            "n_assets": len(tickers),
            "top_holding": sorted_w[0][0] if sorted_w else "",
            "top_weight": float(sorted_w[0][1]) if sorted_w else 0.0,
        }

        if performance_result:
            for k, v in performance_result.items():
                metadata[f"perf_{k}"] = float(v) if isinstance(v, (int, float)) else str(v)

        if extra_metadata:
            for k, v in extra_metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    metadata[k] = v

        # Deterministic ID from date + content hash
        doc_id = f"dec_{date_str}_{hashlib.md5(text.encode()).hexdigest()[:8]}"

        # Compute embedding
        embedding = self._embed([text])[0]

        # Upsert: remove existing doc with same ID, then append
        self._docs = [d for d in self._docs if d["id"] != doc_id]
        self._docs.append({
            "id": doc_id,
            "text": text,
            "metadata": metadata,
            "embedding": embedding,
        })

        self._save()
        logger.debug(f"Decision stored: {doc_id} ({len(text)} chars)")
        return doc_id

    def add_agent_memo(
        self,
        date: str | datetime,
        agent_name: str,
        memo_text: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Store an agent-generated memo (market context, risk analysis, etc.).

        Args:
            date: Date of the memo.
            agent_name: Name of the agent that produced it.
            memo_text: Full memo text.
            metadata: Optional extra metadata.

        Returns:
            Document ID.
        """
        self._load()

        date_str = (
            date.strftime("%Y-%m-%d") if isinstance(date, datetime) else str(date)
        )

        meta: dict[str, Any] = {
            "type": "agent_memo",
            "date": date_str,
            "agent_name": agent_name,
        }
        if metadata:
            for k, v in metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    meta[k] = v

        capped_text = memo_text[:5000]
        doc_id = (
            f"memo_{agent_name}_{date_str}_"
            f"{hashlib.md5(capped_text.encode()).hexdigest()[:8]}"
        )

        embedding = self._embed([capped_text])[0]

        self._docs = [d for d in self._docs if d["id"] != doc_id]
        self._docs.append({
            "id": doc_id,
            "text": capped_text,
            "metadata": meta,
            "embedding": embedding,
        })

        self._save()
        logger.debug(f"Agent memo stored: {doc_id}")
        return doc_id

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        where_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant decisions/memos via cosine similarity.

        Args:
            query_text: Search query.
            top_k: Number of results.
            where_filter: Simple metadata filter (e.g. ``{"regime": "crisis"}``).

        Returns:
            List of dicts with ``text``, ``metadata``, ``score``, ``id``.
        """
        self._load()

        if not self._docs:
            return []

        # Filter by metadata if requested
        candidates = self._docs
        if where_filter:
            candidates = [
                d for d in candidates
                if all(d["metadata"].get(k) == v for k, v in where_filter.items())
            ]
        if not candidates:
            return []

        # Compute query embedding
        try:
            query_emb = np.array(self._embed([query_text])[0], dtype=np.float32)
        except Exception as e:
            logger.warning(f"Decision store query embedding failed: {e}")
            return []

        # Build matrix and compute cosine similarity
        doc_embs = np.array(
            [d["embedding"] for d in candidates], dtype=np.float32
        )

        norms = np.linalg.norm(doc_embs, axis=1)
        query_norm = np.linalg.norm(query_emb)
        if query_norm < 1e-10:
            return []

        similarities = doc_embs @ query_emb / (norms * query_norm + 1e-10)

        # Top-k
        k = min(top_k, len(candidates))
        top_indices = np.argsort(similarities)[::-1][:k]

        results: list[dict[str, Any]] = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score <= 0:
                continue
            doc = candidates[idx]
            results.append({
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": score,
                "id": doc["id"],
            })

        return results

    def count(self) -> int:
        """Return the number of stored documents."""
        self._load()
        return len(self._docs)

    def add_agent_feedback(
        self,
        date: str | datetime,
        tickers: list[str],
        weights: dict[str, float],
        regime: str = "unknown",
        agent_outputs: dict[str, Any] | None = None,
        realized_return: float | None = None,
        realized_sharpe: float | None = None,
        constraint_overrides_applied: list[dict[str, Any]] | None = None,
    ) -> str:
        """
        Convenience wrapper: store agent analysis + realised outcome.
        
        Captures the feedback loop: what agents recommended,
        what constraints were applied, and how the portfolio performed.
        
        Args:
            date: Rebalance date.
            tickers: Assets in universe.
            weights: Portfolio weights.
            regime: Regime label.
            agent_outputs: Full agent_outputs_dict from orchestrator.
            realized_return: Realized return for the period.
            realized_sharpe: Realized Sharpe for the period (if available).
            constraint_overrides_applied: Overrides that were actually applied.
            
        Returns:
            Document ID.
        """
        # Build agent rationale from outputs
        rationale_parts = []
        if agent_outputs:
            summary = agent_outputs.get("summary", "")
            if summary:
                rationale_parts.append(summary[:300])
            
            # LLM orchestrator executive summary
            llm_orch = agent_outputs.get("llm_orchestrator", {})
            if llm_orch.get("executive_summary"):
                rationale_parts.append(f"LLM: {llm_orch['executive_summary'][:200]}")
        
        if constraint_overrides_applied:
            override_strs = [
                f"{o['constraint_name']}: {o.get('current_value','?')}→{o.get('suggested_value','?')}"
                for o in constraint_overrides_applied[:5]
            ]
            rationale_parts.append(f"Overrides applied: {', '.join(override_strs)}")
        
        agent_rationale = " | ".join(rationale_parts) if rationale_parts else ""
        
        # Build performance result
        perf: dict[str, float] = {}
        if realized_return is not None:
            perf["period_return"] = realized_return
        if realized_sharpe is not None:
            perf["period_sharpe"] = realized_sharpe
        
        return self.add_decision(
            date=date,
            tickers=tickers,
            weights=weights,
            regime=regime,
            agent_rationale=agent_rationale,
            performance_result=perf if perf else None,
            extra_metadata={
                "has_agent_feedback": True,
                "n_overrides_applied": len(constraint_overrides_applied) if constraint_overrides_applied else 0,
            },
        )

    def get_recent(self, n: int = 10) -> list[dict[str, Any]]:
        """
        Get the *n* most recently added documents (by date metadata).

        Returns:
            List of dicts with ``document``, ``metadata``, ``id``.
        """
        self._load()

        docs = sorted(
            self._docs,
            key=lambda d: d.get("metadata", {}).get("date", ""),
            reverse=True,
        )[:n]

        return [
            {
                "document": d["text"],
                "metadata": d["metadata"],
                "id": d["id"],
            }
            for d in docs
        ]
