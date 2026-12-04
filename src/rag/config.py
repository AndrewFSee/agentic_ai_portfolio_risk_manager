"""
RAG configuration.

Centralises paths, embedding model settings, and retrieval parameters
for both the books vectorstore and the decision ChromaDB store.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RAGConfig:
    """
    Configuration for the RAG retrieval system.

    Attributes:
        books_index_dir: Path to the LlamaIndex vectorstore directory
            (default: the agentic_ai_trader project's pre-built index).
        decision_store_dir: Path to the ChromaDB persistent directory
            for decision traces and agent memos.
        embed_model: OpenAI embedding model name.
        embed_dimensions: Embedding vector dimensionality
            (1536 = Matryoshka reduction of text-embedding-3-large).
        books_top_k: Number of book chunks to retrieve per query.
        decisions_top_k: Number of decision-trace chunks to retrieve.
        score_threshold: Minimum similarity score for inclusion.
        book_categories: Categories to include (None = all).
        enabled: Master switch for RAG.
    """

    # ── Books vectorstore ────────────────────────────────────────────────
    books_index_dir: str | Path = (
        Path(__file__).resolve().parents[3] / "agentic_ai_trader" / "db" / "vectorstore"
    )

    # ── Decision store ───────────────────────────────────────────────────
    decision_store_dir: str | Path = Path("data/rag/decisions")
    decision_collection_name: str = "decision_traces"

    # ── Embedding settings (must match the books index) ──────────────────
    embed_model: str = "text-embedding-3-large"
    embed_dimensions: int = 1536

    # ── Retrieval parameters ─────────────────────────────────────────────
    books_top_k: int = 4
    decisions_top_k: int = 3
    score_threshold: float = 0.25
    book_categories: list[str] | None = None  # None = all categories

    # ── Feature flags ────────────────────────────────────────────────────
    enabled: bool = True
    enable_books: bool = True
    enable_decisions: bool = True

    def __post_init__(self) -> None:
        self.books_index_dir = Path(self.books_index_dir)
        self.decision_store_dir = Path(self.decision_store_dir)
