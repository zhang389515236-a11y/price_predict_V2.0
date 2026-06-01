"""RAG module - MySQL/Redis cache + Milvus/ES hybrid retrieval.

Architecture:
- pg_store (renamed): MySQL + Redis cache for high-frequency Q&A pairs
- es_store: Milvus vector store (BGE-M3, parent-child chunks) + ES BM25 keyword search
- retriever: Intent recognition → Strategy routing → Hybrid retrieval → BGE-Reranker

Indexing (offline):
  OCR文档识别 → 父块(200 token) → 子块(50 token, 存parent_id)
  → BGE-M3向量化子块 → Milvus
  → 父块文本 → Elasticsearch BM25

Retrieval (online):
  Query → Redis/MySQL缓存 → 意图识别 → 策略路由(改写/分解/HyDE)
  → 混合双路召回(Milvus+BM25) → RRF融合 → BGE-Reranker精排 → Top-K
"""

from src.rag.retriever import RAGRetriever, retrieve
from src.rag.pg_store import QACacheLayer

__all__ = ["RAGRetriever", "retrieve", "QACacheLayer"]
