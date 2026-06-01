"""Milvus vector store + Elasticsearch BM25 for hybrid retrieval.

Architecture:
- Milvus: Dense vector search (BGE-M3 embeddings, cosine similarity)
  - Parent-child chunk design: child chunks (50 tokens) store parent_id
  - Search on child chunks → retrieve parent chunks (200 tokens) for context
- Elasticsearch: BM25 keyword search (IK analyzer for Chinese)
- Hybrid: Vector + BM25 dual-path recall with RRF fusion

Indexing pipeline (offline):
  OCR识别文档 → 切父块(200 token) → 切子块(50 token, 存parent_id)
  → BGE-M3向量化子块 → 存入Milvus
  → 父块文本存入ES(BM25索引)
"""

import asyncio
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

from loguru import logger

from src.config.loader import get_str_env, get_int_env


@dataclass
class ChunkRecord:
    """A chunk record with parent-child relationship."""

    chunk_id: str
    parent_id: str          # Parent chunk ID (child → parent mapping)
    content: str            # Text content
    chunk_type: str = "child"  # "parent" or "child"
    doc_id: str = ""
    source: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """A single search result from retrieval."""

    chunk_id: str
    content: str
    score: float
    parent_content: str = ""  # Parent chunk content (richer context)
    source: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class MilvusVectorStore:
    """Milvus-based vector store for BGE-M3 embeddings.

    Schema:
    - child_chunk_id (VARCHAR, primary key)
    - parent_id (VARCHAR, for parent-child lookup)
    - embedding (FLOAT_VECTOR, dim=1024 for BGE-M3)
    - content (VARCHAR, child chunk text)
    - doc_id (VARCHAR)
    - source (VARCHAR)

    Design:
    - Only child chunks (50 tokens) are vectorized and stored
    - On retrieval hit, fetch parent chunk (200 tokens) for richer context
    """

    def __init__(self):
        self.host = get_str_env("MILVUS_HOST", "localhost")
        self.port = get_int_env("MILVUS_PORT", 19530)
        self.collection_name = get_str_env("MILVUS_COLLECTION", "chip_knowledge_chunks")
        self.vector_dim = get_int_env("MILVUS_VECTOR_DIM", 1024)  # BGE-M3 dimension
        self._collection = None
        self._connected = False

    def _connect(self):
        """Connect to Milvus server."""
        if not self._connected:
            from pymilvus import connections

            connections.connect(
                alias="default",
                host=self.host,
                port=self.port,
            )
            self._connected = True
            logger.info(f"Milvus connected: {self.host}:{self.port}")

    def _get_collection(self):
        """Get or create Milvus collection."""
        if self._collection is None:
            self._connect()
            from pymilvus import Collection, CollectionSchema, FieldSchema, DataType

            # Check if collection exists
            from pymilvus import utility

            if utility.has_collection(self.collection_name):
                self._collection = Collection(self.collection_name)
                self._collection.load()
            else:
                # Create collection with parent-child schema
                fields = [
                    FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=64, is_primary=True),
                    FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=64),
                    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.vector_dim),
                    FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=512),
                    FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),
                    FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=256),
                ]
                schema = CollectionSchema(fields, description="Child chunks with BGE-M3 embeddings")
                self._collection = Collection(self.collection_name, schema)

                # Create IVF_FLAT index for embedding field
                index_params = {
                    "metric_type": "COSINE",
                    "index_type": "IVF_FLAT",
                    "params": {"nlist": 1024},
                }
                self._collection.create_index("embedding", index_params)
                self._collection.load()
                logger.info(f"Milvus collection '{self.collection_name}' created")

        return self._collection

    async def insert_child_chunks(
        self,
        chunk_ids: List[str],
        parent_ids: List[str],
        embeddings: List[List[float]],
        contents: List[str],
        doc_ids: List[str],
        sources: List[str],
    ) -> int:
        """Batch insert child chunks with embeddings.

        Args:
            chunk_ids: Child chunk IDs
            parent_ids: Corresponding parent chunk IDs
            embeddings: BGE-M3 vectors (dim=1024)
            contents: Child chunk texts (50 tokens each)
            doc_ids: Document IDs
            sources: Source identifiers

        Returns:
            Number of inserted records
        """
        collection = self._get_collection()

        data = [
            chunk_ids,
            parent_ids,
            embeddings,
            contents,
            doc_ids,
            sources,
        ]

        result = collection.insert(data)
        collection.flush()
        count = result.insert_count
        logger.info(f"Inserted {count} child chunks to Milvus")
        return count

    async def vector_search(
        self,
        query_embedding: List[float],
        top_k: int = 20,
        source_filter: Optional[str] = None,
    ) -> List[SearchResult]:
        """Search child chunks by vector similarity.

        Args:
            query_embedding: BGE-M3 query vector
            top_k: Number of results
            source_filter: Optional filter by source

        Returns:
            List of SearchResult with child content and parent_id
        """
        collection = self._get_collection()

        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 128},
        }

        expr = f'source == "{source_filter}"' if source_filter else None

        results = collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["chunk_id", "parent_id", "content", "doc_id", "source"],
        )

        search_results = []
        for hits in results:
            for hit in hits:
                search_results.append(
                    SearchResult(
                        chunk_id=hit.entity.get("chunk_id"),
                        content=hit.entity.get("content", ""),
                        score=hit.score,
                        source=hit.entity.get("source", ""),
                        metadata={"parent_id": hit.entity.get("parent_id", ""), "doc_id": hit.entity.get("doc_id", "")},
                    )
                )

        logger.debug(f"Milvus vector search returned {len(search_results)} results")
        return search_results

    async def get_parent_chunks(self, parent_ids: List[str]) -> Dict[str, str]:
        """Retrieve parent chunk contents by IDs.

        Child-to-parent expansion: after finding relevant child chunks,
        retrieve their parent chunks for richer context.

        Args:
            parent_ids: List of parent chunk IDs

        Returns:
            Dict mapping parent_id → parent content
        """
        if not parent_ids:
            return {}

        collection = self._get_collection()
        unique_ids = list(set(parent_ids))

        # Query parent chunks from a separate parent collection or same collection
        # Here we assume parents are stored in a separate collection
        from pymilvus import Collection, utility

        parent_collection_name = f"{self.collection_name}_parents"
        if not utility.has_collection(parent_collection_name):
            logger.warning(f"Parent collection '{parent_collection_name}' not found")
            return {}

        parent_collection = Collection(parent_collection_name)
        parent_collection.load()

        expr = f'chunk_id in {unique_ids}'
        results = parent_collection.query(
            expr=expr,
            output_fields=["chunk_id", "content"],
        )

        parent_map = {}
        for r in results:
            parent_map[r["chunk_id"]] = r["content"]

        logger.debug(f"Retrieved {len(parent_map)} parent chunks")
        return parent_map

    def close(self):
        """Disconnect from Milvus."""
        if self._connected:
            from pymilvus import connections

            connections.disconnect("default")
            self._connected = False
            self._collection = None
            logger.info("Milvus disconnected")


class ElasticsearchBM25:
    """Elasticsearch BM25 keyword search (second retrieval path).

    Stores parent chunk text with IK Chinese analyzer for keyword matching.
    Complements Milvus vector search for terms that need exact keyword match.
    """

    def __init__(self):
        self.es_url = get_str_env("ES_URL", "http://localhost:9200")
        self.index_name = get_str_env("ES_INDEX", "chip_knowledge")
        self.username = get_str_env("ES_USERNAME", "")
        self.password = get_str_env("ES_PASSWORD", "")
        self._client = None

    async def _get_client(self):
        """Lazy-initialize async Elasticsearch client."""
        if self._client is None:
            from elasticsearch import AsyncElasticsearch

            kwargs = {
                "hosts": [self.es_url],
                "request_timeout": 30,
                "retry_on_timeout": True,
                "max_retries": 3,
            }
            if self.username and self.password:
                kwargs["basic_auth"] = (self.username, self.password)

            self._client = AsyncElasticsearch(**kwargs)
            logger.info(f"Elasticsearch connected: {self.es_url}")
        return self._client

    async def init_index(self):
        """Create ES index with IK analyzer for Chinese BM25 search."""
        client = await self._get_client()
        exists = await client.indices.exists(index=self.index_name)
        if exists:
            return

        mapping = {
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "analysis": {
                    "analyzer": {
                        "ik_smart_analyzer": {"type": "custom", "tokenizer": "ik_smart"},
                        "ik_max_analyzer": {"type": "custom", "tokenizer": "ik_max_word"},
                    }
                },
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "content": {
                        "type": "text",
                        "analyzer": "ik_max_analyzer",
                        "search_analyzer": "ik_smart_analyzer",
                    },
                    "source": {"type": "keyword"},
                }
            },
        }
        await client.indices.create(index=self.index_name, body=mapping)
        logger.info(f"ES index '{self.index_name}' created with IK analyzer")

    async def bm25_search(
        self,
        query: str,
        top_k: int = 20,
        source_filter: Optional[str] = None,
    ) -> List[SearchResult]:
        """BM25 keyword search.

        Args:
            query: Search text
            top_k: Number of results
            source_filter: Optional source filter
        """
        client = await self._get_client()

        body = {
            "query": {
                "bool": {
                    "must": [{"match": {"content": {"query": query, "analyzer": "ik_smart_analyzer"}}}]
                }
            },
            "size": top_k,
        }
        if source_filter:
            body["query"]["bool"]["filter"] = [{"term": {"source": source_filter}}]

        response = await client.search(index=self.index_name, body=body)
        hits = response["hits"]["hits"]

        results = []
        for hit in hits:
            src = hit["_source"]
            results.append(
                SearchResult(
                    chunk_id=src.get("chunk_id", hit["_id"]),
                    content=src.get("content", ""),
                    score=hit["_score"],
                    source=src.get("source", ""),
                )
            )
        logger.debug(f"BM25 search returned {len(results)} results")
        return results

    async def close(self):
        """Close ES client."""
        if self._client:
            await self._client.close()
            self._client = None


class HybridRetrieval:
    """Hybrid dual-path retrieval: Milvus vector + ES BM25 with RRF fusion.

    Two paths run in parallel:
    1. Milvus: BGE-M3 embedding → cosine similarity on child chunks → parent expansion
    2. ES: BM25 keyword match on parent chunks

    Results are fused using Reciprocal Rank Fusion (RRF).
    """

    def __init__(self):
        self.milvus = MilvusVectorStore()
        self.es = ElasticsearchBM25()
        self.bm25_weight = float(get_str_env("RAG_BM25_WEIGHT", "0.3"))
        self.vector_weight = float(get_str_env("RAG_VECTOR_WEIGHT", "0.7"))

    async def search(
        self,
        query: str,
        query_embedding: List[float],
        top_k: int = 20,
        source_filter: Optional[str] = None,
    ) -> List[SearchResult]:
        """Execute hybrid dual-path recall.

        Args:
            query: Text query for BM25 path
            query_embedding: BGE-M3 vector for Milvus path
            top_k: Final number of results after fusion
            source_filter: Optional source filter

        Returns:
            Fused and sorted SearchResult list
        """
        # Parallel execution of both paths
        vector_results, bm25_results = await asyncio.gather(
            self.milvus.vector_search(query_embedding, top_k=top_k * 2, source_filter=source_filter),
            self.es.bm25_search(query, top_k=top_k * 2, source_filter=source_filter),
        )

        # Parent chunk expansion for vector results (child → parent)
        parent_ids = [r.metadata.get("parent_id", "") for r in vector_results if r.metadata.get("parent_id")]
        parent_map = await self.milvus.get_parent_chunks(parent_ids)

        # Attach parent content to vector results
        for result in vector_results:
            pid = result.metadata.get("parent_id", "")
            if pid in parent_map:
                result.parent_content = parent_map[pid]

        # RRF fusion
        rrf_k = 60
        scores: Dict[str, float] = {}
        content_map: Dict[str, SearchResult] = {}

        for rank, result in enumerate(vector_results):
            # Use parent_id as key for deduplication (multiple children → same parent)
            key = result.metadata.get("parent_id", result.chunk_id)
            rrf_score = self.vector_weight * (1.0 / (rrf_k + rank + 1))
            scores[key] = scores.get(key, 0) + rrf_score
            if key not in content_map:
                # Prefer parent content for final output
                result.content = result.parent_content or result.content
                content_map[key] = result

        for rank, result in enumerate(bm25_results):
            key = result.chunk_id
            rrf_score = self.bm25_weight * (1.0 / (rrf_k + rank + 1))
            scores[key] = scores.get(key, 0) + rrf_score
            if key not in content_map:
                content_map[key] = result

        # Sort by fused score
        sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        results = []
        for key in sorted_keys[:top_k]:
            result = content_map[key]
            result.score = scores[key]
            results.append(result)

        logger.info(
            f"Hybrid retrieval: Vector={len(vector_results)}, BM25={len(bm25_results)}, "
            f"Fused={len(results)}"
        )
        return results

    async def close(self):
        """Close all connections."""
        self.milvus.close()
        await self.es.close()
