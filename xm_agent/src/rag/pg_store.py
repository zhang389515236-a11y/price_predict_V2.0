"""Cache layer for RAG - MySQL for Q&A pairs + Redis for high-frequency cache.

Architecture:
- MySQL: Persistent storage for curated Q&A pairs (FAQ knowledge base)
- Redis: Hot cache layer for high-frequency queries (LRU eviction)
- Hit flow: Query → Redis lookup → MySQL lookup → cache miss → enter retrieval pipeline
"""

import json
import hashlib
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

from loguru import logger

from src.config.loader import get_str_env, get_int_env


@dataclass
class CachedQA:
    """A cached question-answer pair."""

    question: str
    answer: str
    category: str = ""
    hit_count: int = 0
    confidence: float = 1.0


class RedisCache:
    """Redis-based hot cache for high-frequency Q&A pairs.

    Uses semantic hash + exact match for cache lookup.
    Supports TTL-based expiration and LRU eviction.
    """

    def __init__(self):
        self.redis_host = get_str_env("REDIS_HOST", "localhost")
        self.redis_port = get_int_env("REDIS_PORT", 6379)
        self.redis_db = get_int_env("REDIS_DB", 0)
        self.redis_password = get_str_env("REDIS_PASSWORD", "")
        self.cache_ttl = get_int_env("RAG_CACHE_TTL", 3600)  # 1 hour default
        self.cache_prefix = "rag:qa:"
        self._client = None

    async def _get_client(self):
        """Lazy-initialize async Redis client."""
        if self._client is None:
            try:
                import redis.asyncio as aioredis

                self._client = aioredis.Redis(
                    host=self.redis_host,
                    port=self.redis_port,
                    db=self.redis_db,
                    password=self.redis_password or None,
                    decode_responses=True,
                )
                logger.info(f"Redis connected: {self.redis_host}:{self.redis_port}")
            except Exception as e:
                logger.error(f"Failed to connect Redis: {e}")
                raise
        return self._client

    def _make_cache_key(self, query: str) -> str:
        """Generate cache key from query using MD5 hash."""
        normalized = query.strip().lower()
        query_hash = hashlib.md5(normalized.encode("utf-8")).hexdigest()
        return f"{self.cache_prefix}{query_hash}"

    async def get(self, query: str) -> Optional[CachedQA]:
        """Lookup cached answer for a query.

        Args:
            query: User question

        Returns:
            CachedQA if hit, None if miss
        """
        client = await self._get_client()
        key = self._make_cache_key(query)

        try:
            data = await client.get(key)
            if data:
                obj = json.loads(data)
                # Increment hit count
                obj["hit_count"] = obj.get("hit_count", 0) + 1
                await client.setex(key, self.cache_ttl, json.dumps(obj, ensure_ascii=False))
                logger.debug(f"Cache HIT: '{query[:50]}', hits={obj['hit_count']}")
                return CachedQA(**obj)
            return None
        except Exception as e:
            logger.warning(f"Redis get error: {e}")
            return None

    async def set(self, query: str, answer: str, category: str = "", confidence: float = 1.0):
        """Cache a Q&A pair.

        Args:
            query: User question
            answer: Answer text
            category: Optional category tag
            confidence: Answer confidence score
        """
        client = await self._get_client()
        key = self._make_cache_key(query)

        data = {
            "question": query,
            "answer": answer,
            "category": category,
            "hit_count": 1,
            "confidence": confidence,
        }

        try:
            await client.setex(key, self.cache_ttl, json.dumps(data, ensure_ascii=False))
            logger.debug(f"Cache SET: '{query[:50]}'")
        except Exception as e:
            logger.warning(f"Redis set error: {e}")

    async def invalidate(self, query: str):
        """Remove a cached entry."""
        client = await self._get_client()
        key = self._make_cache_key(query)
        await client.delete(key)

    async def close(self):
        """Close Redis connection."""
        if self._client:
            await self._client.close()
            self._client = None


class MySQLQAStore:
    """MySQL-based persistent store for curated Q&A knowledge base.

    Stores high-quality Q&A pairs that are frequently asked.
    Supports fuzzy matching and category-based lookup.
    """

    def __init__(self):
        self.db_host = get_str_env("MYSQL_HOST", "localhost")
        self.db_port = get_int_env("MYSQL_PORT", 3306)
        self.db_name = get_str_env("MYSQL_DB", "rag_knowledge")
        self.db_user = get_str_env("MYSQL_USER", "root")
        self.db_password = get_str_env("MYSQL_PASSWORD", "")
        self._pool = None

    async def _get_pool(self):
        """Lazy-initialize connection pool."""
        if self._pool is None:
            try:
                import aiomysql

                self._pool = await aiomysql.create_pool(
                    host=self.db_host,
                    port=self.db_port,
                    db=self.db_name,
                    user=self.db_user,
                    password=self.db_password,
                    minsize=2,
                    maxsize=10,
                    charset="utf8mb4",
                    autocommit=True,
                )
                logger.info(f"MySQL pool created: {self.db_host}:{self.db_port}/{self.db_name}")
            except Exception as e:
                logger.error(f"Failed to create MySQL pool: {e}")
                raise
        return self._pool

    async def init_tables(self):
        """Create FAQ tables if not exist."""
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute("""
                    CREATE TABLE IF NOT EXISTS faq_pairs (
                        id INT AUTO_INCREMENT PRIMARY KEY,
                        question VARCHAR(512) NOT NULL,
                        answer TEXT NOT NULL,
                        category VARCHAR(64) DEFAULT '',
                        keywords VARCHAR(256) DEFAULT '',
                        hit_count INT DEFAULT 0,
                        confidence FLOAT DEFAULT 1.0,
                        is_active TINYINT DEFAULT 1,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                        INDEX idx_category (category),
                        INDEX idx_active (is_active),
                        FULLTEXT INDEX idx_question (question) WITH PARSER ngram
                    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
                """)
                logger.info("FAQ tables initialized")

    async def search(self, query: str, top_k: int = 3, threshold: float = 0.8) -> List[CachedQA]:
        """Search FAQ pairs using MySQL fulltext match.

        Args:
            query: User question
            top_k: Max results
            threshold: Minimum match score (0-1)

        Returns:
            List of matching CachedQA
        """
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.cursor(aiomysql.DictCursor) as cur:
                await cur.execute(
                    """
                    SELECT question, answer, category, hit_count, confidence,
                           MATCH(question) AGAINST(%s IN NATURAL LANGUAGE MODE) AS score
                    FROM faq_pairs
                    WHERE is_active = 1
                      AND MATCH(question) AGAINST(%s IN NATURAL LANGUAGE MODE) > 0
                    ORDER BY score DESC
                    LIMIT %s
                    """,
                    (query, query, top_k),
                )
                rows = await cur.fetchall()

                results = []
                for row in rows:
                    if row["score"] >= threshold:
                        results.append(
                            CachedQA(
                                question=row["question"],
                                answer=row["answer"],
                                category=row["category"],
                                hit_count=row["hit_count"],
                                confidence=row["confidence"],
                            )
                        )
                        # Update hit count
                        await cur.execute(
                            "UPDATE faq_pairs SET hit_count = hit_count + 1 WHERE question = %s",
                            (row["question"],),
                        )

                return results

    async def add_pair(self, question: str, answer: str, category: str = "", keywords: str = ""):
        """Add a new Q&A pair to the FAQ store."""
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO faq_pairs (question, answer, category, keywords)
                    VALUES (%s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE answer = VALUES(answer), updated_at = NOW()
                    """,
                    (question, answer, category, keywords),
                )

    async def close(self):
        """Close MySQL connection pool."""
        if self._pool:
            self._pool.close()
            await self._pool.wait_closed()
            self._pool = None


class QACacheLayer:
    """Unified cache layer combining Redis (hot) + MySQL (warm).

    Lookup order:
    1. Redis (hot cache, sub-ms latency)
    2. MySQL fulltext (warm cache, ms latency)
    3. Miss → enter full retrieval pipeline
    """

    def __init__(self):
        self.redis = RedisCache()
        self.mysql = MySQLQAStore()

    async def lookup(self, query: str) -> Optional[CachedQA]:
        """Two-level cache lookup.

        Returns:
            CachedQA if found in either layer, None if full miss
        """
        # Level 1: Redis hot cache
        cached = await self.redis.get(query)
        if cached:
            logger.info(f"QA Cache L1 HIT (Redis): '{query[:50]}'")
            return cached

        # Level 2: MySQL FAQ store
        mysql_results = await self.mysql.search(query, top_k=1)
        if mysql_results:
            hit = mysql_results[0]
            # Promote to Redis for next time
            await self.redis.set(query, hit.answer, hit.category, hit.confidence)
            logger.info(f"QA Cache L2 HIT (MySQL): '{query[:50]}'")
            return hit

        logger.debug(f"QA Cache MISS: '{query[:50]}'")
        return None

    async def store(self, query: str, answer: str, category: str = ""):
        """Store a Q&A pair to both layers."""
        await self.redis.set(query, answer, category)
        await self.mysql.add_pair(query, answer, category)

    async def close(self):
        """Close all connections."""
        await self.redis.close()
        await self.mysql.close()
