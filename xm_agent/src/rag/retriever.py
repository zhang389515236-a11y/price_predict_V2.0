"""Unified RAG Retriever with intent recognition and strategy routing.

Pipeline:
1. Cache check: Redis/MySQL high-frequency Q&A lookup
2. Intent recognition: LLM classifies casual vs professional question
3. Strategy routing: Query rewrite / Sub-query decomposition / HyDE
4. Hybrid retrieval: Milvus vector + ES BM25 dual-path recall with RRF
5. Reranking: BGE-Reranker-large precision scoring
6. Generation: QLoRA fine-tuned Qwen2.5-14B
"""

import asyncio
from typing import List, Optional, Dict, Any, Literal
from dataclasses import dataclass, field
from enum import Enum

from loguru import logger

from src.config.loader import get_str_env, get_int_env
from src.llms.llm import get_llm_by_type
from src.rag.es_store import HybridRetrieval, SearchResult
from src.rag.pg_store import QACacheLayer
from src.common.langfuse_callback import get_langfuse_client


class IntentType(str, Enum):
    CASUAL = "casual"
    PROFESSIONAL = "professional"


@dataclass
class RetrievalResult:
    content: str
    score: float
    chunk_id: str = ""
    source: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryStrategy:
    strategy_type: str
    queries: List[str]
    hyde_doc: str = ""


class BGEM3Embedding:
    """BGE-M3 embedding model (supports local or API)."""

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self.model_name = model_name
        self._model = None
        self._use_api = bool(get_str_env("EMBEDDING_API_URL", ""))

    async def embed_query(self, text: str) -> List[float]:
        if self._use_api:
            return await self._embed_via_api(text)
        return self._embed_local(text)

    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self._use_api:
            return await asyncio.gather(*[self._embed_via_api(t) for t in texts])
        return [self._embed_local(t) for t in texts]

    def _embed_local(self, text: str) -> List[float]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            logger.info(f"Loaded BGE-M3 model: {self.model_name}")
        embedding = self._model.encode(text, normalize_embeddings=True)
        return embedding.tolist()

    async def _embed_via_api(self, text: str) -> List[float]:
        import httpx
        api_url = get_str_env("EMBEDDING_API_URL")
        api_key = get_str_env("EMBEDDING_API_KEY", "")
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                api_url,
                json={"input": text, "model": self.model_name},
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["data"][0]["embedding"]


class BGEReranker:
    """BGE-Reranker-large for precision reranking."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-large"):
        self.model_name = model_name
        self._model = None
        self._use_api = bool(get_str_env("RERANKER_API_URL", ""))

    async def rerank(self, query: str, documents: List[str], top_k: int = 5) -> List[tuple]:
        if not documents:
            return []
        if self._use_api:
            return await self._rerank_via_api(query, documents, top_k)
        return self._rerank_local(query, documents, top_k)

    def _rerank_local(self, query: str, documents: List[str], top_k: int) -> List[tuple]:
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
            logger.info(f"Loaded reranker: {self.model_name}")
        pairs = [[query, doc] for doc in documents]
        scores = self._model.predict(pairs)
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return indexed[:top_k]

    async def _rerank_via_api(self, query: str, documents: List[str], top_k: int) -> List[tuple]:
        import httpx
        api_url = get_str_env("RERANKER_API_URL")
        api_key = get_str_env("RERANKER_API_KEY", "")
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                api_url,
                json={"query": query, "documents": documents, "top_n": top_k, "model": self.model_name},
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            results = [(item["index"], item["relevance_score"]) for item in data["results"]]
            return sorted(results, key=lambda x: x[1], reverse=True)[:top_k]


class IntentRecognizer:
    """LLM-based intent recognition: casual chat vs professional question."""

    async def classify(self, query: str) -> IntentType:
        llm = get_llm_by_type("block")
        prompt = (
            "你是意图识别模块。判断用户问题属于哪一类：\n"
            "- casual: 日常闲聊、问候、与芯片行业无关的问题\n"
            "- professional: 芯片参数查询、选型推荐、技术对比、行业分析等专业问题\n\n"
            "只输出 casual 或 professional，不要解释。\n\n"
            f"用户问题：{query}\n分类："
        )
        try:
            response = await llm.ainvoke(prompt)
            result = response.content.strip().lower()
            intent = IntentType.PROFESSIONAL if "professional" in result else IntentType.CASUAL
            logger.info(f"Intent: '{query[:40]}' → {intent.value}")
            return intent
        except Exception as e:
            logger.warning(f"Intent recognition failed: {e}, default=professional")
            return IntentType.PROFESSIONAL


class StrategyRouter:
    """Strategy routing for professional questions.

    Strategies:
    - query_rewrite: Rewrite query for better keyword/semantic match
    - sub_query: Decompose complex query into multiple sub-queries
    - hyde: Generate hypothetical document for embedding
    """

    async def route(self, query: str) -> QueryStrategy:
        llm = get_llm_by_type("block")
        prompt = (
            "你是查询策略路由器。根据用户问题的复杂度，选择最佳检索策略：\n"
            "1. rewrite - 简单问题，只需改写查询（如：DDR5价格多少）\n"
            "2. decompose - 复杂问题，需拆解为子查询（如：推荐替换XXX的芯片）\n"
            "3. hyde - 模糊问题，需生成假设文档（如：半导体行业趋势如何）\n\n"
            "输出格式（JSON）：\n"
            '{"strategy": "rewrite|decompose|hyde"}\n\n'
            f"用户问题：{query}\n输出："
        )
        try:
            response = await llm.ainvoke(prompt)
            import json
            result = json.loads(response.content.strip())
            strategy = result.get("strategy", "rewrite")
        except Exception:
            strategy = "rewrite"

        if strategy == "decompose":
            queries = await self._decompose_query(query)
            return QueryStrategy(strategy_type="decompose", queries=queries)
        elif strategy == "hyde":
            hyde_doc = await self._generate_hyde(query)
            return QueryStrategy(strategy_type="hyde", queries=[query], hyde_doc=hyde_doc)
        else:
            rewritten = await self._rewrite_query(query)
            return QueryStrategy(strategy_type="rewrite", queries=[rewritten])

    async def _rewrite_query(self, query: str) -> str:
        llm = get_llm_by_type("block")
        prompt = (
            "将以下问题改写为适合检索的形式，保留核心语义，补充关键词。只输出改写结果。\n\n"
            f"原始问题：{query}\n改写："
        )
        try:
            resp = await llm.ainvoke(prompt)
            rewritten = resp.content.strip()
            logger.info(f"Query rewrite: '{query[:40]}' → '{rewritten[:40]}'")
            return rewritten
        except Exception:
            return query

    async def _decompose_query(self, query: str) -> List[str]:
        llm = get_llm_by_type("block")
        prompt = (
            "将以下复杂问题拆解为2-4个独立的子查询，每个子查询一行输出，不要编号。\n\n"
            f"复杂问题：{query}\n子查询："
        )
        try:
            resp = await llm.ainvoke(prompt)
            sub_queries = [q.strip() for q in resp.content.strip().split("\n") if q.strip()]
            logger.info(f"Sub-query decompose: '{query[:40]}' → {len(sub_queries)} sub-queries")
            return sub_queries if sub_queries else [query]
        except Exception:
            return [query]

    async def _generate_hyde(self, query: str) -> str:
        llm = get_llm_by_type("block")
        prompt = (
            "根据以下问题，生成一段假设性回答（100-200字），包含可能的关键数据和术语。\n\n"
            f"问题：{query}\n假设回答："
        )
        try:
            resp = await llm.ainvoke(prompt)
            hyde = resp.content.strip()
            logger.info(f"HyDE generated, length={len(hyde)}")
            return hyde
        except Exception:
            return query


class RAGRetriever:
    """Complete RAG pipeline with cache, intent, strategy, retrieval, reranking.

    Flow:
    Query → Cache(Redis/MySQL) → Intent(LLM) → Strategy(rewrite/decompose/hyde)
    → Hybrid(Milvus+BM25) → Rerank(BGE-Reranker-large) → Top-K results
    """

    def __init__(self, top_k: int = 5, retrieval_top_k: int = 20):
        self.top_k = top_k
        self.retrieval_top_k = retrieval_top_k
        self.cache = QACacheLayer()
        self.intent_recognizer = IntentRecognizer()
        self.strategy_router = StrategyRouter()
        self.embedding = BGEM3Embedding()
        self.hybrid = HybridRetrieval()
        self.reranker = BGEReranker()
        self.langfuse = get_langfuse_client()

    async def retrieve(self, query: str, source_filter: Optional[str] = None) -> List[RetrievalResult]:
        """Full retrieval pipeline."""
        logger.info(f"RAG pipeline start: '{query[:60]}'")
        trace = None
        if self.langfuse:
            try:
                trace = self.langfuse.trace(
                    name="rag_retrieval",
                    metadata={"query": query[:200], "source_filter": source_filter},
                )
            except Exception:
                trace = None

        # Step 1: Cache lookup
        cached = await self.cache.lookup(query)
        if cached:
            if trace:
                try:
                    trace.span(name="cache_lookup", input=query[:500]).end(
                        output=cached.answer[:500],
                        metadata={"hit": True, "confidence": cached.confidence},
                    )
                except Exception:
                    pass
            return [RetrievalResult(content=cached.answer, score=cached.confidence, source="cache")]

        # Step 2: Intent recognition
        intent = await self.intent_recognizer.classify(query)
        if trace:
            try:
                trace.span(name="intent_classify", input=query[:500]).end(
                    output=intent.value,
                    metadata={"intent": intent.value},
                )
            except Exception:
                pass
        if intent == IntentType.CASUAL:
            return []  # Casual chat, no retrieval needed

        # Step 3: Strategy routing
        strategy = await self.strategy_router.route(query)
        logger.info(f"Strategy: {strategy.strategy_type}, queries={len(strategy.queries)}")
        if trace:
            try:
                trace.span(name="strategy_route", input=query[:500]).end(
                    output=strategy.strategy_type,
                    metadata={"queries": strategy.queries, "hyde": bool(strategy.hyde_doc)},
                )
            except Exception:
                pass

        # Step 4: Hybrid retrieval (for each sub-query)
        all_results: List[SearchResult] = []
        for sub_query in strategy.queries:
            embed_text = strategy.hyde_doc if strategy.hyde_doc else sub_query
            query_embedding = await self.embedding.embed_query(embed_text)
            results = await self.hybrid.search(
                query=sub_query,
                query_embedding=query_embedding,
                top_k=self.retrieval_top_k,
                source_filter=source_filter,
            )
            all_results.extend(results)

        if not all_results:
            logger.warning("No retrieval results")
            return []

        # Deduplicate by chunk_id
        seen = set()
        unique_results = []
        for r in all_results:
            if r.chunk_id not in seen:
                seen.add(r.chunk_id)
                unique_results.append(r)

        # Step 5: BGE-Reranker-large reranking
        documents = [r.content for r in unique_results]
        rerank_scores = await self.reranker.rerank(query, documents, top_k=self.top_k)

        final_results = []
        for idx, score in rerank_scores:
            r = unique_results[idx]
            final_results.append(
                RetrievalResult(content=r.content, score=score, chunk_id=r.chunk_id, source=r.source, metadata=r.metadata)
            )

        logger.info(f"RAG pipeline done: {len(all_results)} recalled → {len(final_results)} after rerank")
        if trace:
            try:
                trace.span(name="rerank_finalize").end(
                    output=str([r.score for r in final_results]),
                    metadata={"recalled": len(all_results), "final": len(final_results)},
                )
            except Exception:
                pass
        return final_results

    async def close(self):
        await self.cache.close()
        await self.hybrid.close()


async def retrieve(query: str, top_k: int = 5, source_filter: Optional[str] = None) -> List[RetrievalResult]:
    """Convenience function for one-shot retrieval."""
    retriever = RAGRetriever(top_k=top_k)
    try:
        return await retriever.retrieve(query, source_filter=source_filter)
    finally:
        await retriever.close()
