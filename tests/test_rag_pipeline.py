"""Behavior tests for mandatory retrieve-rerank RAG."""

from __future__ import annotations

import unittest

from langchain_core.documents import Document

from app.services.rag_pipeline import (
    FallbackReranker,
    RagPipeline,
    RerankProviderError,
    RerankResult,
)


class RecordingRetriever:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.requested_k: int | None = None

    def retrieve(self, query: str, k: int) -> list[Document]:
        self.requested_k = k
        return self.documents


class RecordingReranker:
    def __init__(self, results: list[RerankResult]) -> None:
        self.results = results
        self.requested_top_n: int | None = None

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[RerankResult]:
        self.requested_top_n = top_n
        return self.results


class UnavailableReranker:
    def rerank(self, query: str, documents: list[str], top_n: int) -> list[RerankResult]:
        raise RerankProviderError("dedicated rerank is unavailable")


class RagPipelineTests(unittest.TestCase):
    def test_retrieves_global_top_ten_then_keeps_reranked_top_three(self) -> None:
        documents = [
            Document(page_content=f"资料 {index}", metadata={"_file_name": f"source-{index}.md"})
            for index in range(10)
        ]
        retriever = RecordingRetriever(documents)
        reranker = RecordingReranker([
            RerankResult(index=7, relevance_score=0.98),
            RerankResult(index=2, relevance_score=0.87),
            RerankResult(index=9, relevance_score=0.76),
        ])

        evidence = RagPipeline(retriever, reranker).retrieve("如何申请客户数据权限？")

        self.assertEqual(10, retriever.requested_k)
        self.assertEqual(3, reranker.requested_top_n)
        self.assertEqual(["资料 7", "资料 2", "资料 9"], [item.content for item in evidence])
        self.assertEqual(["source-7.md", "source-2.md", "source-9.md"], [item.source for item in evidence])

    def test_skips_reranking_when_global_retrieval_has_no_evidence(self) -> None:
        retriever = RecordingRetriever([])
        reranker = RecordingReranker([])

        evidence = RagPipeline(retriever, reranker).retrieve("公司年假有多少天？")

        self.assertEqual([], evidence)
        self.assertIsNone(reranker.requested_top_n)

    def test_formats_numbered_evidence_with_sources(self) -> None:
        documents = [Document(page_content="权限申请需经理审批。", metadata={"_file_name": "权限制度.md", "h2": "审批流程"})]
        retriever = RecordingRetriever(documents)
        reranker = RecordingReranker([RerankResult(index=0, relevance_score=0.95)])
        pipeline = RagPipeline(retriever, reranker)

        context = pipeline.format_context(pipeline.retrieve("权限如何申请？"))

        self.assertIn("[资料 1]", context)
        self.assertIn("来源: 权限制度.md", context)
        self.assertIn("标题: 审批流程", context)
        self.assertIn("权限申请需经理审批。", context)

    def test_uses_fallback_api_reranker_when_dedicated_rerank_is_unavailable(self) -> None:
        fallback = RecordingReranker([RerankResult(index=0, relevance_score=0.91)])

        results = FallbackReranker(UnavailableReranker(), fallback).rerank(
            "权限如何申请？", ["权限申请需经理审批。"], top_n=3
        )

        self.assertEqual([RerankResult(index=0, relevance_score=0.91)], results)
        self.assertEqual(3, fallback.requested_top_n)


if __name__ == "__main__":
    unittest.main()
