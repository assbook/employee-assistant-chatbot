"""Mandatory global retrieve-rerank pipeline for employee-service answers."""

from dataclasses import dataclass
from http import HTTPStatus
from typing import Protocol

import dashscope
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_qwq import ChatQwen
from pydantic import BaseModel, Field

from app.config import config
from app.services.vector_store_manager import vector_store_manager


@dataclass(frozen=True)
class RerankResult:
    index: int
    relevance_score: float


@dataclass(frozen=True)
class Evidence:
    content: str
    source: str
    title: str
    relevance_score: float


class RerankProviderError(RuntimeError):
    """Raised when a configured rerank provider cannot serve the request."""


class RerankIndices(BaseModel):
    indices: list[int] = Field(description="按相关性从高到低排列的候选资料索引")


class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[Document]: ...


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str], top_n: int) -> list[RerankResult]: ...


class GlobalMilvusRetriever:
    """Retrieve candidates from the single global business collection."""

    def retrieve(self, query: str, k: int) -> list[Document]:
        return vector_store_manager.get_vector_store().similarity_search(query, k=k)


class DashScopeReranker:
    """DashScope text-rerank adapter."""

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[RerankResult]:
        response = dashscope.TextReRank.call(
            model=config.rag_rerank_model,
            query=query,
            documents=documents,
            top_n=top_n,
            api_key=config.dashscope_api_key,
        )
        if response.status_code != HTTPStatus.OK:
            raise RerankProviderError(
                f"专用 Rerank API 调用失败: {response.code}: {response.message}"
            )
        return [
            RerankResult(index=result.index, relevance_score=result.relevance_score)
            for result in response.output.results
        ]


class QwenApiReranker:
    """Fallback API reranker using the configured Qwen chat model."""

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[RerankResult]:
        numbered_documents = "\n\n".join(
            f"[{index}] {document}" for index, document in enumerate(documents)
        )
        model = ChatQwen(
            model=config.rag_model,
            api_key=config.dashscope_api_key,
            temperature=0,
            streaming=False,
        )
        response = model.with_structured_output(RerankIndices).invoke([
            SystemMessage(content=(
                "你是检索重排器。只根据用户问题与候选资料的相关性排序，"
                "不要回答问题，不要选择候选列表之外的索引。"
            )),
            HumanMessage(content=(
                f"问题：{query}\n\n候选资料：\n{numbered_documents}\n\n"
                f"返回最相关的 {top_n} 个索引。"
            )),
        ])
        indices = response.indices if isinstance(response, RerankIndices) else response["indices"]
        valid_indices = []
        for index in indices:
            if 0 <= index < len(documents) and index not in valid_indices:
                valid_indices.append(index)
            if len(valid_indices) == top_n:
                break
        return [
            RerankResult(index=index, relevance_score=1 - rank / (top_n + 1))
            for rank, index in enumerate(valid_indices, 1)
        ]


class FallbackReranker:
    """Uses a fallback API reranker only when the dedicated API is unavailable."""

    def __init__(self, primary: Reranker, fallback: Reranker) -> None:
        self.primary = primary
        self.fallback = fallback

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[RerankResult]:
        try:
            return self.primary.rerank(query, documents, top_n)
        except RerankProviderError:
            return self.fallback.rerank(query, documents, top_n)


class RagPipeline:
    """Always retrieve global Top-10, then rerank the best three chunks."""

    def __init__(self, retriever: Retriever, reranker: Reranker) -> None:
        self.retriever = retriever
        self.reranker = reranker

    def retrieve(self, query: str) -> list[Evidence]:
        candidates = self.retriever.retrieve(query, k=config.rag_retrieval_k)
        if not candidates:
            return []

        ranked = self.reranker.rerank(
            query=query,
            documents=[candidate.page_content for candidate in candidates],
            top_n=config.rag_rerank_top_n,
        )
        evidence: list[Evidence] = []
        for result in ranked:
            if not 0 <= result.index < len(candidates):
                continue
            document = candidates[result.index]
            title = " > ".join(
                str(document.metadata[key])
                for key in ("h1", "h2", "h3")
                if document.metadata.get(key)
            )
            evidence.append(
                Evidence(
                    content=document.page_content,
                    source=document.metadata.get("_file_name", "未知来源"),
                    title=title,
                    relevance_score=result.relevance_score,
                )
            )
        return evidence

    @staticmethod
    def format_context(evidence: list[Evidence]) -> str:
        parts = []
        for number, item in enumerate(evidence, 1):
            title = f"\n标题: {item.title}" if item.title else ""
            parts.append(f"[资料 {number}]\n来源: {item.source}{title}\n内容:\n{item.content}")
        return "\n\n".join(parts)

    @staticmethod
    def format_citations(evidence: list[Evidence]) -> str:
        return "\n".join(
            f"- [资料 {number}] {item.source}{' - ' + item.title if item.title else ''}"
            for number, item in enumerate(evidence, 1)
        )


rag_pipeline = RagPipeline(
    GlobalMilvusRetriever(),
    FallbackReranker(DashScopeReranker(), QwenApiReranker()),
)
