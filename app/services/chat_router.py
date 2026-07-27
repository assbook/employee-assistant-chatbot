"""Structured routing and evidence answerability for employee-service chat."""

from __future__ import annotations

import re
from typing import Literal, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_qwq import ChatQwen
from pydantic import BaseModel, Field

from app.config import config
from app.services.rag_pipeline import Evidence, rag_pipeline


class RouteDecision(BaseModel):
    route: Literal["smalltalk", "knowledge", "uncertain"]


class AnswerabilityDecision(BaseModel):
    decision: Literal["answerable", "insufficient"]
    evidence_indices: list[int] = Field(default_factory=list)


class StructuredInvoker(Protocol):
    def invoke(
        self,
        schema: type[BaseModel],
        question: str,
        evidence: list[Evidence] | None = None,
    ) -> BaseModel: ...


class QwenStructuredInvoker:
    """Runs constrained classification through the configured Qwen API."""

    def invoke(
        self,
        schema: type[BaseModel],
        question: str,
        evidence: list[Evidence] | None = None,
    ) -> BaseModel:
        model = ChatQwen(
            model=config.rag_model,
            api_key=config.dashscope_api_key,
            temperature=0,
            streaming=False,
        ).with_structured_output(schema)
        if schema is RouteDecision:
            result = model.invoke([
                SystemMessage(content=(
                    "你是企业员工服务助手的路由器。将问题严格分类为："
                    "smalltalk（闲聊、问候、感谢、告别且不含业务诉求）、"
                    "knowledge（询问公司制度、流程、权限、报销、差旅、工单等企业知识），"
                    "uncertain（无法确定是否属于以上企业知识）。"
                    "不要回答问题，只返回分类。"
                )),
                HumanMessage(content=question),
            ])
        else:
            context = rag_pipeline.format_context(evidence or [])
            result = model.invoke([
                SystemMessage(content=(
                    "判断资料能否直接回答用户问题。仅当资料明确支持答案时返回 answerable，"
                    "并返回可作为依据的资料索引（从 0 开始）；否则返回 insufficient 和空索引。"
                    "不要凭常识补全，不要回答用户问题。"
                )),
                HumanMessage(content=f"问题：{question}\n\n资料：\n{context}"),
            ])
        return result if isinstance(result, schema) else schema.model_validate(result)


class ChatRouter:
    """Short-circuits only unambiguous social messages before model routing."""

    _PURE_SMALLTALK = frozenset({
        "你好", "您好", "嗨", "哈喽", "hello", "hi", "在吗", "早上好", "下午好", "晚上好",
        "谢谢", "多谢", "感谢", "再见", "拜拜", "bye",
    })

    def __init__(self, invoker: StructuredInvoker | None = None) -> None:
        self.invoker = invoker or QwenStructuredInvoker()

    def route(self, question: str) -> Literal["smalltalk", "knowledge", "uncertain"]:
        normalized = re.sub(r"[\s，。！？、；：,.!?~～]+", "", question.lower())
        if normalized in self._PURE_SMALLTALK:
            return "smalltalk"
        result = self.invoker.invoke(RouteDecision, question)
        decision = result if isinstance(result, RouteDecision) else RouteDecision.model_validate(result)
        return decision.route


class EvidenceAnswerabilityEvaluator:
    """Rejects unrelated Top-3 chunks before grounded answer generation."""

    def __init__(self, invoker: StructuredInvoker | None = None) -> None:
        self.invoker = invoker or QwenStructuredInvoker()

    def evaluate(self, question: str, evidence: list[Evidence]) -> AnswerabilityDecision:
        result = self.invoker.invoke(AnswerabilityDecision, question, evidence)
        decision = result if isinstance(result, AnswerabilityDecision) else AnswerabilityDecision.model_validate(result)
        valid_indices: list[int] = []
        for index in decision.evidence_indices:
            if 0 <= index < len(evidence) and index not in valid_indices:
                valid_indices.append(index)
        if decision.decision != "answerable" or not valid_indices:
            return AnswerabilityDecision(decision="insufficient", evidence_indices=[])
        return AnswerabilityDecision(decision="answerable", evidence_indices=valid_indices)


chat_router = ChatRouter()
evidence_answerability_evaluator = EvidenceAnswerabilityEvaluator()
