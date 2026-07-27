"""Behavior tests for layered employee-service chat routing."""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock

from langchain_core.messages import AIMessage
from app.services.chat_router import (
    AnswerabilityDecision,
    ChatRouter,
    EvidenceAnswerabilityEvaluator,
    RouteDecision,
)
from app.services.rag_pipeline import Evidence
from app.services.rag_agent_service import RagAgentService


class RecordingStructuredInvoker:
    def __init__(self, result: object) -> None:
        self.result = result
        self.calls = 0

    def invoke(self, schema: type[object], question: str, evidence: list[Evidence] | None = None) -> object:
        self.calls += 1
        return self.result


class ChatRoutingTests(unittest.TestCase):
    def test_router_schema_has_only_smalltalk_and_rag_routes(self) -> None:
        route_values = RouteDecision.model_json_schema()["properties"]["route"]["enum"]

        self.assertEqual(["smalltalk", "rag"], route_values)

    def test_pure_greeting_short_circuits_to_smalltalk_without_model_routing(self) -> None:
        invoker = RecordingStructuredInvoker(RouteDecision(route="rag"))

        route = ChatRouter(invoker).route("你好！")

        self.assertEqual("smalltalk", route)
        self.assertEqual(0, invoker.calls)

    def test_assistant_capability_question_short_circuits_to_smalltalk_without_model_routing(self) -> None:
        invoker = RecordingStructuredInvoker(RouteDecision(route="rag"))

        route = ChatRouter(invoker).route("你可以为我做什么？")

        self.assertEqual("smalltalk", route)
        self.assertEqual(0, invoker.calls)

    def test_greeting_with_employee_service_request_routes_to_rag(self) -> None:
        invoker = RecordingStructuredInvoker(RouteDecision(route="rag"))

        route = ChatRouter(invoker).route("你好，我需要申请 VPN 权限")

        self.assertEqual("rag", route)
        self.assertEqual(1, invoker.calls)

    def test_unanswerable_evidence_is_marked_insufficient(self) -> None:
        evidence = [
            Evidence("报销单需在出差结束后提交。", "报销与差旅.md", "提交时限", 0.8),
        ]
        invoker = RecordingStructuredInvoker(
            AnswerabilityDecision(decision="insufficient", evidence_indices=[])
        )

        decision = EvidenceAnswerabilityEvaluator(invoker).evaluate("公司的 VPN 怎么申请？", evidence)

        self.assertEqual("insufficient", decision.decision)
        self.assertEqual([], decision.evidence_indices)
        self.assertEqual(1, invoker.calls)

    def test_answerability_filters_to_model_accepted_evidence_only(self) -> None:
        evidence = [
            Evidence("VPN 权限申请需经理审批。", "权限申请.md", "VPN", 0.9),
            Evidence("报销单需在出差结束后提交。", "报销与差旅.md", "提交时限", 0.8),
        ]
        invoker = RecordingStructuredInvoker(
            AnswerabilityDecision(decision="answerable", evidence_indices=[0])
        )

        accepted = EvidenceAnswerabilityEvaluator(invoker).evaluate("VPN 怎么申请？", evidence)

        self.assertEqual("answerable", accepted.decision)
        self.assertEqual([0], accepted.evidence_indices)


class FakeAgent:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.messages: list[object] = []

    async def ainvoke(self, input: dict[str, object], config: dict[str, object]) -> dict[str, object]:
        self.messages = input["messages"]  # type: ignore[assignment]
        return {"messages": [AIMessage(content=self.answer)]}


class RagAgentFlowTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _service(answer: str) -> RagAgentService:
        service = RagAgentService.__new__(RagAgentService)
        service.agent = FakeAgent(answer)
        service.system_prompt = service._build_system_prompt()
        service._initialize_agent = AsyncMock()
        return service

    async def test_smalltalk_skips_retrieval_and_citations(self) -> None:
        service = self._service("你好，有什么可以帮你？")
        service._route_question = AsyncMock(return_value="smalltalk")
        service._retrieve_evidence = AsyncMock()

        answer = await service.query("你好", "smalltalk-session")

        self.assertEqual("你好，有什么可以帮你？", answer)
        service._retrieve_evidence.assert_not_awaited()
        self.assertNotIn("参考资料", answer)

    async def test_rag_uses_only_answerable_evidence_for_citations(self) -> None:
        service = self._service("请按制度提交申请。")
        relevant = Evidence("VPN 权限申请需经理审批。", "权限申请.md", "VPN", 0.9)
        unrelated = Evidence("报销单需在出差结束后提交。", "报销与差旅.md", "提交时限", 0.8)
        service._route_question = AsyncMock(return_value="rag")
        service._retrieve_evidence = AsyncMock(return_value=[relevant, unrelated])
        service._select_answerable_evidence = AsyncMock(return_value=[relevant])

        answer = await service.query("VPN 怎么申请？", "knowledge-session")

        service._retrieve_evidence.assert_awaited_once_with("VPN 怎么申请？")
        self.assertIn("权限申请.md", answer)
        self.assertNotIn("报销与差旅.md", answer)


if __name__ == "__main__":
    unittest.main()
