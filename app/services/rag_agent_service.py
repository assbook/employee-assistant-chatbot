"""RAG Agent 服务 - 基于 LangGraph 的智能代理

使用 langchain_qwq 的 ChatQwen 原生集成，
支持真正的流式输出和更好的模型适配。
"""

from typing import Annotated, Any, AsyncGenerator, Dict, Sequence

from langchain.agents import create_agent
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages
from loguru import logger
from typing_extensions import TypedDict
from langchain_qwq import ChatQwen

from app.config import config
from app.agent.mcp_client import format_exception_chain
from app.services.rag_pipeline import Evidence, rag_pipeline
from app.services.chat_router import (
    chat_router,
    evidence_answerability_evaluator,
)

# 阿里千问大模型和langchain集成参考： https://docs.langchain.com/oss/python/integrations/chat/qwen
# 注意：需要配置环境变量 DASHSCOPE_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1 否则默认访问的是新加坡站点
# 同时也需要配置环境变量 DASHSCOPE_API_KEY=your_api_key


class AgentState(TypedDict):
    """Agent 状态"""
    messages: Annotated[Sequence[BaseMessage], add_messages]


def trim_messages_middleware(state: AgentState) -> dict[str, Any] | None:
    """
    修剪消息历史，只保留最近的几条消息以适应上下文窗口

    策略：
    - 保留第一条系统消息（System Message）
    - 保留最近的 6 条消息（3 轮对话）
    - 当消息少于等于 7 条时，不做修剪

    Args:
        state: Agent 状态

    Returns:
        包含修剪后消息的字典，如果无需修剪则返回 None
    """
    messages = state["messages"]

    # 如果消息数量较少，无需修剪
    if len(messages) <= 7:
        return None

    # 提取第一条系统消息
    first_msg = messages[0]

    # 保留最近的 6 条消息（确保包含完整的对话轮次）
    recent_messages = messages[-6:] if len(messages) % 2 == 0 else messages[-7:]

    # 构建新的消息列表
    new_messages = [first_msg] + list(recent_messages)

    logger.debug(f"修剪消息历史: {len(messages)} -> {len(new_messages)} 条")

    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            *new_messages
        ]
    }


class RagAgentService:
    """RAG Agent 服务 - 使用 LangGraph + ChatQwen 原生集成"""

    def __init__(self, streaming: bool = True):
        """初始化 RAG Agent 服务

        Args:
            streaming: 是否启用流式输出，默认为 True
        """
        self.model_name = config.rag_model
        self.streaming = streaming
        self.system_prompt = self._build_system_prompt()


        self.model = ChatQwen(
            model=self.model_name,
            api_key=config.dashscope_api_key,
            temperature=0.7,
            streaming=streaming,
        )

        # 创建内存检查点（用于会话管理）
        self.checkpointer = MemorySaver()

        # Agent 初始化（会在异步方法中完成）
        self.agent = None
        self._agent_initialized = False

        logger.info(f"RAG Agent 服务初始化完成 (ChatQwen), model={self.model_name}, streaming={streaming}")

    async def _initialize_agent(self):
        """初始化不带检索工具的生成 Agent。"""
        if self._agent_initialized:
            return

        self.agent = create_agent(
            self.model,
            tools=[],
            checkpointer=self.checkpointer,
        )

        self._agent_initialized = True

    def _build_system_prompt(self) -> str:
        """
        构建系统提示词

        注意：LangChain 框架会自动将工具信息传递给 LLM，
        因此系统提示词中无需列举具体的工具列表。

        Returns:
            str: 系统提示词
        """
        from textwrap import dedent

        return dedent("""
            你是企业员工服务助手。你会收到系统检索并重排后的资料。

            回答规则:
            1. 只能依据资料回答公司制度、流程、时限、金额、权限和责任人等企业事实。
            2. 资料未明确说明时，必须明确回答“现有资料不足以确认”，不要用通用经验补全。
            3. 回答简洁、可执行，并在结论中使用 [资料 N] 标识对应依据。
            4. 不要声称调用了工具、检索了数据库或拥有未提供的资料。
        """).strip()

    @staticmethod
    def _build_smalltalk_system_prompt() -> str:
        return (
            "你是企业员工服务助手。请自然、简洁地回应问候、感谢和告别。"
            "不要编造公司制度、流程或资料来源，也不要添加参考资料。"
        )

    async def _route_question(self, question: str) -> str:
        """Run synchronous structured routing without blocking the event loop."""
        import asyncio

        return await asyncio.to_thread(chat_router.route, question)

    async def _retrieve_evidence(self, question: str) -> list[Evidence]:
        """Run blocking embedding and rerank API calls outside the event loop."""
        import asyncio

        return await asyncio.to_thread(rag_pipeline.retrieve, question)

    async def _select_answerable_evidence(
        self,
        question: str,
        evidence: list[Evidence],
    ) -> list[Evidence]:
        """Keep only evidence accepted by the post-rerank answerability node."""
        import asyncio

        decision = await asyncio.to_thread(
            evidence_answerability_evaluator.evaluate,
            question,
            evidence,
        )
        if decision.decision != "answerable":
            return []
        return [evidence[index] for index in decision.evidence_indices]

    def _build_grounded_question(self, question: str, evidence: list[Evidence]) -> str:
        return (
            f"问题：{question}\n\n检索资料：\n"
            f"{rag_pipeline.format_context(evidence)}\n\n请严格依据检索资料作答。"
        )

    @staticmethod
    def _insufficient_evidence_answer() -> str:
        return "当前知识库未找到可用于回答该问题的资料，现有资料不足以确认。"

    @staticmethod
    def _append_citations(answer: str, evidence: list[Evidence]) -> str:
        return f"{answer.rstrip()}\n\n## 参考资料\n{rag_pipeline.format_citations(evidence)}"

    async def query(
        self,
        question: str,
        session_id: str,
    ) -> str:
        """
        非流式处理用户问题（一次性返回完整答案）

        Args:
            question: 用户问题
            session_id: 会话ID（作为 thread_id）

        Returns:
            str: 完整答案
        """
        try:
            await self._initialize_agent()

            logger.info(f"[会话 {session_id}] RAG Agent 收到查询（非流式）: {question}")

            route = await self._route_question(question)
            if route == "smalltalk":
                messages = [
                    SystemMessage(content=self._build_smalltalk_system_prompt()),
                    HumanMessage(content=question),
                ]
                add_citations = False
            else:
                evidence = await self._retrieve_evidence(question)
                if not evidence:
                    return self._insufficient_evidence_answer()
                evidence = await self._select_answerable_evidence(question, evidence)
                if not evidence:
                    return self._insufficient_evidence_answer()
                messages = [
                    SystemMessage(content=self.system_prompt),
                    HumanMessage(content=self._build_grounded_question(question, evidence))
                ]
                add_citations = True

            # 构建 Agent 输入
            agent_input = {"messages": messages}

            # 配置 thread_id（用于会话持久化）
            config_dict = {
                "configurable": {
                    "thread_id": session_id
                }
            }

            result = await self.agent.ainvoke(
                input=agent_input,
                config=config_dict,
            )

            # 提取最终答案
            messages_result = result.get("messages", [])
            if messages_result:
                last_message = messages_result[-1]
                answer = last_message.content if hasattr(last_message, 'content') else str(last_message)

                logger.info(f"[会话 {session_id}] RAG Agent 查询完成（非流式）")
                return self._append_citations(answer, evidence) if add_citations else answer

            logger.warning(f"[会话 {session_id}] Agent 返回结果为空")
            return ""

        except Exception as e:
            logger.error(
                f"[会话 {session_id}] RAG Agent 查询失败（非流式）: "
                f"{format_exception_chain(e)}"
            )
            raise

    async def query_stream(
        self,
        question: str,
        session_id: str,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        流式处理用户问题（逐步返回答案片段）

        Args:
            question: 用户问题
            session_id: 会话ID（作为 thread_id）

        Yields:
            Dict[str, Any]: 包含流式数据的字典
                - type: "content" | "tool_call" | "complete" | "error"
                - data: 具体内容
        """
        try:
            await self._initialize_agent()

            logger.info(f"[会话 {session_id}] RAG Agent 收到查询（流式）: {question}")

            route = await self._route_question(question)
            if route == "smalltalk":
                messages = [
                    SystemMessage(content=self._build_smalltalk_system_prompt()),
                    HumanMessage(content=question),
                ]
                add_citations = False
            else:
                evidence = await self._retrieve_evidence(question)
                if not evidence:
                    yield {"type": "content", "data": self._insufficient_evidence_answer()}
                    yield {"type": "complete"}
                    return
                evidence = await self._select_answerable_evidence(question, evidence)
                if not evidence:
                    yield {"type": "content", "data": self._insufficient_evidence_answer()}
                    yield {"type": "complete"}
                    return
                messages = [
                    SystemMessage(content=self.system_prompt),
                    HumanMessage(content=self._build_grounded_question(question, evidence))
                ]
                add_citations = True

            # 构建 Agent 输入
            agent_input = {"messages": messages}

            # 配置 thread_id（用于会话持久化）
            config_dict = {
                "configurable": {
                    "thread_id": session_id
                }
            }

            async for token, metadata in self.agent.astream(
                input=agent_input,
                config=config_dict,
                stream_mode="messages",
            ):
                node_name = metadata.get('langgraph_node', 'unknown') if isinstance(metadata, dict) else 'unknown'
                message_type = type(token).__name__

                if message_type in ("AIMessage", "AIMessageChunk"):
                    content_blocks = getattr(token, 'content_blocks', None)

                    if content_blocks and isinstance(content_blocks, list):
                        for block in content_blocks:
                            if isinstance(block, dict) and block.get('type') == 'text':
                                text_content = block.get('text', '')
                                if text_content:
                                    yield {
                                        "type": "content",
                                        "data": text_content,
                                        "node": node_name
                                    }

            if add_citations:
                yield {
                    "type": "content",
                    "data": "\n\n## 参考资料\n" + rag_pipeline.format_citations(evidence),
                }
            logger.info(f"[会话 {session_id}] RAG Agent 查询完成（流式）")
            yield {"type": "complete"}

        except Exception as e:
            detail = format_exception_chain(e)
            logger.error(
                f"[会话 {session_id}] RAG Agent 查询失败（流式）: {detail}"
            )
            yield {"type": "error", "data": detail}

    def get_session_history(self, session_id: str) -> list:
        """
        获取会话历史（从 MemorySaver checkpointer 中读取）

        Args:
            session_id: 会话ID（即 thread_id）

        Returns:
            list: 消息历史列表 [{"role": "user|assistant", "content": "...", "timestamp": "..."}]
        """
        try:
            # 使用 checkpointer 的 get 方法获取最新的检查点
            config = {"configurable": {"thread_id": session_id}}

            # 获取该 thread 的最新检查点
            checkpoint_tuple = self.checkpointer.get(config)

            if not checkpoint_tuple:
                logger.info(f"获取会话历史: {session_id}, 消息数量: 0")
                return []

            # checkpoint_tuple 可能是命名元组或普通元组，安全地提取 checkpoint
            # 通常第一个元素是 checkpoint 数据
            if hasattr(checkpoint_tuple, 'checkpoint'):
                checkpoint_data = checkpoint_tuple.checkpoint  # type: ignore
            else:
                # 如果是普通元组，第一个元素是 checkpoint
                checkpoint_data = checkpoint_tuple[0] if checkpoint_tuple else {}

            # 从检查点中提取消息
            messages = checkpoint_data.get("channel_values", {}).get("messages", [])

            # 转换为前端需要的格式
            history = []
            for msg in messages:
                # 跳过系统消息
                if isinstance(msg, SystemMessage):
                    continue

                role = "user" if isinstance(msg, HumanMessage) else "assistant"
                content = msg.content if hasattr(msg, 'content') else str(msg)

                # 提取时间戳（如果有的话）
                timestamp = getattr(msg, 'timestamp', None)
                if timestamp:
                    history.append({
                        "role": role,
                        "content": content,
                        "timestamp": timestamp
                    })
                else:
                    from datetime import datetime
                    history.append({
                        "role": role,
                        "content": content,
                        "timestamp": datetime.now().isoformat()
                    })

            logger.info(f"获取会话历史: {session_id}, 消息数量: {len(history)}")
            return history

        except Exception as e:
            logger.error(f"获取会话历史失败: {session_id}, 错误: {e}")
            return []

    def clear_session(self, session_id: str) -> bool:
        """
        清空会话历史（从 MemorySaver checkpointer 中删除）

        Args:
            session_id: 会话ID（即 thread_id）

        Returns:
            bool: 是否成功
        """
        try:
            # 使用 checkpointer 的 delete_thread 方法删除该 thread 的所有检查点
            self.checkpointer.delete_thread(session_id)

            logger.info(f"已清除会话历史: {session_id}")
            return True

        except Exception as e:
            logger.error(f"清空会话历史失败: {session_id}, 错误: {e}")
            return False

    async def cleanup(self):
        """清理资源"""
        try:
            logger.info("清理 RAG Agent 服务资源...")
            # MCP 客户端由全局管理器统一管理，无需手动清理
            logger.info("RAG Agent 服务资源已清理")
        except Exception as e:
            logger.error(f"清理资源失败: {e}")


# 全局单例 - 启用流式输出
rag_agent_service = RagAgentService(streaming=True)
