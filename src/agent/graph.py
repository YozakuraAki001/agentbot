"""LangGraph Agent 状态图。

推理循环：

    START → prepare_context → reason ──(有工具调用)──→ execute_tools ──→ reason
                                  │                                     ↑
                                  └──(直接回复)──→ respond → END

- prepare_context: 每回合动态加载技能 + 检索记忆，注入系统提示词
- reason: LLM 推理（可带工具调用）
- execute_tools: 执行工具，结果作为 ToolMessage 追加
- respond: 提取最终回复
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from src.agent.prompts import build_system_prompt, format_memories
from src.agent.state import AgentState
from src.agent.tools import ToolRegistry, current_user_id
from src.models import Persona

logger = logging.getLogger(__name__)


class AgentGraph:
    """自进化 Agent 图封装。"""

    def __init__(
        self,
        llm: BaseChatModel,
        registry: ToolRegistry,
        persona: Persona | None = None,
        max_iterations: int = 8,
        memory_top_k: int = 5,
    ):
        self.llm = llm
        self.registry = registry
        self.persona = persona or Persona()
        self.bot_name = self.persona.name
        self.max_iterations = max_iterations
        self.memory_top_k = memory_top_k
        # 技能上下文快照（被技能工具修改后刷新）
        self._skills_snapshot: dict[str, str] = {}
        registry.set_skill_change_callback(self._refresh_skill_snapshot)
        self._refresh_skill_snapshot()
        self.graph = self._build()

    # ---------- 上下文管理 ----------

    def _refresh_skill_snapshot(self) -> None:
        """刷新技能上下文快照（技能被修改后调用）。"""
        self._skills_snapshot = {
            s.name: f"## 技能: {s.name}"
            + (f"（{s.description}）" if s.description else "")
            + (f"\n触发词: {s.trigger}" if s.trigger else "")
            + f"\n\n{s.content}"
            for s in self.registry.skill_manager.list_all()
        }

    def _skills_block(self) -> str:
        if not self._skills_snapshot:
            return "（当前没有已安装的技能）"
        return "\n\n---\n\n".join(self._skills_snapshot.values())

    @staticmethod
    def _context_block(context: dict) -> str:
        """构建会话环境信息块（QQ 号/群号/昵称）。非 QQ 渠道返回空串。"""
        if context.get("channel") != "onebot":
            return ""
        message_type = context.get("message_type", "private")
        lines = ["# 当前会话环境", f"- 会话渠道: QQ（{'群聊' if message_type == 'group' else '私聊'}）"]
        if context.get("self_id"):
            lines.append(f"- 我（Bot）的 QQ 号: {context['self_id']}")
        if context.get("user_id"):
            lines.append(f"- 当前用户 QQ 号 (user_id): {context['user_id']}")
        if context.get("sender_nickname"):
            lines.append(f"- 用户昵称: {context['sender_nickname']}")
        if message_type == "group" and context.get("group_id"):
            lines.append(f"- 当前群号 (group_id): {context['group_id']}")
            lines.append("- 向群聊发送图片/消息时，工具 target=群号、target_type='group'")
        else:
            lines.append("- 向当前用户发送图片/消息时，工具 target=用户QQ号、target_type='private'")
        return "\n\n" + "\n".join(lines)

    def _system_prompt(self, user_message: str, context: dict | None = None) -> str:
        """组装本轮系统提示词：人格 + 技能 + 会话环境 + 相关记忆。"""
        memories = self.registry.memory_manager.search(user_message, top_k=self.memory_top_k)
        base = build_system_prompt(self.persona, self._skills_block())
        return (
            base
            + self._context_block(context or {})
            + "\n\n# 与你相关的记忆\n\n"
            + format_memories(memories)
        )

    # ---------- 图节点 ----------

    def _prepare_context(self, state: AgentState) -> AgentState:
        """设置用户 ID + 刷新技能快照（系统提示词在 _reason 中注入）。"""
        user_id = state["context"].get("user_id", "unknown")
        current_user_id.set(str(user_id))
        return {
            "context": {
                **state["context"],
                "active_skills": list(self._skills_snapshot.keys()),
            },
        }

    def _reason(self, state: AgentState) -> AgentState:
        """LLM 推理。每次在消息列表最前面注入系统提示词（含技能与记忆），
        后面紧跟完整的对话历史，保证上下文不丢失。"""
        messages = list(state["messages"])
        user_text = ""
        for m in messages:
            if isinstance(m, HumanMessage):
                user_text = str(m.content)
        sys_prompt = self._system_prompt(user_text, state.get("context") or {})
        llm_with_tools = self.llm.bind_tools(self.registry.all())
        response: BaseMessage = llm_with_tools.invoke([SystemMessage(content=sys_prompt)] + messages)
        return {"messages": [response]}

    def _respond(self, state: AgentState) -> AgentState:
        """提取最终回复，同时清理未完成工具调用（避免下轮 API 报错）。"""
        from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

        # 收集未完成的 tool_call_ids
        pending_ids: set[str] = set()
        for msg in state["messages"]:
            if isinstance(msg, AIMessage):
                for tc in getattr(msg, "tool_calls", None) or []:
                    pending_ids.add(tc.get("id", ""))
            elif isinstance(msg, ToolMessage):
                pending_ids.discard(getattr(msg, "tool_call_id", ""))

        # 清理未完成的 AIMessage(tool_calls)
        cleaned: list[BaseMessage] = []
        for msg in state["messages"]:
            if isinstance(msg, AIMessage):
                tcs = getattr(msg, "tool_calls", None) or []
                if tcs and any(tc.get("id", "") in pending_ids for tc in tcs):
                    continue  # 跳过未完成的 tool_calls 消息
            cleaned.append(msg)

        response_text = ""
        for msg in reversed(cleaned):
            if isinstance(msg, (HumanMessage, SystemMessage, ToolMessage)):
                continue
            text = getattr(msg, "content", "") or ""
            if isinstance(text, str) and text.strip():
                response_text = text.strip()
                break
        if not response_text:
            response_text = "抱歉，我思考太久了，没能完成这个任务。请换个说法再试试。"

        return {"final_response": response_text, "messages": cleaned}

    def _route_after_reason(self, state: AgentState) -> str:
        """条件边：是否有工具调用。"""
        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []
        if tool_calls:
            if state["iteration_count"] >= self.max_iterations:
                logger.warning("达到最大迭代次数 %s，强制结束", self.max_iterations)
                return "respond"
            return "execute_tools"
        return "respond"

    def _increment(self, state: AgentState) -> AgentState:
        return {"iteration_count": state["iteration_count"] + 1}

    # ---------- 图构建 ----------

    def _build(self) -> Any:
        workflow = StateGraph(AgentState)

        workflow.add_node("prepare_context", self._prepare_context)
        workflow.add_node("reason", self._reason)
        workflow.add_node("execute_tools", ToolNode(self.registry.all()))
        workflow.add_node("respond", self._respond)
        workflow.add_node("increment", self._increment)

        workflow.add_edge(START, "prepare_context")
        workflow.add_edge("prepare_context", "reason")
        workflow.add_conditional_edges(
            "reason",
            self._route_after_reason,
            {"execute_tools": "increment", "respond": "respond"},
        )
        workflow.add_edge("increment", "execute_tools")
        workflow.add_edge("execute_tools", "reason")
        workflow.add_edge("respond", END)

        return workflow.compile(checkpointer=MemorySaver())

    # ---------- 对外接口 ----------

    async def achat(self, user_message: str, user_id: str = "user", **context: Any) -> str:
        """异步对话入口。用 thread_id = user_id 保持跨轮对话历史。"""
        config = {"configurable": {"thread_id": user_id}}
        state = {
            "messages": [HumanMessage(content=user_message)],
            "context": {"user_id": user_id, **context},
            "iteration_count": 0,
        }
        result = await self.graph.ainvoke(state, config=config)
        return result.get("final_response") or ""

    def chat(self, user_message: str, user_id: str = "user", **context: Any) -> str:
        """同步对话入口。"""
        config = {"configurable": {"thread_id": user_id}}
        state = {
            "messages": [HumanMessage(content=user_message)],
            "context": {"user_id": user_id, **context},
            "iteration_count": 0,
        }
        result = self.graph.invoke(state, config=config)
        return result.get("final_response") or ""

    def build_system_prompt(self, skills_block: str = "") -> str:
        """构建系统提示词（供外部使用）。"""
        block = skills_block or self._skills_block()
        return build_system_prompt(self.persona, block)
