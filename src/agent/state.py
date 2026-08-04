"""LangGraph 状态定义。"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Agent 图状态。

    - messages: 累积对话消息（add_messages reducer 追加而非替换）
    - context: 当前回合注入的上下文（发送者信息、已加载技能/记忆）
    - tool_results: 最近一次工具执行结果（keyed by tool call id）
    - final_response: 最终回复文本
    - iteration_count: 推理循环计数（防无限循环）
    """

    messages: Annotated[list[BaseMessage], add_messages]
    context: dict
    tool_results: dict
    final_response: str | None
    iteration_count: int


def initial_state(
    user_id: str = "user",
    group_id: str | None = None,
    message_type: str = "private",
    **extra: object,
) -> AgentState:
    """构造初始状态。"""
    return {
        "messages": [],
        "context": {
            "user_id": user_id,
            "group_id": group_id,
            "message_type": message_type,
            "active_skills": [],
            "relevant_memories": [],
            **extra,
        },
        "tool_results": {},
        "final_response": None,
        "iteration_count": 0,
    }
