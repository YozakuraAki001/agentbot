"""Agent 图测试：验证推理循环、工具调用、技能自我修改。"""

from __future__ import annotations

from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.agent.graph import AgentGraph
from src.agent.tools import ToolRegistry
from src.memory.manager import MemoryManager
from src.skills.manager import SkillManager


class FakeLLM(BaseChatModel):
    """可编程 mock LLM：按脚本返回消息。"""

    def __init__(self, script: list[BaseMessage]):
        super().__init__()
        object.__setattr__(self, "script", script)
        object.__setattr__(self, "invoked_messages", [])

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self  # 工具调用由脚本控制

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.invoked_messages.append(messages)
        msg = AIMessage(content="（无脚本）") if not self.script else self.script.pop(0)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    @property
    def _llm_type(self) -> str:
        return "fake"


def make_agent(tmp_path: Path, script: list[BaseMessage]) -> tuple[AgentGraph, ToolRegistry]:
    memory_manager = MemoryManager(tmp_path / "memory")
    skill_manager = SkillManager(tmp_path / "skills")
    registry = ToolRegistry(memory_manager, skill_manager)
    llm = FakeLLM(script)
    agent = AgentGraph(llm=llm, registry=registry, max_iterations=3)
    return agent, registry


def test_simple_reply(tmp_path: Path):
    agent, _ = make_agent(tmp_path, [AIMessage(content="你好！")])
    reply = agent.chat("在吗", user_id="u1")
    assert reply == "你好！"


def test_tool_call_loop(tmp_path: Path):
    """Agent 先调用工具（写记忆），再回复。"""
    script = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "write_memory",
                    "args": {"name": "user-name", "content": "用户叫小明", "type": "user"},
                    "id": "call_1",
                }
            ],
        ),
        AIMessage(content="已记住你叫小明！"),
    ]
    agent, registry = make_agent(tmp_path, script)
    reply = agent.chat("我叫小明", user_id="u1")
    assert reply == "已记住你叫小明！"
    # 验证记忆真的被写入
    mem = registry.memory_manager.read("user-name")
    assert mem is not None
    assert mem.content == "用户叫小明"


def test_self_modification(tmp_path: Path):
    """核心场景：Agent 创建技能 → 技能文件生成 → 下条消息上下文包含新技能。"""
    script = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "create_skill",
                    "args": {
                        "name": "poet",
                        "description": "写诗",
                        "trigger": "写诗",
                        "content": "当用户要求写诗时，创作一首七言绝句。",
                    },
                    "id": "call_1",
                }
            ],
        ),
        AIMessage(content="技能已创建！"),
    ]
    agent, registry = make_agent(tmp_path, script)

    reply = agent.chat("创建一个写诗技能", user_id="u1")
    assert "已创建" in reply or "技能" in reply

    # 技能文件存在
    skill = registry.skill_manager.read("poet")
    assert skill is not None
    assert "七言绝句" in skill.content

    # 技能变更后，系统提示词包含新技能
    skills_block = agent._skills_block()
    assert "poet" in skills_block


def test_iteration_cap(tmp_path: Path):
    """达到最大迭代次数时强制结束（避免无限循环）。"""
    script = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_time",
                    "args": {},
                    "id": f"call_{i}",
                }
            ],
        )
        for i in range(10)
    ]
    agent, _ = make_agent(tmp_path, script)
    reply = agent.chat("测试", user_id="u1")
    assert "抱歉" in reply  # 超限后的兜底回复
    assert len(agent.llm.invoked_messages) <= 4  # 1 初始 + 最多 3 次工具循环


def test_memory_context_injected(tmp_path: Path):
    """用户消息触发记忆检索并注入系统提示词。"""
    memory_manager = MemoryManager(tmp_path / "memory")
    memory_manager.create("tea-pref", "用户喜欢喝茶")
    skill_manager = SkillManager(tmp_path / "skills")
    registry = ToolRegistry(memory_manager, skill_manager)
    llm = FakeLLM([AIMessage(content="好的")])
    agent = AgentGraph(llm=llm, registry=registry)

    agent.chat("我平时喜欢喝茶", user_id="u1")

    # 验证系统提示词包含检索到的记忆
    sys_msgs = [m for m in llm.invoked_messages[0] if m.type == "system"]
    assert sys_msgs
    assert "tea-pref" in sys_msgs[0].content
