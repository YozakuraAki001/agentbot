"""OneBot v11 服务测试：模拟 QQ 客户端连接、消息收发、API 调用。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import websockets
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.agent.graph import AgentGraph
from src.agent.tools import ToolRegistry
from src.chat.onebot import OneBotServer
from src.memory.manager import MemoryManager
from src.models import QQConfig
from src.skills.manager import SkillManager


class FakeLLM(BaseChatModel):
    """固定回复的 mock LLM。"""

    def __init__(self, reply: str = "好的，我记住了！"):
        super().__init__()
        object.__setattr__(self, "reply", reply)

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])

    @property
    def _llm_type(self) -> str:
        return "fake"


async def _make_server(
    tmp_path: Path, qq_config: QQConfig | None = None
) -> tuple[OneBotServer, AgentGraph]:
    memory_manager = MemoryManager(tmp_path / "memory")
    skill_manager = SkillManager(tmp_path / "skills")
    registry = ToolRegistry(memory_manager, skill_manager)
    llm = FakeLLM()
    agent = AgentGraph(llm=llm, registry=registry)
    server = OneBotServer(agent, host="127.0.0.1", port=0, qq_config=qq_config)
    return server, agent


def _private_message(text: str) -> str:
    return json.dumps(
        {
            "post_type": "message",
            "message_type": "private",
            "sub_type": "friend",
            "message_id": 1001,
            "user_id": 123456789,
            "message": text,
            "raw_message": text,
            "sender": {"user_id": 123456789, "nickname": "测试用户"},
        },
        ensure_ascii=False,
    )


async def test_onebot_private_message(tmp_path: Path):
    """模拟 QQ 客户端连接，发送私聊消息，验证回复。"""
    server, _ = await _make_server(tmp_path)

    # 手动启动 serve 监听
    ws_server = await websockets.serve(server._handle_connection, "127.0.0.1", 0)
    actual_port = ws_server.sockets[0].getsockname()[1]
    uri = f"ws://127.0.0.1:{actual_port}"

    async with websockets.connect(uri) as client:
        await client.send(_private_message("你好"))
        raw = await asyncio.wait_for(client.recv(), timeout=5)
        data = json.loads(raw)
        # 回复 API 响应，让 server 的 send_api future 完成
        await client.send(json.dumps({"echo": data.get("echo"), "status": "ok"}))

    assert data["action"] == "send_private_msg"
    assert data["params"]["user_id"] == 123456789
    assert "记住" in data["params"]["message"]

    ws_server.close()
    await ws_server.wait_closed()


async def test_onebot_group_message(tmp_path: Path):
    """群聊消息应回复到群。"""
    server, _ = await _make_server(tmp_path)
    ws_server = await websockets.serve(server._handle_connection, "127.0.0.1", 0)
    actual_port = ws_server.sockets[0].getsockname()[1]

    event = json.loads(_private_message("大家好"))
    event["message_type"] = "group"
    event["group_id"] = 888888

    async with websockets.connect(f"ws://127.0.0.1:{actual_port}") as client:
        await client.send(json.dumps(event, ensure_ascii=False))
        raw = await asyncio.wait_for(client.recv(), timeout=5)
        data = json.loads(raw)
        await client.send(json.dumps({"echo": data.get("echo"), "status": "ok"}))

    assert data["action"] == "send_group_msg"
    assert data["params"]["group_id"] == 888888

    ws_server.close()
    await ws_server.wait_closed()


async def test_heartbeat_ignored(tmp_path: Path):
    """心跳事件不应触发回复。"""
    server, _ = await _make_server(tmp_path)
    ws_server = await websockets.serve(server._handle_connection, "127.0.0.1", 0)
    actual_port = ws_server.sockets[0].getsockname()[1]

    heartbeat = json.dumps({"post_type": "meta_event", "meta_event_type": "heartbeat"})

    async with websockets.connect(f"ws://127.0.0.1:{actual_port}") as client:
        await client.send(heartbeat)
        # 1 秒内不应收到任何消息
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(client.recv(), timeout=1.0)

    ws_server.close()
    await ws_server.wait_closed()


# ============ QQ 行为配置测试 ============


def _recv_or_none(client, timeout: float = 1.0):
    """接收消息，超时返回 None。"""
    try:
        return asyncio.run(asyncio.wait_for(client.recv(), timeout=timeout))
    except Exception:  # noqa: BLE001
        return None


async def _send_and_collect(tmp_path: Path, qq_config: QQConfig, event: dict, wait: float = 1.0):
    """发送事件并收集所有收到的 API 调用。"""
    server, _ = await _make_server(tmp_path, qq_config)
    ws_server = await websockets.serve(server._handle_connection, "127.0.0.1", 0)
    actual_port = ws_server.sockets[0].getsockname()[1]
    received = []

    async with websockets.connect(f"ws://127.0.0.1:{actual_port}") as client:
        await client.send(json.dumps(event, ensure_ascii=False))
        await asyncio.sleep(wait)
        while True:
            try:
                raw = await asyncio.wait_for(client.recv(), timeout=0.2)
                data = json.loads(raw)
                if "action" in data:
                    received.append(data)
                    await client.send(json.dumps({"echo": data.get("echo"), "status": "ok"}))
            except TimeoutError:
                break

    ws_server.close()
    await ws_server.wait_closed()
    return received


async def test_whitelist_users(tmp_path: Path):
    """私聊白名单：非名单内用户的消息被忽略。"""
    cfg = QQConfig(allowed_users=["111"])
    event = json.loads(_private_message("你好"))
    event["user_id"] = 222
    received = await _send_and_collect(tmp_path, cfg, event)
    assert received == []


async def test_whitelist_groups(tmp_path: Path):
    """群白名单：非名单内群的消息被忽略。"""
    cfg = QQConfig(allowed_groups=["888"])
    event = json.loads(_private_message("大家好"))
    event["message_type"] = "group"
    event["group_id"] = 999
    received = await _send_and_collect(tmp_path, cfg, event)
    assert received == []


async def test_require_at(tmp_path: Path):
    """require_at：群聊未 @ Bot 不响应，@ 了才响应。"""
    cfg = QQConfig(self_id="10001", require_at=True)
    bot = {
        "post_type": "message",
        "message_type": "group",
        "sub_type": "normal",
        "message_id": 2001,
        "user_id": 123456789,
        "group_id": 888888,
        "self_id": 10001,
        "message": [
            {"type": "at", "data": {"qq": "10001"}},
            {"type": "text", "data": {"text": "你好"}},
        ],
        "raw_message": "[CQ:at,qq=10001]你好",
        "sender": {"user_id": 123456789, "nickname": "测试用户"},
    }

    # 无 @ → 不响应
    no_at = json.loads(json.dumps(bot))
    no_at["message"] = [{"type": "text", "data": {"text": "你好"}}]
    no_at["raw_message"] = "你好"
    received = await _send_and_collect(tmp_path, cfg, no_at)
    assert received == []

    # 有 @ → 响应
    received = await _send_and_collect(tmp_path, cfg, bot)
    assert received and received[0]["action"] == "send_group_msg"


async def test_prefix_filter(tmp_path: Path):
    """命令前缀：仅响应带前缀的消息，且前缀被去除。"""
    cfg = QQConfig(prefix="!")
    ok_event = json.loads(_private_message("!今天天气"))
    received = await _send_and_collect(tmp_path, cfg, ok_event)
    assert received and received[0]["action"] == "send_private_msg"

    no_prefix = json.loads(_private_message("今天天气"))
    received = await _send_and_collect(tmp_path, cfg, no_prefix)
    assert received == []


async def test_long_message_split(tmp_path: Path):
    """超长回复自动分段发送。"""
    cfg = QQConfig(max_message_length=100)

    class LongLLM(FakeLLM):
        def __init__(self):
            super().__init__(reply="长" * 250)

    server, _ = await _make_server(tmp_path, cfg)
    server.agent.llm = LongLLM()
    ws_server = await websockets.serve(server._handle_connection, "127.0.0.1", 0)
    actual_port = ws_server.sockets[0].getsockname()[1]

    async with websockets.connect(f"ws://127.0.0.1:{actual_port}") as client:
        await client.send(_private_message("你好"))
        chunks = []
        for _ in range(3):
            raw = await asyncio.wait_for(client.recv(), timeout=5)
            data = json.loads(raw)
            assert data["action"] == "send_private_msg"
            chunks.append(data["params"]["message"])
            await client.send(json.dumps({"echo": data.get("echo"), "status": "ok"}))

    assert len(chunks) == 3
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks) == "长" * 250

    ws_server.close()
    await ws_server.wait_closed()


async def test_trigger_keywords_group(tmp_path: Path):
    """群聊关键词触发：含关键词响应，不含忽略。"""
    cfg = QQConfig(self_id="10001", require_at=True, trigger_keywords=["小烧猫"])
    base = {
        "post_type": "message",
        "message_type": "group",
        "sub_type": "normal",
        "message_id": 3001,
        "user_id": 123456,
        "group_id": 888888,
        "self_id": 10001,
        "message": [
            {"type": "at", "data": {"qq": "10001"}},
            {"type": "text", "data": {"text": "小烧猫你好"}},
        ],
        "raw_message": "[CQ:at,qq=10001]小烧猫你好",
        "sender": {"user_id": 123456, "nickname": "测试"},
    }

    # 含关键词 → 响应
    received = await _send_and_collect(tmp_path, cfg, base)
    assert received

    # 不含关键词 → 忽略
    no_kw = json.loads(json.dumps(base))
    no_kw["message"] = [{"type": "at", "data": {"qq": "10001"}}, {"type": "text", "data": {"text": "今天天气不错"}}]
    no_kw["raw_message"] = "[CQ:at,qq=10001]今天天气不错"
    received = await _send_and_collect(tmp_path, cfg, no_kw)
    assert received == []


def test_split_message_unit():
    """消息分段工具。"""
    from src.chat.onebot import OneBotServer

    assert OneBotServer._split_message("abc", 100) == ["abc"]
    assert OneBotServer._split_message("a" * 250, 100) == ["a" * 100, "a" * 100, "a" * 50]
