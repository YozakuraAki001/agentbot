"""端到端测试：mock OpenAI API + 真实 Agent 链路。

验证完整流程：聊天请求 → LLM 返回工具调用 → 工具执行写入记忆/技能文件 →
LLM 返回最终回复 → 回复返回用户。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI, Request
from langchain_openai import ChatOpenAI

from src.agent.graph import AgentGraph
from src.agent.tools import ToolRegistry, make_chat_tools, set_onebot_sender
from src.memory.manager import MemoryManager
from src.skills.manager import SkillManager

# 模拟 LLM 响应脚本：第一个请求返回写记忆工具调用，第二个返回最终回复
RESPONSE_SCRIPT: list[dict] = []


def _tool_call_response(call_id: str, name: str, args: dict, content: str) -> dict:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "mock-model",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }


def _text_response(content: str) -> dict:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "mock-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }


def create_mock_app() -> FastAPI:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        # 检查系统提示词是否包含技能上下文（验证自我修改生效）
        system_content = next(
            (m["content"] for m in body.get("messages", []) if m["role"] == "system"), ""
        )
        if "poet-skill" in system_content:
            return _text_response("检测到 poet-skill 已在上下文中 ✅")
        if RESPONSE_SCRIPT:
            return RESPONSE_SCRIPT.pop(0)
        return _text_response("（mock 脚本已耗尽）")

    return app


@pytest.fixture()
def mock_llm_server():
    """启动 mock OpenAI 服务器，返回 base_url。"""
    app = create_mock_app()
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        import time

        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}/v1"
    server.should_exit = True
    thread.join(timeout=5)


def make_real_agent(tmp_path: Path, base_url: str) -> AgentGraph:
    memory_manager = MemoryManager(tmp_path / "memory")
    skill_manager = SkillManager(tmp_path / "skills")
    registry = ToolRegistry(memory_manager, skill_manager)
    llm = ChatOpenAI(
        model="mock-model",
        base_url=base_url,
        api_key="sk-mock",
        temperature=0,
        max_tokens=256,
    )
    return AgentGraph(llm=llm, registry=registry)


@pytest.mark.asyncio
async def test_e2e_memory_roundtrip(tmp_path: Path, mock_llm_server):
    """端到端：聊天 → 写记忆工具调用 → 记忆文件生成 → 回复。"""
    RESPONSE_SCRIPT.clear()
    RESPONSE_SCRIPT.append(
        _tool_call_response(
            "call_mem_1",
            "write_memory",
            {
                "name": "coffee-pref",
                "content": "用户喜欢喝咖啡",
                "type": "user",
                "description": "用户饮品偏好",
            },
            None,
        )
    )
    RESPONSE_SCRIPT.append(_text_response("好的，我记住你喜欢喝咖啡了 ☕"))

    agent = make_real_agent(tmp_path, mock_llm_server)
    reply = await agent.achat("我喜欢喝咖啡", user_id="e2e-user")

    assert "咖啡" in reply
    mem = agent.registry.memory_manager.read("coffee-pref")
    assert mem is not None
    assert mem.content == "用户喜欢喝咖啡"
    assert mem.meta.type == "user"


@pytest.mark.asyncio
async def test_e2e_skill_creation_and_effect(tmp_path: Path, mock_llm_server):
    """端到端：创建技能 → 技能文件生成 → 下一条消息的上下文包含新技能。"""
    RESPONSE_SCRIPT.clear()
    RESPONSE_SCRIPT.append(
        _tool_call_response(
            "call_skill_1",
            "create_skill",
            {
                "name": "poet-skill",
                "description": "写诗技能",
                "trigger": "写诗",
                "content": "当用户说写诗时，创作七言绝句。",
            },
            None,
        )
    )
    RESPONSE_SCRIPT.append(_text_response("技能 poet-skill 已创建 ✅"))

    agent = make_real_agent(tmp_path, mock_llm_server)

    # 第一轮：创建技能
    reply1 = await agent.achat("创建一个写诗技能", user_id="e2e-user")
    assert "poet-skill" in reply1
    skill = agent.registry.skill_manager.read("poet-skill")
    assert skill is not None
    assert "七言绝句" in skill.content

    # 第二轮：验证技能已注入上下文（mock server 检测到会回复特定文本）
    reply2 = await agent.achat("给我写首诗", user_id="e2e-user")
    assert "检测到 poet-skill 已在上下文中" in reply2


@pytest.mark.asyncio
async def test_e2e_qq_chat_tools_execute_in_graph(tmp_path: Path, mock_llm_server):
    """端到端：chat 工具编译时注入后，图中可真正执行 send_qq_image（回归 ToolNode 快照 bug）。"""
    sent: list[dict] = []
    img_path = tmp_path / "img" / "cat.png"
    img_path.parent.mkdir(parents=True)
    img_path.write_bytes(b"fake-png")

    memory_manager = MemoryManager(tmp_path / "memory")
    skill_manager = SkillManager(tmp_path / "skills")
    registry = ToolRegistry(
        memory_manager,
        skill_manager,
        extra_tools=make_chat_tools(images_dir=tmp_path / "img"),
    )
    llm = ChatOpenAI(
        model="mock-model",
        base_url=mock_llm_server,
        api_key="sk-mock",
        temperature=0,
        max_tokens=256,
    )
    agent = AgentGraph(llm=llm, registry=registry)

    def sender(req: dict) -> dict:
        sent.append(req)
        return {"status": "ok"}

    set_onebot_sender(sender)

    RESPONSE_SCRIPT.clear()
    RESPONSE_SCRIPT.append(
        _tool_call_response(
            "call_img_1",
            "send_qq_image",
            {
                "file_path": str(img_path),
                "target": "714962994",
                "target_type": "private",
            },
            None,
        )
    )
    RESPONSE_SCRIPT.append(_text_response("图片已发送喵"))

    reply = await agent.achat(
        "把这张图发给 714962994", user_id="qq-user", channel="onebot"
    )

    assert sent, "send_qq_image 应通过 ToolNode 真正执行"
    assert "[CQ:image" in sent[0]["content"], f"CQ 码缺失: {sent[0]}"
    assert "714962994" in reply or "已发送" in reply
    set_onebot_sender(None)
