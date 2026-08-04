"""主入口：同时启动 OneBot (QQ) 服务与 Web UI，或纯 CLI 模式。

用法:
    uv run python -m src.main            # 启动 QQ + Web
    uv run python -m src.main --cli      # 纯 CLI 对话调试
    uv run python -m src.main --web-only # 仅 Web UI
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from src.agent.graph import AgentGraph
from src.agent.tools import (
    ImageMemoryStore,
    ToolRegistry,
    make_chat_tools,
    make_image_memory_tools,
    make_sandbox_tools,
    set_image_uploader,
    set_onebot_sender,
)
from src.config import PROJECT_ROOT, Settings, load_settings
from src.llm import create_llm
from src.memory.manager import MemoryManager
from src.sandbox.runner import SandboxRunner
from src.skills.manager import SkillManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("main")


def build_agent(settings: Settings) -> tuple[AgentGraph, ToolRegistry]:
    """组装 Agent（stores → tools → llm → graph）。"""
    settings.ensure_dirs()

    memory_manager = MemoryManager(settings.memory_path)
    skill_manager = SkillManager(settings.skills_path)
    sandbox = SandboxRunner(settings.sandbox_path, timeout=settings.sandbox_timeout)
    image_store = ImageMemoryStore(settings.memory_path / "images")
    # 注意: chat 工具必须在图编译前注入（ToolNode 编译时快照工具列表），
    # QQ 发送回调在 run_server 中稍后通过 set_onebot_sender 注入。
    registry = ToolRegistry(
        memory_manager,
        skill_manager,
        extra_tools=[
            *make_sandbox_tools(sandbox),
            *make_image_memory_tools(image_store),
            *make_chat_tools(images_dir=image_store.base_dir),
        ],
        workspace=sandbox.workspace,
        images_dir=image_store.base_dir,
    )
    llm = create_llm(settings)

    agent = AgentGraph(
        llm=llm,
        registry=registry,
        persona=settings.effective_persona,
        max_iterations=settings.max_iterations,
        memory_top_k=settings.memory_top_k,
    )
    return agent, registry


def run_cli(settings: Settings) -> None:
    """命令行交互模式。"""
    agent, _ = build_agent(settings)
    print(
        f"🧠 {settings.effective_persona.name} 已就绪（CLI 模式）。"
        "输入 /exit 退出，/skills 查看技能，/memories 查看记忆。"
    )
    while True:
        try:
            user_input = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见 👋")
            break
        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            print("再见 👋")
            break
        if user_input == "/skills":
            print("技能列表:")
            print(agent.registry.skill_manager.get_all_as_context()[:2000])
            continue
        if user_input == "/memories":
            for m in agent.registry.memory_manager.list_all():
                print(f"- {m.name} [{m.meta.type}] {m.description}")
            continue
        print(f"\n{settings.effective_persona.name} > ", end="", flush=True)
        reply = agent.chat(user_input, user_id="cli-user", channel="cli")
        print(reply)


async def run_server(settings: Settings, web_only: bool = False) -> None:
    """启动 Web（+OneBot）服务。"""
    agent, registry = build_agent(settings)

    # ---- Web UI ----
    import uvicorn
    from fastapi import FastAPI

    from src.web import routes

    app = FastAPI(title=settings.effective_persona.name)
    routes.init_web(
        app,
        agent,
        templates_dir=PROJECT_ROOT / "templates",
        static_dir=PROJECT_ROOT / "static",
        uploads_dir=settings.data_path / "uploads",
    )
    app.include_router(routes.router)

    web_task = asyncio.create_task(
        uvicorn.Server(
            uvicorn.Config(app, host=settings.web_host, port=settings.web_port, log_level="warning")
        ).serve()
    )
    logger.info("Web UI: http://%s:%s", settings.web_host, settings.web_port)

    # ---- OneBot (QQ) ----
    if web_only:
        await web_task
        return

    from src.chat.onebot import OneBotServer

    onebot = OneBotServer(
        agent,
        host=settings.onebot_host,
        port=settings.onebot_port,
        path=settings.onebot_path,
        qq_config=settings.effective_qq_config,
    )

    # 注入 OneBot 回调 + 带图工具
    def _qq_sender(req: dict) -> dict | str:
        target = str(req["target"])
        target_type = req.get("target_type", "private")
        content = str(req["content"])
        if target_type == "group":
            return asyncio.run(onebot.send_msg(group_id=target, message=content))
        return asyncio.run(onebot.send_msg(user_id=target, message=content))

    set_onebot_sender(_qq_sender)
    # 图片上传回调（Web 端）
    from src.web.routes import copy_to_uploads

    def _upload_image(src: Path, name: str) -> str:
        return copy_to_uploads(src, name)

    set_image_uploader(_upload_image)

    onebot_task = asyncio.create_task(onebot.run())

    try:
        done, _ = await asyncio.wait(
            [web_task, onebot_task], return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        for task in (web_task, onebot_task):
            task.cancel()


def main() -> None:
    parser = argparse.ArgumentParser(description="自进化 Agent")
    parser.add_argument("--cli", action="store_true", help="纯 CLI 模式")
    parser.add_argument("--web-only", action="store_true", help="仅启动 Web UI")
    args = parser.parse_args()

    settings = load_settings()

    if args.cli:
        run_cli(settings)
    elif args.web_only:
        asyncio.run(run_server(settings, web_only=True))
    else:
        asyncio.run(run_server(settings))


if __name__ == "__main__":
    main()
