"""FastAPI 路由：Web UI + SSE 流式聊天 + 图片上传/服务。"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from pathlib import Path

from fastapi import APIRouter, Request, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.agent.graph import AgentGraph

logger = logging.getLogger(__name__)

router = APIRouter()
_templates: Jinja2Templates | None = None
_agent: AgentGraph | None = None
_uploads_dir: Path | None = None


def init_web(
    app: object,
    agent: AgentGraph,
    templates_dir: Path,
    static_dir: Path,
    uploads_dir: Path | None = None,
) -> None:
    """初始化 Web 组件。"""
    global _templates, _agent, _uploads_dir
    _agent = agent
    _templates = Jinja2Templates(directory=str(templates_dir))
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    if uploads_dir:
        uploads_dir.mkdir(parents=True, exist_ok=True)
        _uploads_dir = uploads_dir
        app.mount("/uploads", StaticFiles(directory=str(uploads_dir)), name="uploads")


@router.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """聊天主页。"""
    if _templates is None:
        return HTMLResponse("<h1>Web 未初始化</h1>")
    return _templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"bot_name": _agent.bot_name if _agent else "Agent"},
    )


@router.get("/api/health")
async def health() -> dict:
    return {"status": "ok"}


@router.post("/api/upload")
async def upload_image(file: UploadFile) -> dict:
    """上传图片（Web 端）。保存到 data/uploads/，返回可访问的 URL。"""
    if _uploads_dir is None:
        return {"ok": False, "error": "上传未启用"}
    if not file.filename:
        return {"ok": False, "error": "缺少文件名"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"):
        return {"ok": False, "error": f"不支持的图片格式: {suffix}"}

    import uuid

    name = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    dest = _uploads_dir / name
    dest.write_bytes(await file.read())
    return {"ok": True, "url": f"/uploads/{name}", "name": name}


def copy_to_uploads(src: Path, name: str | None = None) -> str:
    """将文件复制到 uploads 目录，返回可访问的 URL。供 agent 工具调用。"""
    if _uploads_dir is None:
        raise RuntimeError("uploads 目录未初始化")
    name = name or src.name
    dest = _uploads_dir / name
    shutil.copy2(src, dest)
    return f"/uploads/{name}"


@router.post("/api/chat")
async def chat(request: Request) -> StreamingResponse:
    """SSE 流式聊天。

    请求体: {"message": "...", "user_id": "..."}
    响应: SSE 事件流，data 为 JSON: {"delta": "...", "done": true}
    """
    body = await request.json()
    message = (body.get("message") or "").strip()
    user_id = body.get("user_id") or "web-user"

    if not message:
        return StreamingResponse(
            iter([json.dumps({"delta": "", "done": True})]), media_type="text/event-stream"
        )

    async def gen():
        if _agent is None:
            yield _sse({"delta": "Agent 未初始化", "done": True})
            return
        # 先执行 agent 获取完整回复（模型不支持流式工具循环，简化处理）
        reply = await _agent.achat(message, user_id=user_id, channel="web")
        # 分块输出实现打字机效果
        for i in range(0, len(reply), 8):
            yield _sse({"delta": reply[i : i + 8], "done": False})
            await asyncio.sleep(0.01)
        yield _sse({"delta": "", "done": True})

    return StreamingResponse(gen(), media_type="text/event-stream")


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
