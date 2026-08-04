"""OneBot v11 反向 WebSocket 服务。

协议要点：
- Bot 是 WebSocket **服务端**，QQ 客户端（LLOneBot 等）主动连接
- 客户端连接后持续推送事件（消息/心跳），路径 = config.onebot_path
- Bot 通过同一连接发送 API 调用（send_private_msg / send_group_msg）
- 支持多个客户端连接，回复发送到「消息来源」的那个连接
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any

import websockets
from websockets.asyncio.server import ServerConnection

from src.agent.graph import AgentGraph
from src.models import QQConfig

logger = logging.getLogger(__name__)


@dataclass
class OneBotEvent:
    """OneBot v11 入站事件（仅关心消息事件）。"""

    post_type: str
    message_type: str | None
    sub_type: str
    message_id: int
    user_id: str
    group_id: str | None
    raw_message: str
    sender_nickname: str
    self_id: str = ""
    message_parts: list[dict] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OneBotEvent:
        sender = data.get("sender", {})
        message = data.get("message", "")
        return cls(
            post_type=data.get("post_type", ""),
            message_type=data.get("message_type"),
            sub_type=data.get("sub_type", ""),
            message_id=int(data.get("message_id", 0)),
            user_id=str(data.get("user_id", "")),
            group_id=str(data["group_id"]) if data.get("group_id") else None,
            raw_message=data.get("raw_message", ""),
            sender_nickname=sender.get("nickname", "") or sender.get("card", ""),
            self_id=str(data.get("self_id", "")),
            message_parts=message if isinstance(message, list) else None,
        )

    @property
    def is_message(self) -> bool:
        return self.post_type == "message"

    def is_at(self, bot_qq: str) -> bool:
        """消息中是否 @ 了指定 QQ 号。"""
        if not self.message_parts:
            # 无结构化消息段时，回退到 CQ 码文本检测
            return f"[CQ:at,qq={bot_qq}" in self.raw_message
        return any(
            part.get("type") == "at" and str(part.get("data", {}).get("qq", "")) == str(bot_qq)
            for part in self.message_parts
        )

    def extract_images(self) -> list[dict]:
        """提取消息中的图片段。返回 [{"url": "...", "file": "..."}, ...]。"""
        if not self.message_parts:
            return []
        return [
            part.get("data", {})
            for part in self.message_parts
            if part.get("type") == "image"
        ]

    def extract_text(self) -> str:
        """提取消息中的纯文本（不含 CQ 码）。"""
        if not self.message_parts:
            return self.raw_message
        parts = []
        for part in self.message_parts:
            if part.get("type") == "text":
                parts.append(part.get("data", {}).get("text", ""))
        return " ".join(parts).strip()


class OneBotServer:
    """OneBot v11 WebSocket 服务端。"""

    def __init__(
        self,
        agent: AgentGraph,
        host: str = "0.0.0.0",
        port: int = 8765,
        path: str = "/ws/",
        qq_config: QQConfig | None = None,
    ):
        self.agent = agent
        self.host = host
        self.port = port
        self.path = path
        self.qq_config = qq_config or QQConfig()
        # 每个连接的 `连接标识 -> websocket` 映射
        self._connections: dict[str, ServerConnection] = {}
        self._seq = 0
        self._api_waiters: dict[int, asyncio.Future] = {}
        self._stop = asyncio.Event()

    # ---------- 生命周期 ----------

    async def run(self) -> None:
        """启动并阻塞运行。"""
        logger.info("OneBot 服务启动: ws://%s:%s%s", self.host, self.port, self.path)
        async with websockets.serve(self._handle_connection, self.host, self.port):
            await self._stop.wait()

    def shutdown(self) -> None:
        self._stop.set()

    # ---------- 连接处理 ----------

    async def _handle_connection(self, ws: ServerConnection) -> None:
        conn_id = f"conn-{id(ws):x}"
        self._connections[conn_id] = ws
        logger.info("OneBot 客户端已连接: %s (%s)", conn_id, ws.remote_address)
        try:
            async for raw in ws:
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    logger.warning("无法解析的 JSON: %s", raw[:200])
                    continue
                # 并发处理：接收循环必须持续运行，
                # 否则等待 API 响应（如 send_msg）时会阻塞读取 echo 回复
                asyncio.create_task(self._dispatch(ws, data))
        except websockets.ConnectionClosed:
            pass
        finally:
            self._connections.pop(conn_id, None)
            logger.info("OneBot 客户端断开: %s", conn_id)

    async def _dispatch(self, ws: ServerConnection, data: dict[str, Any]) -> None:
        """分发事件或 API 响应。"""
        # API 响应：带 echo 且无 post_type
        if "echo" in data and "post_type" not in data:
            echo = int(data.get("echo", -1))
            fut = self._api_waiters.pop(echo, None)
            if fut and not fut.done():
                fut.set_result(data)
            return

        event = OneBotEvent.from_dict(data)
        if not event.is_message:
            return  # 心跳、生命周期等事件忽略

        # 过滤：白名单 / @ 触发 / 前缀
        if not self._should_respond(event):
            return

        # 构建发往 LLM 的消息文本
        text = event.extract_text()
        images = event.extract_images()

        # 去除命令前缀
        if self.qq_config.prefix and text:
            text = text[len(self.qq_config.prefix) :].strip()

        if not text and not images:
            return

        # 图片提示
        if images:
            image_desc = "\n".join(
                f"- 图片 {i+1}: {img.get('url', img.get('file', '未知'))}"
                for i, img in enumerate(images)
            )
            if text:
                text = f"{text}\n\n[此消息含图片]\n{image_desc}\n（用户发送了图片，请结合文字描述处理）"
            else:
                text = (
                    f"[纯图片消息]\n{image_desc}\n"
                    "回复时先询问用户这张图片的内容，不要调用工具。收到描述后，再用 save_image_memory 保存。"
                )

        logger.info(
            "[%s] %s(%s): %s",
            "群聊" if event.message_type == "group" else "私聊",
            event.sender_nickname or event.user_id,
            event.user_id,
            text[:120],
        )

        try:
            reply = await self.agent.achat(
                text,
                user_id=event.user_id,
                group_id=event.group_id,
                message_type=event.message_type or "private",
                channel="onebot",
                sender_nickname=event.sender_nickname,
                self_id=event.self_id or self.qq_config.self_id,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Agent 处理消息出错")
            reply = "抱歉，我处理这条消息时出错了。"
            await self.send_private_msg(event.user_id, reply)
            return

        if not reply:
            return
        if event.message_type == "group" and event.group_id:
            await self.send_group_msg(event.group_id, reply)
        else:
            await self.send_private_msg(event.user_id, reply)

    # ---------- 消息过滤 ----------

    def _should_respond(self, event: OneBotEvent) -> bool:
        """根据配置决定是否响应这条消息。"""
        cfg = self.qq_config

        # 私聊白名单
        if cfg.allowed_users and event.user_id not in cfg.allowed_users:
            logger.debug("用户 %s 不在白名单，忽略", event.user_id)
            return False

        if event.message_type == "group":
            # 群白名单
            if cfg.allowed_groups and (event.group_id is None or event.group_id not in cfg.allowed_groups):
                logger.debug("群 %s 不在白名单，忽略", event.group_id)
                return False
            # 关键词触发（设置了关键词时，群聊消息必须含至少一个关键词）
            if cfg.trigger_keywords and not any(
                k in event.raw_message for k in cfg.trigger_keywords
            ):
                logger.debug("群消息不含触发关键词 %s，忽略", cfg.trigger_keywords)
                return False
            # 群聊必须 @ Bot
            if cfg.require_at:
                bot_qq = cfg.self_id or event.self_id
                if not bot_qq or not event.is_at(bot_qq):
                    logger.debug("未 @ Bot，忽略群消息")
                    return False

        # 命令前缀
        if cfg.prefix and not event.raw_message.lstrip().startswith(cfg.prefix):
            logger.debug("无前缀「%s」，忽略", cfg.prefix)
            return False

        return True

    # ---------- API 调用 ----------

    async def _send_api(self, ws: ServerConnection, action: str, params: dict) -> dict:
        """向指定连接发送 API 调用并等待响应。"""
        self._seq += 1
        echo = self._seq
        fut: asyncio.Future = asyncio.get_event_loop().create_future()
        self._api_waiters[echo] = fut
        await ws.send(json.dumps({"action": action, "params": params, "echo": echo}))
        try:
            return await asyncio.wait_for(fut, timeout=10.0)
        except TimeoutError:
            self._api_waiters.pop(echo, None)
            logger.warning("API 调用 %s 超时（客户端 %s 未响应）", action, ws.remote_address)
            return {"status": "timeout", "retcode": -1}

    async def send_private_msg(self, user_id: str, message: str) -> dict:
        """发送私聊消息。"""
        return await self.send_msg(user_id=user_id, message=message)

    async def send_group_msg(self, group_id: str, message: str) -> dict:
        """发送群聊消息。"""
        return await self.send_msg(group_id=group_id, message=message)

    async def send_image(self, user_id: str, file_path: str) -> dict:
        """发送图片到私聊。file_path 为本地绝对路径，LLOneBot 自动上传。"""
        import pathlib

        p = pathlib.Path(file_path).resolve()
        if not p.exists():
            return {"status": "error", "message": f"文件不存在: {file_path}"}
        cq = f"[CQ:image,file=file:///{p.as_posix()}]"
        return await self.send_msg(user_id=user_id, message=cq)

    async def send_group_image(self, group_id: str, file_path: str) -> dict:
        """发送图片到群聊。"""
        import pathlib

        p = pathlib.Path(file_path).resolve()
        if not p.exists():
            return {"status": "error", "message": f"文件不存在: {file_path}"}
        cq = f"[CQ:image,file=file:///{p.as_posix()}]"
        return await self.send_msg(group_id=group_id, message=cq)

    async def send_msg(
        self, message: str, user_id: str | None = None, group_id: str | None = None
    ) -> dict:
        """发送消息（与 LLOneBot 兼容），超长自动分段，含 CQ 码时用 array 格式。"""
        if not self._connections:
            logger.warning("没有 OneBot 客户端连接，消息发送失败")
            return {"status": "no_connection"}
        ws = next(iter(self._connections.values()))
        if group_id:
            action, target_key = "send_group_msg", "group_id"
            target = int(group_id)
        elif user_id:
            action, target_key = "send_private_msg", "user_id"
            target = int(user_id)
        else:
            return {"status": "invalid_target"}

        for chunk in self._split_message(message, self.qq_config.max_message_length):
            msg_content = _to_message_format(chunk)
            params = {target_key: target, "message": msg_content}
            result = await self._send_api(ws, action, params)
            if result.get("status") == "timeout":
                return result
        return {"status": "ok"}

    @staticmethod
    def _split_message(message: str, limit: int) -> list[str]:
        """按字符数分段长消息。"""
        limit = limit or 4500
        if len(message) <= limit:
            return [message]
        chunks = []
        rest = message
        while len(rest) > limit:
            chunks.append(rest[:limit])
            rest = rest[limit:]
        if rest:
            chunks.append(rest)
        return chunks


# ---- CQ 码 → array 消息段转换 ----


def _to_message_format(text: str) -> list[dict] | str:
    """CQ 码转 OneBot array 格式。纯文本保持 string 以节省带宽。"""
    import re

    if "[CQ:" not in text:
        return text

    segments = []
    last = 0
    for m in re.finditer(r"\[CQ:(\w+),([^\]]*)\]", text):
        if m.start() > last:
            segments.append({"type": "text", "data": {"text": text[last : m.start()]}})
        cq_type = m.group(1)
        data = {}
        for part in m.group(2).split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                data[k.strip()] = v.strip()
        segments.append({"type": cq_type, "data": data})
        last = m.end()
    if last < len(text):
        segments.append({"type": "text", "data": {"text": text[last:]}})
    return segments

    async def get_group_list(self) -> dict:
        """获取群列表（供 Web UI 使用）。"""
        if not self._connections:
            return {"groups": []}
        ws = next(iter(self._connections.values()))
        return await self._send_api(ws, "get_group_list", {})
