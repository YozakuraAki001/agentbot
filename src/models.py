"""共享数据模型。"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

MemoryType = Literal["user", "project", "feedback", "reference"]


class MemoryMeta(BaseModel):
    """记忆 frontmatter 元数据。"""

    type: MemoryType = "user"
    tags: list[str] = Field(default_factory=list)
    created: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    updated: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class Memory(BaseModel):
    """一条记忆。"""

    name: str
    description: str = ""
    content: str
    meta: MemoryMeta = Field(default_factory=MemoryMeta)


class Persona(BaseModel):
    """Agent 人格配置（来自 config.yaml 的 agent 段）。"""

    name: str = "小烧猫"
    description: str = "你是一个可爱的小猫。"
    style: list[str] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)


class QQConfig(BaseModel):
    """QQ 消息行为配置（来自 config.yaml 的 qq 段）。"""

    self_id: str = ""          # Bot 自己的 QQ 号（用于识别 @ 自己）
    allowed_users: list[str] = Field(default_factory=list)   # 私聊白名单（空 = 全部）
    allowed_groups: list[str] = Field(default_factory=list)  # 群白名单（空 = 全部）
    require_at: bool = False   # 群聊中是否必须 @ Bot 才响应
    trigger_keywords: list[str] = Field(default_factory=list)  # 群聊关键词触发（消息中含任一即响应，空 = 全部）
    prefix: str = ""           # 命令前缀（如 "!"），仅响应此前缀开头的消息（空 = 全部）
    max_message_length: int = 4500  # 单条消息最大字符数，超长自动分段发送


class SkillMeta(BaseModel):
    """技能 frontmatter 元数据。"""

    name: str
    description: str = ""
    trigger: str = ""
    version: int = 1
    created: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    updated: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class Skill(BaseModel):
    """一个技能。"""

    name: str
    description: str = ""
    trigger: str = ""
    content: str
    version: int = 1
    created: str = ""
    updated: str = ""


class ChatMessage(BaseModel):
    """聊天消息 (Web UI / CLI 通用)。"""

    user_id: str = "web-user"
    group_id: str | None = None
    message_type: Literal["private", "group"] = "private"
    content: str


class ChatReply(BaseModel):
    """Agent 回复。"""

    content: str
    tool_calls: list[str] = Field(default_factory=list)
