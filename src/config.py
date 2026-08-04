"""全局配置管理。

配置来源与优先级（高 → 低）：
1. config.yaml（主配置文件，含 LLM key 与 Agent 人格）
2. .env / 环境变量（可覆盖 config.yaml 未配置的字段）
3. 字段默认值
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.models import Persona, QQConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# config.yaml 嵌套结构 → Settings 扁平字段的映射
_YAML_TO_SETTINGS: dict[str, dict[str, str]] = {
    "llm": {
        "base_url": "llm_base_url",
        "api_key": "llm_api_key",
        "model": "llm_model",
        "temperature": "llm_temperature",
        "max_tokens": "llm_max_tokens",
    },
    "onebot": {
        "host": "onebot_host",
        "port": "onebot_port",
        "path": "onebot_path",
    },
    "web": {
        "host": "web_host",
        "port": "web_port",
    },
}


def _load_config_yaml() -> dict[str, Any]:
    """读取 config.yaml，展平为 Settings 字段名。"""
    if not CONFIG_PATH.exists():
        return {}
    try:
        data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"config.yaml 解析失败: {e}") from e

    flat: dict[str, Any] = {}
    for section, fields in _YAML_TO_SETTINGS.items():
        section_data = data.get(section) or {}
        for yaml_key, settings_key in fields.items():
            if yaml_key in section_data and section_data[yaml_key] is not None:
                flat[settings_key] = section_data[yaml_key]

    # agent 段：组装 Persona 对象
    agent_data = data.get("agent") or {}
    if agent_data:
        flat["persona"] = Persona(
            name=str(agent_data.get("name") or "小助手"),
            description=str(agent_data.get("persona") or "你是一个乐于助人的 AI 助手。").strip(),
            style=[str(s) for s in (agent_data.get("style") or [])],
            rules=[str(r) for r in (agent_data.get("rules") or [])],
        )
        if agent_data.get("max_iterations") is not None:
            flat["max_iterations"] = int(agent_data["max_iterations"])

    # qq 段：组装 QQConfig 对象
    qq_data = data.get("qq") or {}
    if qq_data:
        flat["qq_config"] = QQConfig(
            self_id=str(qq_data.get("self_id") or ""),
            allowed_users=[str(u) for u in (qq_data.get("allowed_users") or [])],
            allowed_groups=[str(g) for g in (qq_data.get("allowed_groups") or [])],
            require_at=bool(qq_data.get("require_at", False)),
            trigger_keywords=[str(k) for k in (qq_data.get("trigger_keywords") or [])],
            prefix=str(qq_data.get("prefix") or ""),
            max_message_length=int(qq_data.get("max_message_length") or 4500),
        )

    # 顶层字段（目录等）
    for key in ("skills_dir", "memory_dir", "data_dir", "sandbox_dir", "memory_top_k"):
        if data.get(key) is not None:
            flat[key] = data[key]
    return flat


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- LLM (OpenAI 兼容 API，默认 DeepSeek) ----
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 4096

    # ---- OneBot v11 (反向 WebSocket) ----
    onebot_host: str = "0.0.0.0"
    onebot_port: int = 8765
    onebot_path: str = "/ws/"

    # ---- Web UI ----
    web_host: str = "0.0.0.0"
    web_port: int = 8000

    # ---- Agent ----
    max_iterations: int = 8

    # ---- 人格（来自 config.yaml 的 agent 段）----
    persona: Persona | None = None
    bot_name: str | None = None  # 可选覆盖 persona.name

    # ---- QQ 行为（来自 config.yaml 的 qq 段）----
    qq_config: QQConfig | None = None

    @property
    def effective_qq_config(self) -> QQConfig:
        """解析 QQ 配置（config.yaml 的 qq 段）。"""
        return self.qq_config or QQConfig()

    # ---- 目录 ----
    skills_dir: str = "skills"
    memory_dir: str = "memory"
    data_dir: str = "data"
    sandbox_dir: str = "sandbox"

    # ---- 沙箱 ----
    sandbox_timeout: int = 15

    # ---- 记忆检索 ----
    memory_top_k: int = 5

    @property
    def skills_path(self) -> Path:
        return PROJECT_ROOT / self.skills_dir

    @property
    def memory_path(self) -> Path:
        return PROJECT_ROOT / self.memory_dir

    @property
    def data_path(self) -> Path:
        return PROJECT_ROOT / self.data_dir

    @property
    def sandbox_path(self) -> Path:
        return PROJECT_ROOT / self.sandbox_dir

    @property
    def effective_persona(self) -> Persona:
        """解析人格配置。persona 优先于 bot_name，bot_name 仅作为缺省回退。"""
        if self.persona is not None:
            return self.persona
        if self.bot_name:
            return Persona(name=self.bot_name)
        return Persona()

    def ensure_dirs(self) -> None:
        """确保所有运行时目录存在。"""
        for p in (self.skills_path, self.memory_path, self.data_path, self.sandbox_path):
            p.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    """加载配置：config.yaml 提供基础值，.env / 环境变量覆盖。"""
    return Settings(**_load_config_yaml())
