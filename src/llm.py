"""LLM 工厂：创建 OpenAI 兼容的聊天模型。"""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from src.config import Settings


def create_llm(settings: Settings) -> ChatOpenAI:
    """创建 OpenAI 兼容聊天模型（DeepSeek / Qwen / OpenAI / 本地服务均可）。"""
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=60,
    )
