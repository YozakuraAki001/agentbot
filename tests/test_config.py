"""配置系统测试：config.yaml 加载、优先级、人格解析。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.config import CONFIG_PATH, Settings, load_settings
from src.models import Persona

# 本机 .env 可能设置了 LLM_* 等变量，测试中用 _env_file=None 隔离
_CLEAN_ENV = {
    "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "LLM_TEMPERATURE", "LLM_MAX_TOKENS",
    "ONEBOT_HOST", "ONEBOT_PORT", "ONEBOT_PATH",
    "WEB_HOST", "WEB_PORT", "BOT_NAME", "MAX_ITERATIONS",
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch):
    for var in _CLEAN_ENV:
        monkeypatch.delenv(var, raising=False)


def test_default_settings():
    """无 config.yaml / .env 时的默认值。"""
    from src.models import Persona

    s = Settings(_env_file=None)
    default_persona = Persona()  # models.py 里的默认值
    assert s.llm_model == "deepseek-chat"
    assert s.llm_base_url == "https://api.deepseek.com/v1"
    assert s.max_iterations == 8
    assert s.effective_persona.name == default_persona.name
    assert s.effective_persona.description == default_persona.description


def test_yaml_mapping():
    """config.yaml 嵌套结构正确映射到 Settings 扁平字段。"""
    from src.config import _load_config_yaml

    flat = _load_config_yaml()
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert flat["llm_api_key"] == data["llm"]["api_key"]
    assert flat["llm_base_url"] == data["llm"]["base_url"]
    assert flat["llm_model"] == data["llm"]["model"]
    assert flat["onebot_port"] == data["onebot"]["port"]
    assert flat["web_port"] == data["web"]["port"]
    assert flat["skills_dir"] == data["skills_dir"]
    # agent 段 → Persona
    persona = flat["persona"]
    assert isinstance(persona, Persona)
    assert persona.name == data["agent"]["name"]
    assert persona.description == data["agent"]["persona"].strip()
    assert persona.style == data["agent"]["style"]
    assert persona.rules == data["agent"]["rules"]
    assert "max_iterations" in flat


def test_load_settings_from_yaml():
    """load_settings 读取 config.yaml 的值。"""
    s = load_settings()
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert s.llm_api_key == data["llm"]["api_key"]
    assert s.effective_persona.name == data["agent"]["name"]
    assert s.effective_persona.style == data["agent"]["style"]


def test_effective_persona():
    """人格解析：config.yaml 的 agent 段 → Persona 模型。"""
    s = load_settings()
    persona = s.effective_persona
    assert isinstance(persona, Persona)
    assert persona.description  # 有非空的描述
    assert persona.style  # 有风格列表
    assert len(persona.rules) >= 2


def test_persona_in_system_prompt():
    """人格内容注入系统提示词。"""
    from src.agent.prompts import build_system_prompt

    persona = Persona(
        name="测试君",
        description="一个严肃的测试人格。",
        style=["回复必须带引用"],
        rules=["禁止使用 emoji"],
    )
    prompt = build_system_prompt(persona, "（无技能）")
    assert "测试君" in prompt
    assert "一个严肃的测试人格。" in prompt
    assert "回复必须带引用" in prompt
    assert "禁止使用 emoji" in prompt


def test_env_fallback_when_yaml_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """config.yaml 缺失时，.env 仍可作为补充配置源。"""
    monkeypatch.setattr("src.config.CONFIG_PATH", tmp_path / "nope.yaml")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    s = load_settings()
    assert s.llm_model == "env-model"
