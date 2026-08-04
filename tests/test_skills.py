"""技能系统测试。"""

from __future__ import annotations

import pytest

from src.skills.manager import SkillManager


def test_create_and_read(skill_manager: SkillManager):
    skill = skill_manager.create(
        "poem-writer",
        "当用户说写诗时，写一首七言绝句。",
        description="写诗技能",
        trigger="写诗,作诗",
    )
    assert skill.name == "poem-writer"
    assert skill.version == 1

    loaded = skill_manager.read("poem-writer")
    assert loaded is not None
    assert "七言绝句" in loaded.content
    assert loaded.trigger == "写诗,作诗"


def test_create_duplicate_raises(skill_manager: SkillManager):
    skill_manager.create("dup", "内容")
    with pytest.raises(ValueError):
        skill_manager.create("dup", "内容2")


def test_update_increments_version(skill_manager: SkillManager):
    skill_manager.create("skill1", "v1")
    updated = skill_manager.update("skill1", content="v2 内容")
    assert updated is not None
    assert updated.version == 2
    assert updated.content == "v2 内容"

    updated2 = skill_manager.update("skill1", description="新描述")
    assert updated2 is not None
    assert updated2.version == 3
    assert updated2.description == "新描述"


def test_update_missing_returns_none(skill_manager: SkillManager):
    assert skill_manager.update("nope", content="x") is None


def test_delete(skill_manager: SkillManager):
    skill_manager.create("temp", "内容")
    assert skill_manager.delete("temp") is True
    assert skill_manager.read("temp") is None


def test_context_formatting(skill_manager: SkillManager):
    skill_manager.create("s1", "步骤一\n步骤二", description="技能一", trigger="触发词")
    context = skill_manager.get_all_as_context()
    assert "技能: s1" in context
    assert "技能一" in context
    assert "触发词: 触发词" in context
    assert "步骤一" in context
