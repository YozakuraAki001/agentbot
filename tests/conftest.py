"""pytest 共享 fixture。"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.memory.manager import MemoryManager
from src.skills.manager import SkillManager


@pytest.fixture()
def memory_manager(tmp_path: Path) -> MemoryManager:
    return MemoryManager(tmp_path / "memory")


@pytest.fixture()
def skill_manager(tmp_path: Path) -> SkillManager:
    return SkillManager(tmp_path / "skills")
