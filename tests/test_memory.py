"""记忆系统测试。"""

from __future__ import annotations

from pathlib import Path

from src.memory.manager import MemoryManager


def test_create_and_read(memory_manager: MemoryManager):
    mem = memory_manager.create(
        "user-preference", "用户喜欢简洁回复", memory_type="user", tags=["chat-style"]
    )
    assert mem.name == "user-preference"
    assert mem.meta.type == "user"

    loaded = memory_manager.read("user-preference")
    assert loaded is not None
    assert loaded.content == "用户喜欢简洁回复"
    assert loaded.meta.tags == ["chat-style"]


def test_update_preserves_created(memory_manager: MemoryManager):
    mem = memory_manager.create("proj-note", "v1 内容")
    created = mem.meta.created
    updated = memory_manager.update("proj-note", content="v2 内容", tags=["x"])
    assert updated is not None
    assert updated.content == "v2 内容"
    assert updated.meta.created == created  # created 不被覆盖
    assert updated.meta.tags == ["x"]


def test_delete(memory_manager: MemoryManager):
    memory_manager.create("temp", "内容")
    assert memory_manager.delete("temp") is True
    assert memory_manager.read("temp") is None
    assert memory_manager.delete("temp") is False


def test_list_filter(memory_manager: MemoryManager):
    memory_manager.create("a", "内容A", memory_type="user", tags=["t1"])
    memory_manager.create("b", "内容B", memory_type="project", tags=["t2"])
    memory_manager.create("c", "内容C", memory_type="user", tags=["t2"])

    assert len(memory_manager.list_all()) == 3
    assert len(memory_manager.list_all(memory_type="user")) == 2
    assert len(memory_manager.list_all(memory_type="project")) == 1
    assert len(memory_manager.list_all(tag="t2")) == 2


def test_search(memory_manager: MemoryManager):
    memory_manager.create("a", "用户喜欢用 Python 写代码")
    memory_manager.create("b", "用户喜欢喝茶")

    results = memory_manager.search("Python")
    assert len(results) == 1
    assert results[0].name == "a"

    # 2-gram 匹配：中文短词也能命中
    results = memory_manager.search("喝茶")
    assert results[0].name == "b"

    results = memory_manager.search("篮球运动")
    assert len(results) == 0  # 完全无关


def test_index_file_generated(memory_manager: MemoryManager, tmp_path: Path):
    memory_manager.create("m1", "内容1")
    index = tmp_path / "memory" / "MEMORY.md"
    assert index.exists()
    assert "m1" in index.read_text(encoding="utf-8")


def test_update_existing_via_create(memory_manager: MemoryManager):
    """同名 create 应覆盖更新。"""
    memory_manager.create("same", "旧内容", memory_type="user")
    memory_manager.create("same", "新内容", memory_type="project")
    loaded = memory_manager.read("same")
    assert loaded is not None
    assert loaded.content == "新内容"
    assert loaded.meta.type == "project"
