"""基于 Markdown 文件的技能管理。

每个技能是一个 `.md` 文件，包含 YAML frontmatter：

```markdown
---
name: skill-name
description: 一句话描述
trigger: 触发关键词
version: 1
created: ...
updated: ...
---

技能正文（Markdown 指令）
```

文件名 = 技能名 + `.md`。
"""

from __future__ import annotations

import re
from pathlib import Path

import frontmatter

from src.models import Skill, SkillMeta


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9一-鿿_-]+", "-", name.strip())
    return slug.strip("-_") or "skill"


class SkillManager:
    """技能 CRUD 管理器。"""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, name: str) -> Path:
        return self.base_dir / f"{_slugify(name)}.md"

    def _load(self, path: Path) -> Skill | None:
        try:
            post = frontmatter.load(path)
        except Exception:
            return None
        meta = post.metadata
        return Skill(
            name=meta.get("name", path.stem),
            description=meta.get("description", ""),
            trigger=meta.get("trigger", ""),
            content=post.content.strip(),
            version=int(meta.get("version", 1)),
            created=meta.get("created", ""),
            updated=meta.get("updated", ""),
        )

    def _dump(self, skill: Skill) -> str:
        meta = SkillMeta(
            name=skill.name,
            description=skill.description,
            trigger=skill.trigger,
            version=skill.version,
            created=skill.created,
            updated=skill.updated,
        )
        post = frontmatter.Post(content=skill.content, **meta.model_dump())
        return frontmatter.dumps(post)

    # ---------- CRUD ----------

    def create(
        self, name: str, content: str, description: str = "", trigger: str = ""
    ) -> Skill:
        """创建技能。若同名已存在则抛 ValueError。"""
        path = self._path_for(name)
        if path.exists():
            raise ValueError(f"技能 {name} 已存在，请用 update_skill 修改")
        skill = Skill(
            name=_slugify(name),
            description=description,
            trigger=trigger,
            content=content.strip(),
        )
        path.write_text(self._dump(skill), encoding="utf-8")
        return skill

    def read(self, name: str) -> Skill | None:
        """读取技能。"""
        path = self._path_for(name)
        if not path.exists():
            return None
        return self._load(path)

    def update(
        self,
        name: str,
        content: str | None = None,
        description: str | None = None,
        trigger: str | None = None,
    ) -> Skill | None:
        """更新技能（部分字段），version +1。"""
        existing = self.read(name)
        if existing is None:
            return None
        skill = Skill(
            name=existing.name,
            description=description if description is not None else existing.description,
            trigger=trigger if trigger is not None else existing.trigger,
            content=content.strip() if content is not None else existing.content,
            version=existing.version + 1,
            created=existing.created,
            updated=existing.updated or existing.created,
        )
        self._path_for(name).write_text(self._dump(skill), encoding="utf-8")
        return skill

    def delete(self, name: str) -> bool:
        """删除技能。"""
        path = self._path_for(name)
        if not path.exists():
            return False
        path.unlink()
        return True

    def list_all(self) -> list[Skill]:
        """列出所有技能。"""
        skills = []
        for path in sorted(self.base_dir.glob("*.md")):
            skill = self._load(path)
            if skill is not None:
                skills.append(skill)
        return skills

    def get_all_as_context(self) -> str:
        """将全部技能格式化为系统提示词上下文块。"""
        skills = self.list_all()
        if not skills:
            return "（当前没有已安装的技能）"
        blocks = []
        for s in skills:
            head = f"## 技能: {s.name}"
            if s.description:
                head += f"（{s.description}）"
            if s.trigger:
                head += f"\n触发词: {s.trigger}"
            blocks.append(f"{head}\n\n{s.content}")
        return "\n\n---\n\n".join(blocks)
