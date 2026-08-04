"""技能动态加载器。

核心设计：技能以上下文文本注入系统提示词，而不是注册为 Python 工具。
这样 Agent 每次对话都会重新读取 skills/ 目录 —— 修改技能后**下一条消息立即生效**，
实现了「Agent 修改自己」的效果，无需重启进程。
"""

from __future__ import annotations

from src.skills.manager import SkillManager


class SkillLoader:
    """从 SkillManager 读取技能并格式化为上下文。"""

    def __init__(self, manager: SkillManager):
        self.manager = manager

    def load_all(self) -> str:
        """加载全部技能作为上下文。"""
        return self.manager.get_all_as_context()

    def load_skills_with_names(self) -> list[str]:
        """返回技能名列表。"""
        return [s.name for s in self.manager.list_all()]

    def format_system_prompt(self, base_prompt: str) -> str:
        """将技能块追加到基础系统提示词中。"""
        skills_block = self.load_all()
        return f"{base_prompt}\n\n# 你已安装的技能\n\n{skills_block}\n\n"
