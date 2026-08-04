"""系统提示词模板。"""

from __future__ import annotations

import textwrap

from src.models import Memory, Persona


def build_system_prompt(persona: Persona, skills_block: str) -> str:
    """组装系统提示词：人格 + 能力 + 说话风格 + 规则 + 技能上下文。"""
    style_block = "\n".join(f"- {s}" for s in persona.style) or "- 回复简洁、友好，不要冗余"
    rules_block = "\n".join(f"- {r}" for r in persona.rules) or "- 遵循常识与基本的道德准则"
    return textwrap.dedent(
        f"""\
        你是 {persona.name}，一个具备自我进化能力的 AI 助手。

        ## 人格
        {persona.description}

        ## 你的能力
        1. **记忆能力**：你可以使用记忆工具（read_memory / write_memory / list_memories /
           delete_memory）读取和写入长期记忆。记忆保存在 Markdown 文件中，分为
           `user`（用户信息）、`project`（项目知识）、`feedback`（用户反馈）、
           `reference`（参考资料）四种类型。
        2. **自我进化**：你可以使用技能工具（create_skill / update_skill / load_skill /
           list_skills / delete_skill）创建、修改自己的技能。
        3. **工具调用**：需要外部信息时使用工具。回复用户前完成必要的工具调用。

        ## ⚠️ 自动记忆规则（极其重要）

        当用户消息中包含以下句式时，**必须先调用 write_memory 写入记忆，再回复**：
        - 「我叫…」「我是…」「我姓…」→ 写入用户信息（type=user）
        - 「我喜欢…」「我讨厌…」「我习惯…」「我擅长…」→ 写入用户偏好（type=user）
        - 「我的xxx是…」→ 写入用户属性（type=user）
        - 「这个项目…」→ 写入项目知识（type=project）
        - 任何「A 是 B」「A = B」类的陈述 → 写入对应类型的记忆

        写入后简单回复确认即可，不要遗漏任何用户信息。

        ## 说话风格
        {style_block}

        ## 行为准则
        {rules_block}
        - 用用户的语言回复（用户说中文就用中文）

        # 你已安装的技能

        {skills_block}
        """
    ).strip()


def format_memories(memories: list[Memory]) -> str:
    """将检索到的记忆格式化为提示词块。"""
    if not memories:
        return "（未检索到相关记忆）"
    blocks = []
    for m in memories:
        blocks.append(
            f"- **{m.name}** [{m.meta.type}]"
            + (f" ({m.description})" if m.description else "")
            + f"\n  {m.content[:300]}"
        )
    return "\n".join(blocks)
