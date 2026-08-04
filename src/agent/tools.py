"""Agent 工具定义。

包含三类工具：
- 记忆工具: 读写 Markdown 记忆文件
- 技能工具: 创建/修改/删除技能文件（自我修改核心）
- 通用工具: 时间、网络搜索等
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal

from langchain_core.tools import BaseTool, tool

from src.memory.manager import MemoryManager
from src.sandbox.runner import SandboxError, SandboxRunner
from src.skills.manager import SkillManager

# ============================================================
# 图片记忆存储
# ============================================================


class ImageMemoryStore:
    """图片记忆文件存储：memory/images/<name>.md"""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(self, name: str, url: str, description: str, user_id: str = "") -> str:
        import frontmatter

        path = self.base_dir / f"{name}.md"
        post = frontmatter.Post(
            content=description.strip(),
            name=name,
            url=url,
            user_id=user_id,
            type="image",
        )
        path.write_text(frontmatter.dumps(post), encoding="utf-8")
        return f"已保存图片记忆「{name}」"

    def list_all(self) -> list[dict]:
        import frontmatter

        items = []
        for path in sorted(self.base_dir.glob("*.md")):
            try:
                post = frontmatter.load(path)
                items.append({
                    "name": post.metadata.get("name", path.stem),
                    "url": post.metadata.get("url", ""),
                    "description": post.content.strip(),
                    "user_id": post.metadata.get("user_id", ""),
                })
            except Exception:
                pass
        return items

    def search(self, keyword: str) -> list[dict]:
        kw = keyword.lower()
        results = []
        for item in self.list_all():
            haystack = f"{item['name']} {item['description']}".lower()
            if kw in haystack:
                results.append(item)
        return results

# 当前对话用户 ID（由 graph 的 prepare_context 设置）
current_user_id: contextvars.ContextVar[str] = contextvars.ContextVar("current_user_id", default="unknown")

# 模块级回调：让工具访问 OneBotServer + uploads 目录（由 main.py 注入）
_onebot_sender: Callable | None = None
_image_uploader: Callable | None = None  # (Path, str) -> str (URL)


def set_onebot_sender(fn: Callable) -> None:
    """注入 OneBot 消息发送回调。"""
    global _onebot_sender
    _onebot_sender = fn


def set_image_uploader(fn: Callable) -> None:
    """注入图片上传回调：接收本地文件路径和名称，返回可访问的 URL。"""
    global _image_uploader
    _image_uploader = fn

# ============================================================
# 记忆工具
# ============================================================


def make_memory_tools(manager: MemoryManager) -> list[BaseTool]:
    """构建记忆 CRUD 工具。"""

    @tool(
        "read_memory",
        description="按名称读取一条记忆的完整内容。若不确定名称，先用 list_memories 或 search_memories 检索。",
    )
    def read_memory(name: str) -> str:
        """读取记忆。"""
        mem = manager.read(name)
        if mem is None:
            return f"未找到记忆「{name}」。可先用 list_memories 查看所有记忆。"
        tags = ", ".join(mem.meta.tags) or "无"
        return f"【记忆 {mem.name} | 类型: {mem.meta.type} | 标签: {tags}】\n{mem.content}"

    @tool("search_memories", description="按关键词检索记忆，返回相关记忆列表（本用户记忆优先）。")
    def search_memories(keyword: str, top_k: int = 5) -> str:
        """检索记忆。"""
        uid = current_user_id.get()
        all_memories = manager.search(keyword, top_k=top_k * 3)
        if not all_memories:
            return f"未找到与「{keyword}」相关的记忆。"
        # 当前用户记忆排前面
        user_tag = f"uid:{uid}"
        scored = [
            (m, (3 if user_tag in m.meta.tags else 1))
            for m in all_memories
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = [m for m, _ in scored[:top_k]]
        return "\n\n".join(
            f"- **{m.name}** [{m.meta.type}]"
            + (f" ({m.description})" if m.description else "")
            + f"\n  {m.content[:200]}"
            for m in top
        )

    @tool("write_memory", description=(
        "写入一条记忆。记忆会持久化保存到 Markdown 文件，下次对话可检索到。"
        "name 为记忆名称（简短英文或中文 slug）；type 为类型"
        "（user=用户信息/偏好, project=项目知识, feedback=用户反馈, reference=参考资料）；"
        "若同名记忆已存在则更新其内容。"
        "（系统会自动关联当前用户，无需手动处理用户隔离。）"
    ))
    def write_memory(
        name: str,
        content: str,
        type: Literal["user", "project", "feedback", "reference"] = "user",
        description: str = "",
        tags: list[str] | None = None,
    ) -> str:
        """写入记忆。"""
        uid = current_user_id.get()
        user_tag = f"uid:{uid}"
        all_tags = list(tags or [])
        if user_tag not in all_tags:
            all_tags.append(user_tag)
        existing = manager.read(name)
        if existing is not None:
            mem = manager.update(name, content=content, description=description or None, tags=all_tags)
            return f"已更新记忆「{mem.name}」（原类型 {existing.meta.type} → {mem.meta.type}）。"
        mem = manager.create(
            name, content, memory_type=type, description=description, tags=all_tags
        )
        return f"已保存记忆「{mem.name}」（类型: {mem.meta.type}）。下次对话我就能记住它了。"

    @tool("list_memories", description="列出所有记忆，可按类型（user/project/feedback/reference）过滤。")  # noqa: E501
    def list_memories(type: str | None = None) -> str:
        """列出记忆。"""
        memories = manager.list_all(memory_type=type)
        if not memories:
            return "（暂无记忆）" if type is None else f"（暂无 {type} 类型的记忆）"
        return "\n".join(
            f"- {m.name} [{m.meta.type}] {m.description} (更新于 {m.meta.updated})"
            for m in memories
        )

    @tool("delete_memory", description="按名称删除一条记忆。")
    def delete_memory(name: str) -> str:
        """删除记忆。"""
        if manager.delete(name):
            return f"已删除记忆「{name}」。"
        return f"未找到记忆「{name}」。"

    return [read_memory, search_memories, write_memory, list_memories, delete_memory]


# ============================================================
# 技能工具 (自我修改核心)
# ============================================================


def make_skill_tools(
    manager: SkillManager, on_change: Callable[[], None] | None = None
) -> list[BaseTool]:
    """构建技能 CRUD 工具。

    on_change 回调在技能文件被修改后触发（用于刷新图内的技能上下文）。
    """

    def _notify() -> None:
        if on_change:
            on_change()

    @tool("create_skill", description=(
        "创建新技能。技能是 Markdown 指令文件，创建后下一条消息立即生效。"
        "content 用 Markdown 写清楚：触发条件、执行步骤、输出格式。"
        "若同名技能已存在会失败，请改用 update_skill。"
    ))
    def create_skill(
        name: str,
        content: str,
        description: str = "",
        trigger: str = "",
    ) -> str:
        """创建技能。"""
        try:
            skill = manager.create(name, content, description=description, trigger=trigger)
        except ValueError as e:
            return str(e)
        _notify()
        return (
            f"技能「{skill.name}」已创建 ✅ 下一条消息即生效。\n"
            f"描述: {skill.description or '无'}\n触发词: {skill.trigger or '无'}"
        )

    @tool("update_skill", description="修改已有技能的内容/描述/触发词。")
    def update_skill(
        name: str,
        content: str | None = None,
        description: str | None = None,
        trigger: str | None = None,
    ) -> str:
        """更新技能。"""
        skill = manager.update(name, content=content, description=description, trigger=trigger)
        if skill is None:
            return f"未找到技能「{name}」。可先用 list_skills 查看现有技能。"
        _notify()
        return f"技能「{skill.name}」已更新到 v{skill.version} ✅"

    @tool("load_skill", description="查看某个技能的完整内容。")
    def load_skill(name: str) -> str:
        """读取技能。"""
        skill = manager.read(name)
        if skill is None:
            return f"未找到技能「{name}」。"
        return (
            f"技能: {skill.name} | v{skill.version}\n"
            f"描述: {skill.description}\n触发词: {skill.trigger}\n\n"
            f"```markdown\n{skill.content}\n```"
        )

    @tool("list_skills", description="列出所有已安装的技能。")
    def list_skills() -> str:
        """列出技能。"""
        skills = manager.list_all()
        if not skills:
            return "（当前没有已安装的技能。可以用 create_skill 创建。）"
        return "\n".join(
            f"- {s.name} (v{s.version}) {s.description}"
            + (f" | 触发词: {s.trigger}" if s.trigger else "")
            for s in skills
        )

    @tool("delete_skill", description="删除一个技能。")
    def delete_skill(name: str) -> str:
        """删除技能。"""
        if manager.delete(name):
            _notify()
            return f"技能「{name}」已删除。"
        return f"未找到技能「{name}」。"

    return [create_skill, update_skill, load_skill, list_skills, delete_skill]


# ============================================================
# 通用工具
# ============================================================


def make_common_tools(workspace: Path | None = None, images_dir: Path | None = None) -> list[BaseTool]:
    """构建通用工具。workspace 为沙箱工作区路径，images_dir 为图片存储目录。"""

    download_dir = (workspace or Path("sandbox/workspace")).resolve()
    download_dir.mkdir(parents=True, exist_ok=True)
    img_dir = (images_dir or Path("memory/images")).resolve()
    img_dir.mkdir(parents=True, exist_ok=True)

    @tool("web_search", description="搜索网络获取最新信息（Bing 搜索引擎）。")
    def web_search(query: str, max_results: int = 5) -> str:
        """Bing 搜索。"""
        import re
        import urllib.parse
        import urllib.request

        url = f"https://www.bing.com/search?q={urllib.parse.quote(query)}&count={max_results}"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept-Language": "zh-CN,zh;q=0.9",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                html = resp.read().decode("utf-8", errors="replace")
        except Exception as e:  # noqa: BLE001
            return f"搜索失败: {type(e).__name__}: {e}"

        # 解析 Bing 搜索结果
        results = []
        # Bing 结果在 <li class="b_algo"> 中
        blocks = re.split(r'<li class="b_algo"[^>]*>', html)
        for block in blocks[1:]:
            title_m = re.search(r'<h2[^>]*><a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.DOTALL)
            snippet_m = re.search(r'<p[^>]*>(.*?)</p>', block, re.DOTALL)
            if title_m:
                href = title_m.group(1)
                title = re.sub(r"<[^>]+>", "", title_m.group(2)).strip()
                snippet = ""
                if snippet_m:
                    snippet = re.sub(r"<[^>]+>", "", snippet_m.group(1)).strip()
                    snippet = re.sub(r"\s+", " ", snippet)
                results.append({"title": title, "href": href, "body": snippet[:300]})
            if len(results) >= max_results:
                break

        if not results:
            return f"未找到「{query}」的 Bing 搜索结果。（可尝试用 web_fetch 直接访问网页）"
        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. {r['title']}\n   {r['href']}\n   {r['body']}")
        return "\n".join(lines)

    @tool("web_fetch", description=(
        "获取网页内容。抓取指定 URL 的网页文本（HTML 转纯文本），"
        "用于阅读文章、查看文档、获取实时信息等。"
    ))
    def web_fetch(url: str, max_chars: int = 5000) -> str:
        """抓取网页。"""
        import re
        import urllib.request

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; self-evo-agent/1.0)",
                "Accept": "text/html,text/plain",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                content_type = resp.headers.get("Content-Type", "")
                raw = resp.read()
                # 尝试解码
                charset = "utf-8"
                for part in content_type.split(";"):
                    if "charset" in part:
                        charset = part.split("=")[-1].strip()
                text = raw.decode(charset, errors="replace")
        except Exception as e:  # noqa: BLE001
            return f"抓取失败: {type(e).__name__}: {e}"

        # 简单 HTML → 纯文本
        if content_type and "text/html" in content_type:
            text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
            text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text)
            text = re.sub(r"&nbsp;", " ", text)
            text = re.sub(r"&amp;", "&", text)
            text = re.sub(r"&lt;", "<", text)
            text = re.sub(r"&gt;", ">", text)
            text = re.sub(r"&quot;", '"', text)
        text = text.strip()

        if len(text) > max_chars:
            text = text[:max_chars] + f"\n...（已截断，共 {len(text)} 字符）"
        return text

    @tool("web_download", description=(
        "下载网络图片到图片记忆库。下载后自动保存为图片记忆（含描述），"
        "可用 list_image_memories 检索。"
        "name 为记忆名称（如 'cat-photo'），url 为图片链接，"
        "description 为图片的文字描述（必填，用于后续检索）。"
    ))
    def web_download(url: str, name: str, description: str) -> str:
        """下载图片到记忆库。"""
        import re
        import urllib.request

        suffix = ".png"
        for ext in (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"):
            if ext in url.lower().split("?")[0]:
                suffix = ext
                break

        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; self-evo-agent/1.0)"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
        except Exception as e:  # noqa: BLE001
            return f"下载失败: {type(e).__name__}: {e}"

        safe_name = re.sub(r"[^a-zA-Z0-9一-鿿_-]+", "-", name.strip()).strip("-") or "image"
        filename = f"{safe_name}{suffix}"
        (img_dir / filename).write_bytes(data)
        size_kb = len(data) / 1024

        uid = current_user_id.get()
        store = ImageMemoryStore(img_dir)
        store.save(safe_name, url, description, user_id=uid)

        return (
            f"已下载并保存图片记忆「{safe_name}」（{size_kb:.1f} KB）\n"
            f"描述: {description}\n文件: {filename}"
        )

    @tool("sandbox_download", description=(
        "下载文件到沙箱工作区。适用于下载代码、数据文件、文档等非图片文件。"
        "save_path 为工作区相对路径（如 'data.csv'）。下载后可用 sandbox 工具处理。"
    ))
    def sandbox_download(url: str, save_path: str) -> str:
        """下载文件到沙箱。"""
        import urllib.request
        from pathlib import Path as _Path

        target = _Path(save_path)
        if target.is_absolute():
            return "save_path 必须是相对路径"

        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; self-evo-agent/1.0)"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
        except Exception as e:  # noqa: BLE001
            return f"下载失败: {type(e).__name__}: {e}"

        full = (download_dir / target).resolve()
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_bytes(data)
        size_kb = len(data) / 1024
        return f"已下载到 sandbox/workspace/{target}（{size_kb:.1f} KB）"

    @tool("get_time", description="获取当前日期和时间。")
    def get_time() -> str:
        """当前时间。"""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return [web_search, web_fetch, web_download, sandbox_download, get_time]


# ============================================================
# 沙箱工具（代码执行 + 文件操作，全部限制在 sandbox/ 内）
# ============================================================


def make_sandbox_tools(runner: SandboxRunner) -> list[BaseTool]:
    """构建沙箱工具。"""

    @tool("run_code", description=(
        "在沙箱中执行 Python 代码。代码运行在隔离的独立进程中，"
        "所有文件读写限制在沙箱工作区（sandbox/workspace/）内，默认 15 秒超时。"
        "可以执行计算、测试脚本、操作工作区文件等。"
    ))
    def run_code(code: str, timeout: int = 15) -> str:
        """执行代码。"""
        result = runner.run_code(code, timeout=timeout)
        return result.summary()

    @tool("sandbox_write_file", description="在沙箱工作区写入文件（支持子目录，自动创建）。")
    def sandbox_write_file(path: str, content: str) -> str:
        """写文件。"""
        try:
            return runner.write_file(path, content)
        except SandboxError as e:
            return str(e)

    @tool("sandbox_read_file", description="读取沙箱工作区中的文件内容。")
    def sandbox_read_file(path: str) -> str:
        """读文件。"""
        try:
            return runner.read_file(path)
        except SandboxError as e:
            return str(e)

    @tool("sandbox_list_files", description="列出沙箱工作区中的文件。")
    def sandbox_list_files(base: str = "") -> str:
        """列文件。"""
        try:
            return runner.list_files(base)
        except SandboxError as e:
            return str(e)

    @tool("sandbox_run_script", description="执行沙箱工作区中已存在的 Python 脚本（先用 sandbox_write_file 写入）。")
    def sandbox_run_script(path: str, timeout: int = 15) -> str:
        """执行脚本。"""
        try:
            result = runner.run_script(path, timeout=timeout)
        except SandboxError as e:
            return str(e)
        return result.summary()

    return [run_code, sandbox_write_file, sandbox_read_file, sandbox_list_files, sandbox_run_script]


# ============================================================
# QQ 聊天工具（图片发送，依赖 OneBotServer）
# ============================================================


def make_chat_tools(images_dir: Path | None = None) -> list[BaseTool]:
    """构建 QQ 相关工具。依赖 set_onebot_sender 注入的回调。"""

    _img_dir = (images_dir or Path("memory/images")).resolve()
    _img_dir.mkdir(parents=True, exist_ok=True)

    def _send_qq_message(target: str, target_type: str, content: str) -> str:
        """内部：通过回调发送消息到 QQ。"""
        if _onebot_sender is None:
            return "⚠️ QQ 未连接，消息无法发送"
        result = _onebot_sender({
            "action": "send_msg",
            "target": target,
            "target_type": target_type,
            "content": content,
        })
        return result if isinstance(result, str) else f"发送状态: {result.get('status', 'unknown')}"

    @tool("send_qq_image", description=(
        "发送图片到 QQ 私聊或群聊。file_path 可以是："
        "1) 本地路径如 sandbox/workspace/chart.png"
        "2) HTTP/HTTPS URL，会自动下载后发送。"
        "target 为 QQ 号（私聊）或群号（群聊），target_type 为 private 或 group。"
    ))
    def send_qq_image(file_path: str, target: str, target_type: str = "private") -> str:
        """发送图片到 QQ。"""
        import platform
        import re
        import urllib.request

        # 如果是 URL，先下载到图片记忆库
        if file_path.startswith(("http://", "https://")):
            ext = ".png"
            for e in (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"):
                if e in file_path.lower().split("?")[0]:
                    ext = e
                    break
            try:
                req = urllib.request.Request(
                    file_path,
                    headers={"User-Agent": "Mozilla/5.0 (compatible; self-evo-agent/1.0)"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
            except Exception as e:  # noqa: BLE001
                return f"下载失败: {type(e).__name__}: {e}"
            name = re.sub(r"[^a-zA-Z0-9_-]+", "-", file_path.rsplit("/", 1)[-1].split("?")[0] + ext)
            name = name.strip("-") or f"image{ext}"
            dest = _img_dir / name
            dest.write_bytes(data)
            path = dest
        else:
            path = Path(file_path)
            path = (
                (Path("sandbox/workspace") / file_path).resolve()
                if not path.is_absolute()
                else path.resolve()
            )

        if not path.exists():
            return f"文件不存在: {file_path}（已解析为 {path}）"
        suffix = path.suffix.lower()
        if suffix not in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"):
            return f"不支持的图片格式: {suffix}（支持 png/jpg/gif/webp/bmp）"

        abs_path = path.as_posix()
        if platform.system() == "Windows":
            cq = f"[CQ:image,file=file:///{abs_path}]"
        else:
            cq = f"[CQ:image,file=file://{abs_path}]"
        result = _send_qq_message(target, target_type, cq)
        return f"{result}\n（图片: {path.name} → {target_type} {target}）"

    @tool("send_qq_message", description=(
        "主动发送文本消息到 QQ 私聊或群聊。"
        "target 为 QQ 号（私聊）或群号（群聊），target_type 为 private 或 group。"
    ))
    def send_qq_message(content: str, target: str, target_type: str = "private") -> str:
        """发送文本消息到 QQ。"""
        return _send_qq_message(target, target_type, content)

    @tool("serve_image", description=(
        "将沙箱工作区中的图片复制到 Web 可访问目录，返回 URL。"
        "用于在 Web 端展示生成的图表/截图。file_path 为工作区相对路径，"
        "name 为显示名称（可选，默认用原文件名）。"
        "返回的 URL 可嵌入回复消息中展示: ![描述](URL)。"
        "仅 Web 端可用，QQ 端请用 send_qq_image。"
    ))
    def serve_image(file_path: str, name: str = "") -> str:
        """提供图片 Web URL。"""
        if _image_uploader is None:
            return "图片服务未启用（仅 Web 模式可用）"
        src = Path(file_path)
        if not src.is_absolute():
            src = (Path("sandbox/workspace") / file_path).resolve()
        if not src.exists():
            return f"文件不存在: {file_path}"
        img_name = name or src.name
        try:
            url = _image_uploader(src, img_name)
        except Exception as e:  # noqa: BLE001
            return f"图片上传失败: {e}"
        return f"图片已就绪: {url}\n回复中可用 Markdown 展示: ![]({url})"

    return [send_qq_image, send_qq_message, serve_image]


# ============================================================
# 图片记忆工具
# ============================================================


def make_image_memory_tools(store: ImageMemoryStore) -> list[BaseTool]:
    """构建图片记忆工具。"""

    @tool("save_image_memory", description=(
        "保存图片记忆。当用户发送图片或描述一张图片时使用。"
        "name 为记忆名称（简短标识），url 为图片链接（OneBot 提供的 URL），"
        "description 为图片内容的文字描述。"
    ))
    def save_image_memory(name: str, url: str, description: str) -> str:
        """保存图片记忆。"""
        uid = current_user_id.get()
        return store.save(name, url, description, user_id=uid)

    @tool("list_image_memories", description="列出所有已保存的图片记忆，可按关键词搜索。")
    def list_image_memories(keyword: str = "") -> str:
        """列出图片记忆。"""
        items = store.search(keyword) if keyword else store.list_all()
        if not items:
            return "（暂无图片记忆）"
        lines = []
        for item in items[:10]:
            uid = f" [用户:{item['user_id']}]" if item.get('user_id') else ""
            lines.append(
                f"- **{item['name']}**{uid}\n  描述: {item['description'][:100]}\n  URL: {item['url']}"
            )
        return "\n".join(lines)

    return [save_image_memory, list_image_memories]


# ============================================================
# 工具注册表
# ============================================================


class ToolRegistry:
    """管理全部工具，并维护「技能上下文」刷新回调。"""

    def __init__(
        self,
        memory_manager: MemoryManager,
        skill_manager: SkillManager,
        extra_tools: list[BaseTool] | None = None,
        workspace: Path | None = None,
        images_dir: Path | None = None,
    ):
        self.memory_manager = memory_manager
        self.skill_manager = skill_manager
        self._extra: list[BaseTool] = extra_tools or []
        self._workspace = workspace
        self._images_dir = images_dir
        self._on_skill_change: Callable[[], None] | None = None
        self._tools: list[BaseTool] = []
        self.rebuild()

    def set_skill_change_callback(self, cb: Callable[[], None]) -> None:
        """设置技能变更回调（由 graph 传入，用于刷新上下文）。"""
        self._on_skill_change = cb
        self.rebuild()

    def rebuild(self) -> None:
        """重建工具列表（技能工具绑定变更回调）。"""
        self._tools = [
            *make_memory_tools(self.memory_manager),
            *make_skill_tools(self.skill_manager, on_change=self._on_skill_change),
            *make_common_tools(workspace=self._workspace, images_dir=self._images_dir),
            *self._extra,
        ]

    def all(self) -> list[BaseTool]:
        """全部工具。"""
        return self._tools

    def names(self) -> list[str]:
        return [t.name for t in self._tools]
