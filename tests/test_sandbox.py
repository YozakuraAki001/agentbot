"""沙箱测试：执行、超时、路径逃逸防护、文件隔离。"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.sandbox.runner import SandboxError, SandboxRunner


@pytest.fixture()
def runner(tmp_path: Path) -> SandboxRunner:
    return SandboxRunner(tmp_path / "sandbox", timeout=3, max_output=500)


def test_run_code_simple(runner: SandboxRunner):
    """简单计算正常执行。"""
    result = runner.run_code("print(1 + 2 * 3)")
    assert result.ok
    assert "7" in result.stdout


def test_run_code_with_dependencies(runner: SandboxRunner):
    """沙箱进程可用 venv 中的第三方库。"""
    result = runner.run_code("import yaml; print(yaml.__version__)")
    assert result.ok
    assert result.stdout.strip()


def test_run_code_error(runner: SandboxRunner):
    """代码报错时返回 stderr。"""
    result = runner.run_code("raise ValueError('boom')")
    assert not result.ok
    assert "boom" in result.stderr
    assert result.exit_code != 0


def test_run_code_timeout(runner: SandboxRunner):
    """死循环被超时终止。"""
    result = runner.run_code("while True:\n    pass", timeout=2)
    assert result.timed_out
    assert not result.ok


def test_output_truncated(runner: SandboxRunner):
    """大输出被截断。"""
    result = runner.run_code("for i in range(10000):\n    print(i)")
    assert result.ok
    assert "截断" in result.stdout
    assert len(result.stdout) <= 500 + 100  # 截断上限 + 提示


def test_path_escape_rejected(runner: SandboxRunner):
    """路径逃逸（../ 与绝对路径）被拒绝。"""
    with pytest.raises(SandboxError):
        runner.write_file("../../outside.txt", "x")
    with pytest.raises(SandboxError):
        runner.read_file("/etc/passwd")
    with pytest.raises(SandboxError):
        runner.run_script("..\\..\\evil.py")


def test_write_read_list(runner: SandboxRunner):
    """工作区文件读写。"""
    msg = runner.write_file("scripts/hello.py", "print('hi')")
    assert "已写入" in msg
    content = runner.read_file("scripts/hello.py")
    assert "print('hi')" in content
    listing = runner.list_files()
    assert "scripts/hello.py" in listing


def test_write_then_run_script(runner: SandboxRunner):
    """多步开发流程：写脚本 → 执行脚本。"""
    runner.write_file("app.py", "import json\nprint(json.dumps({'ok': True, 'n': 42}))")
    result = runner.run_script("app.py")
    assert result.ok
    assert "42" in result.stdout


def test_script_writes_only_in_workspace(runner: SandboxRunner):
    """脚本写文件被限制在工作区（CWD = workspace）。"""
    result = runner.run_code("import pathlib\npathlib.Path('out.txt').write_text('data')\nprint('done')")
    assert result.ok
    # 文件出现在工作区
    assert (runner.workspace / "out.txt").exists()
    # 沙箱外部没有
    assert not (runner.base_dir.parent / "out.txt").exists()


def test_process_isolation(runner: SandboxRunner):
    """子进程崩溃不影响沙箱本身（后续执行仍可用）。"""
    runner.run_code("import os\nos._exit(3)")  # 强杀
    result = runner.run_code("print('still alive')")
    assert result.ok
    assert "still alive" in result.stdout


def test_errors_in_tools():
    """工具层把 SandboxError 转为友好消息。"""
    from src.agent.tools import make_sandbox_tools
    from src.sandbox.runner import SandboxRunner as R

    r = R(Path(".") / "_tmp_sandbox_test")
    tools = {t.name: t for t in make_sandbox_tools(r)}
    reply = tools["sandbox_write_file"].invoke({"path": "../../evil.txt", "content": "x"})
    assert "不允许" in reply or "超出" in reply
    import shutil

    shutil.rmtree(r.base_dir, ignore_errors=True)


def test_agent_sandbox_tool_roundtrip(tmp_path: Path):
    """Agent 链路：LLM 调用 run_code → 沙箱执行 → 结果作为 ToolMessage 回传。"""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from src.agent.graph import AgentGraph
    from src.agent.tools import ToolRegistry, make_sandbox_tools
    from src.memory.manager import MemoryManager
    from src.skills.manager import SkillManager

    class FakeLLM(BaseChatModel):
        def __init__(self):
            super().__init__()
            object.__setattr__(self, "script", [
                AIMessage(content="", tool_calls=[{
                    "name": "run_code",
                    "args": {"code": "print(6 * 7)"},
                    "id": "call_sbx_1",
                }]),
                AIMessage(content="计算结果 42"),
            ])

        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])

        @property
        def _llm_type(self):
            return "fake"

    runner = SandboxRunner(tmp_path / "sandbox")
    registry = ToolRegistry(
        MemoryManager(tmp_path / "memory"),
        SkillManager(tmp_path / "skills"),
        extra_tools=make_sandbox_tools(runner),
    )
    agent = AgentGraph(llm=FakeLLM(), registry=registry)

    reply = agent.chat("帮我算 6 乘 7", user_id="u1")
    assert reply == "计算结果 42"
    # 沙箱中确实生成了运行脚本
    assert list(runner.workspace.glob("_run_*.py"))
