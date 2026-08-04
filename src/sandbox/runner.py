"""沙箱执行器。

设计目标：
- **进程隔离**：代码在独立子进程中执行，崩溃不影响 Agent 主进程
- **文件隔离**：所有文件读写强制限制在沙箱目录（sandbox/）内，路径逃逸被拒绝
- **资源限制**：执行超时终止、输出大小截断，防止死循环/输出洪水

目录结构：
    sandbox/
    └── workspace/          # Agent 可读写的工作区（持久，跨调用共享）
"""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TIMEOUT = 15
MAX_OUTPUT = 20000


class SandboxError(Exception):
    """沙箱操作被拒绝。"""


@dataclass
class SandboxResult:
    """一次执行的结果。"""

    ok: bool
    stdout: str
    stderr: str
    timed_out: bool = False
    exit_code: int | None = None

    def summary(self) -> str:
        parts = [f"退出码: {self.exit_code if self.exit_code is not None else '未知'}"]
        if self.stdout:
            parts.append(f"标准输出:\n{self.stdout}")
        if self.stderr:
            parts.append(f"标准错误:\n{self.stderr}")
        if self.timed_out:
            parts.append("⚠️ 执行超时，进程已被终止")
        return "\n".join(parts)


class SandboxRunner:
    """沙箱执行器。"""

    def __init__(
        self,
        base_dir: Path,
        timeout: int = DEFAULT_TIMEOUT,
        max_output: int = MAX_OUTPUT,
    ):
        self.base_dir = Path(base_dir).resolve()
        self.workspace = self.base_dir / "workspace"
        self.timeout = timeout
        self.max_output = max_output
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self._run_counter = itertools.count(1)

    # ---------- 路径安全 ----------

    def _safe_path(self, rel_path: str) -> Path:
        """将相对路径解析为沙箱内绝对路径，越界路径抛 SandboxError。"""
        raw = Path(rel_path)
        if raw.is_absolute():
            raise SandboxError(f"不允许绝对路径: {rel_path}")
        p = (self.workspace / raw).resolve()
        try:
            p.relative_to(self.workspace)
        except ValueError:
            raise SandboxError(f"路径超出沙箱工作区: {rel_path}") from None
        return p

    # ---------- 文件操作 ----------

    def write_file(self, rel_path: str, content: str) -> str:
        """在工作区写入文件（自动创建父目录）。"""
        path = self._safe_path(rel_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"已写入 {rel_path}（{len(content)} 字符）"

    def read_file(self, rel_path: str) -> str:
        """读取工作区文件。"""
        path = self._safe_path(rel_path)
        if not path.exists():
            return f"文件不存在: {rel_path}"
        return path.read_text(encoding="utf-8")

    def list_files(self, base: str = "") -> str:
        """列出工作区文件。"""
        base_path = self.workspace if not base else self._safe_path(base)
        if base_path.is_file():
            return f"- {base}"
        if not base_path.exists():
            return f"目录不存在: {base or '.'}"
        files = [p.relative_to(self.workspace).as_posix() for p in base_path.rglob("*") if p.is_file()]
        if not files:
            return "（工作区为空）"
        return "\n".join(f"- {f}" for f in sorted(files))

    # ---------- 代码执行 ----------

    def run_code(self, code: str, timeout: int | None = None) -> SandboxResult:
        """执行代码片段：写入临时脚本 → 子进程运行。"""
        if not code.strip():
            return SandboxResult(ok=False, stdout="", stderr="（代码为空）")
        n = next(self._run_counter)
        script_path = self.workspace / f"_run_{n}.py"
        script_path.write_text(code, encoding="utf-8")
        return self._execute(script_path, timeout)

    def run_script(self, rel_path: str, timeout: int | None = None) -> SandboxResult:
        """执行工作区内已存在的脚本（配合 sandbox_write_file 使用）。"""
        path = self._safe_path(rel_path)
        if not path.exists():
            return SandboxResult(ok=False, stdout="", stderr=f"文件不存在: {rel_path}")
        return self._execute(path, timeout)

    def _execute(self, script_path: Path, timeout: int | None) -> SandboxResult:
        """子进程执行脚本。"""
        timeout = timeout or self.timeout
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            proc = subprocess.run(
                [sys.executable, "-u", str(script_path)],
                cwd=self.workspace,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=creationflags,
            )
            return SandboxResult(
                ok=proc.returncode == 0,
                stdout=self._truncate(proc.stdout),
                stderr=self._truncate(proc.stderr),
                exit_code=proc.returncode,
            )
        except subprocess.TimeoutExpired as e:
            stdout = self._truncate(e.stdout or "")
            stderr = self._truncate(e.stderr or "") + f"\n⚠️ 执行超时（>{timeout}s），进程已终止"
            return SandboxResult(ok=False, stdout=stdout, stderr=stderr, timed_out=True)
        except Exception as e:  # noqa: BLE001
            return SandboxResult(ok=False, stdout="", stderr=f"执行失败: {type(e).__name__}: {e}")

    def _truncate(self, text: str) -> str:
        if len(text) > self.max_output:
            return text[: self.max_output] + f"\n…（输出被截断，共 {len(text)} 字符）"
        return text
