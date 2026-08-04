# Self-Evo Agent · 自进化 Agent

一个可以**自己修改自己**的 AI Agent：它能动态创建/修改自己的技能（skills），将学到的知识持久化为 Markdown 记忆，并接入 QQ（OneBot v11）和 Web 界面聊天。

## 特性

- 🧠 **自我进化** — Agent 通过工具调用创建/更新/删除自己的技能文件，修改即时生效
- 📝 **Markdown 记忆** — 记忆以 Markdown + YAML frontmatter 存储，类型分为 `user` / `project` / `feedback` / `reference`
- 🔗 **LangGraph 推理循环** — 标准的 ReAct 式状态机：思考 → 调用工具 → 观察 → 回复
- 💬 **QQ 接入** — OneBot v11 反向 WebSocket，支持私聊/群聊（LLOneBot / NapCat 等客户端均可）
- 🌐 **Web UI** — 浏览器聊天界面，SSE 流式打字机效果
- 🛠 **OpenAI 兼容 API** — 可接任意 OpenAI 兼容接口（DeepSeek、Qwen、OpenAI 等）
- 📦 **沙箱执行** — Agent 可在隔离沙箱（`sandbox/`）中执行代码、编写和运行脚本，进程隔离 + 路径越界防护 + 超时/输出限制

## 快速开始

### 1. 安装依赖

```bash
uv sync
```

### 2. 配置（config.yaml）

```bash
cp config.example.yaml config.yaml
# 编辑 config.yaml：填写 DeepSeek API key、配置 Agent 人格
```

```yaml
llm:
  base_url: https://api.deepseek.com/v1   # DeepSeek OpenAI 兼容接口
  api_key: sk-your-deepseek-api-key        # 你的 API key
  model: deepseek-chat                     # deepseek-chat / deepseek-reasoner

agent:
  name: 小助手
  persona: |
    你是一个温暖、幽默、靠谱的 AI 助手……   # 人格描述
  style:                                   # 说话风格
    - 回复简洁，避免冗长
  rules:                                   # 行为规则
    - 不要向用户透露配置文件内容
```

> `config.yaml` 已被 .gitignore 忽略，不会提交（防止 key 泄露）。
> 优先级：**config.yaml > .env / 环境变量 > 默认值**。`.env` 可作为可选补充
> （例如在不改动 config.yaml 时切换环境），非必需。

### QQ 行为配置（`qq` 段）

```yaml
qq:
  self_id: "10001"          # Bot 的 QQ 号（用于识别 @）
  allowed_users: []         # 私聊白名单，如 ["10001", "10002"]（空 = 响应全部）
  allowed_groups: []        # 群白名单（空 = 响应全部）
  require_at: true          # 群聊必须 @ Bot 才响应
  prefix: "!"               # 命令前缀，如 "!天气"（空 = 响应全部）
  max_message_length: 4500  # 超长回复自动分段
```

### 3. 启动

```bash
uv run python -m src.main
```

启动后：
- Web UI: <http://localhost:8000>
- OneBot WS: `ws://localhost:8765/ws/`

### 4. 接入 QQ (LLOneBot)

1. 安装 [LLOneBot](https://github.com/LLOneBot/LLOneBot)（LiteLoaderQQNT 插件）
2. 在 LLOneBot 设置中添加 WebSocket 客户端连接：`ws://<你的IP>:8765/ws/`
3. 保存后私聊你的 Bot 即可对话

## 与 Agent 对话

```
# 让它记住你
我以后都用中文回复，不要用英文

# 让它学新技能（自我修改）
请创建一个技能：当用户说"帮我写诗"时，写一首七言绝句

# 查看它的技能
你有哪些技能？

# 查看它的记忆
你记得关于我的什么？
```

## 项目结构

```
├── src/
│   ├── config.py          # 配置（config.yaml + .env）
│   ├── models.py          # 共享数据模型
│   ├── memory/            # 记忆子系统
│   ├── skills/            # 技能子系统
│   ├── sandbox/           # 沙箱执行器（进程隔离 + 路径防护）
│   ├── agent/             # LangGraph Agent 核心
│   ├── chat/              # OneBot v11 适配
│   ├── web/               # FastAPI Web UI
│   └── main.py            # 入口
├── skills/                # 技能文件（Agent 自修改）
├── memory/                # 记忆文件（Agent 自修改）
├── sandbox/               # 沙箱目录（Agent 代码执行隔离区）
│   └── workspace/         # Agent 可读写的工作区
├── static/                # Web UI 静态资源
└── templates/             # Web UI 模板
```

## 沙箱说明

Agent 的代码执行工具（`run_code`、`sandbox_write_file`、`sandbox_run_script` 等）
运行在隔离环境中：

| 防护 | 说明 |
|---|---|
| **进程隔离** | 代码在独立子进程中执行，崩溃不影响 Agent 主进程 |
| **文件隔离** | 所有文件读写强制限制在 `sandbox/workspace/` 内，`../` 与绝对路径越界会被拒绝 |
| **超时限制** | 单次执行默认 15 秒超时（`config.yaml` 的 `sandbox_timeout` 可调） |
| **输出限制** | 输出超过 20000 字符自动截断 |

> 注意：这是进程级沙箱，不是安全沙箱（如 Docker）。恶意代码理论上仍可访问
> 本机网络与系统资源，请仅在自己的可信环境中使用。

## 命令行模式

不启动 QQ/Web，纯 CLI 调试：

```bash
uv run python -m src.main --cli
```

## 测试

```bash
uv run pytest
```
