# Employee Assistant Chatbot

企业员工服务与智能运维助手。项目提供一个由 FastAPI 驱动的 Web 界面和 API，支持员工制度/流程知识库问答、文档上传与向量索引，以及基于 Plan-Execute-Replan 的流式 AIOps 诊断。

> 当前仓库是可运行的演示与研发基线。员工服务知识库使用仓库内 Markdown 文档；AIOps 的本地 MCP 监控和日志工具默认返回模拟数据，接入生产系统前请替换对应实现。

## 功能

- **员工服务问答**：对制度、报修、权限、报销与差旅等问题进行 RAG 检索增强回答。
- **流式对话**：浏览器和 `POST /api/chat_stream` 通过 SSE 接收工具调用、回答内容和完成事件。
- **知识库管理**：上传 `.md`/`.txt` 文档，自动切分、向量化并写入 Milvus。
- **AIOps 诊断**：Planner 制定诊断计划，Executor 调用工具，Replanner 根据证据调整流程并输出报告。
- **MCP 工具**：内置 CLS 日志查询服务和 Monitor 监控服务，供 AIOps Agent 调用。
- **可观测性示例**：Docker Compose 同时提供 Milvus、Attu、Prometheus 和 Blackbox Exporter。

## 架构

```text
浏览器 / API 客户端
        |
     FastAPI (:9900)
     /      |       \
  对话    文件索引    AIOps SSE
    |        |          |
 Agentic RAG  Milvus   Planner -> Executor -> Replanner
    |                     |
 DashScope LLM       MCP CLS / Monitor + Prometheus
```

前端是 `static/` 下的原生 HTML/CSS/JavaScript，由 FastAPI 直接托管，不需要单独的 Node.js 前端工程。

## 环境要求

- Python 3.11 - 3.13（项目声明为 `>=3.11,<3.14`）
- Docker Desktop 或其他 Docker Engine + Compose v2
- DashScope API Key（对话和 embedding 必需）
- 推荐安装 [uv](https://docs.astral.sh/uv/)

## 快速开始（macOS / Linux）

```bash
git clone https://github.com/assbook/employee-assistant-chatbot.git
cd employee-assistant-chatbot

uv venv --python 3.11
source .venv/bin/activate
uv pip install -e '.[dev]'

cp .env.example .env
# 编辑 .env，至少填写 DASHSCOPE_API_KEY

# 启动 Milvus、MCP 服务和 FastAPI，并索引 aiops-docs/
make init
```

初始化完成后访问：

- Web 界面：<http://localhost:9900/>
- OpenAPI 文档：<http://localhost:9900/docs>
- 健康检查：<http://localhost:9900/health>
- Attu：<http://localhost:8000/>
- Prometheus：<http://localhost:9090/>

也可以分步运行：

```bash
make up       # 启动 Milvus / Prometheus 等容器
make start    # 启动 CLS MCP、Monitor MCP 和 FastAPI
make wait     # 等待 /health 就绪
make upload   # 上传并索引 aiops-docs/*.md
```

开发模式使用 `make dev`，停止本地服务使用 `make stop`，停止容器使用 `make down`。

### Windows

先安装并启动 Docker Desktop，创建 `.env` 后执行：

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env
.\start-windows.bat
```

停止服务：`.\stop-windows.bat`。

## 配置

复制 `.env.example` 为 `.env`。常用配置如下：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DASHSCOPE_API_KEY` | 无 | DashScope LLM 和 embedding 密钥，必填 |
| `DASHSCOPE_MODEL` | `qwen-max` | 对话模型 |
| `DASHSCOPE_EMBEDDING_MODEL` | `text-embedding-v4` | embedding 模型 |
| `MILVUS_HOST` / `MILVUS_PORT` | `localhost` / `19530` | Milvus 地址 |
| `RAG_TOP_K` | `3` | 最终保留的检索证据数 |
| `RAG_RETRIEVAL_K` | `10` | 初始检索数量 |
| `MCP_CLS_URL` | `http://localhost:8003/mcp` | CLS MCP 地址 |
| `MCP_MONITOR_URL` | `http://localhost:8004/mcp` | Monitor MCP 地址 |
| `PROMETHEUS_BASE_URL` | `http://127.0.0.1:9090` | Prometheus 地址 |

不要提交 `.env` 或任何 API Key。仓库只提供 `.env.example`。

## API

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/health` | 检查 FastAPI 与 Milvus 状态 |
| `POST` | `/api/chat_stream` | SSE 流式员工服务问答 |
| `POST` | `/api/chat` | 非流式问答（兼容 API 客户端） |
| `POST` | `/api/chat/clear` | 清空会话历史 |
| `GET` | `/api/chat/session/{session_id}` | 查看会话信息 |
| `POST` | `/api/upload` | 上传并索引 `.md` 或 `.txt` |
| `POST` | `/api/index_directory` | 索引指定目录 |
| `POST` | `/api/aiops` | SSE AIOps 诊断 |

员工问答示例：

```bash
curl -N http://localhost:9900/api/chat_stream \
  -H 'Content-Type: application/json' \
  -d '{"Id":"demo-session","Question":"报销差旅费需要哪些材料？"}'
```

上传知识库文档：

```bash
curl -X POST http://localhost:9900/api/upload \
  -F 'file=@docs/employee-service-knowledge/01_查询制度.md'
```

## 项目结构

```text
app/
  main.py                  FastAPI 入口与静态页面托管
  api/                     对话、文件、健康检查、AIOps 路由
  services/                RAG、切分、embedding、索引与 AIOps 服务
  agent/aiops/             Planner / Executor / Replanner
  core/                    LLM 工厂与 Milvus 客户端
  tools/                   Agent 工具
static/                    Web UI
docs/employee-service-knowledge/  员工服务知识库
aiops-docs/                AIOps 运维知识库
mcp_servers/               CLS 与 Monitor MCP 服务
monitoring/                Prometheus / Blackbox 配置
tests/                     单元与路由测试
vector-database.yml        Milvus、Attu、Prometheus Compose 配置
Makefile                   本地开发与服务管理命令
```

## 测试与代码检查

```bash
pytest
make lint
make format
```

测试默认覆盖聊天路由、RAG 检索/重排、流式 UI 和 Prometheus 配置；依赖外部 DashScope、Milvus 或真实监控系统的流程需要先按上文启动服务。

## MCP 与生产接入边界

`mcp_servers/cls_server.py` 和 `mcp_servers/monitor_server.py` 是可替换的本地 FastMCP 示例，当前工具数据为 mock。生产环境应在不改变工具契约的前提下接入真实 CLS、Prometheus、日志平台或工单系统，并在部署前补充鉴权、限流、审计和敏感信息脱敏。

## 许可证

MIT License。作者：assbook。
