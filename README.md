# 股票 AI 分析系统

每天盘前（9:30 前）预测给定股票**当日交易最高价、最低价**，并给出**买入建议**（按推荐仓位百分比），支持自定义模型配置与缓存。

## 核心功能

- **三阶段盘前预测**：收盘后初版（overnight）→ 开盘前刷新（refresh）→ 盘前竞价校准（calibrated），三个阶段都预测同一个目标交易日
- **输出**：高低价区间、点估计、上涨概率、建议仓位
- **模型可配置 + 缓存**：模型配置（含 API key）存 SQLite，Web 界面增删/切换；配置变更自动失效缓存；支持统计基线、OpenAI 兼容接口、Ollama
- **数据源健壮性**：A 股腾讯→新浪→东方财富、美股 yfinance→新浪，多源自动降级 + 指数退避重试 + 健康度记忆
- **回测与准确率**：覆盖率 / MAPE / 方向准确率 / Brier / 策略超额收益；每日收盘后自动回填实际值并统计
- **定时调度**：按 A 股（北京）与美股（美东）各自时区自动执行预测与回填
- **Web 观测与管理**：登录认证、多股多阶段预测、股票/模型增删、走势图、用户管理
- **新闻源**：东方财富个股新闻，仅喂摘要给 LLM（不取全文，控制 token）

## 环境要求

- Python ≥ 3.12

## 安装

```powershell
cd stock_analysis
pip install -e ".[cn,us]"   # 同时装 A 股 + 美股数据源
```

- 只用 A 股：`pip install -e ".[cn]"`
- 运行测试额外装：`pip install -e ".[dev]"`

## 快速开始

```powershell
# 1. 启动 Web 服务
python -m stock_analysis.cli web --port 8080 --host 0.0.0.0

# 或以后台服务运行（日志写入 data/web.log，PID 写入 data/web.pid）
python -m stock_analysis.cli web --port 8080 --host 0.0.0.0 --daemon

# 2. 浏览器打开 http://127.0.0.1:8080
#    首次跳转登录页 → 注册账号（第一个账号自动成为管理员）
```

### 重启 / 停止后台服务

```powershell
# 停止（读取 data/web.pid，校验进程身份后终止）
python -m stock_analysis.cli web --stop

# 重启 = 先停再起
python -m stock_analysis.cli web --stop
python -m stock_analysis.cli web --port 8080 --host 0.0.0.0 --daemon
```

> 注意：页面里启动的「周期预测」调度器是内存状态，服务重启后会回到「已停止」，需在设置页重新点一次「启动周期预测」。

## 命令行使用

安装后可用 `stock-ai` 命令（等价于 `python -m stock_analysis.cli`）。

| 命令 | 用途 |
|---|---|
| `models` | 列出已配置的模型 |
| `predict [--symbol 600519] [--stage overnight] [--market CN]` | 生成预测（缺省预测整个股票池） |
| `backtest [--symbol ...] [--start 2025-01-01] [--end 2025-12-31]` | 用历史数据回测统计基线 |
| `evaluate [--symbol ...]` | 回填实际值并统计预测准确率 |
| `schedule` / `schedule --dry-run` | 启动定时调度 / 只打印任务 |
| `run-once --market CN --stage overnight` | 手动执行某市场某阶段任务 |
| `cache stats` / `cache clear` / `cache purge` | 查看 / 清空 / 清理缓存 |
| `web [--host 127.0.0.1] [--port 8000] [--daemon] [--log 路径]` | 启动 Web 界面，`--daemon` 后台运行 |
| `web --stop` | 停止后台运行的 Web 服务（依据 `data/web.pid`） |

示例：

```powershell
# 预测单只股票，输出完整详情
python -m stock_analysis.cli predict --symbol 600519 --detail

# 回测整个股票池
python -m stock_analysis.cli backtest --start 2025-01-01 --end 2025-06-30

# 回填 + 准确率
python -m stock_analysis.cli evaluate
```

## Web 界面

- **观测 tab**：概览 KPI、触发预测（多股 × 多阶段）、准确率、最近预测、缓存、单股详情（走势图 + 预测历史）
- **设置 tab**：模型切换与增删、股票池管理、用户管理（仅管理员）、运行日志

## 配置

| 文件 | 用途 |
|---|---|
| `config/settings.yaml` | 股票池、数据源、预测参数、调度、报告 |
| `config/models.yaml` | 模型配置种子（仅首次运行时导入数据库，之后以数据库为准） |
| `config/secrets.yaml` | API key 种子（可选，仅首次导入用；后续 key 存数据库） |
| `data/stock_analysis.db` | SQLite 数据库（模型配置、预测、缓存、用户、日志，自动创建） |

### 使用 LLM 模型

默认模型是 `stat-baseline`（确定性统计模型，无需联网、无需 key）。要用 DeepSeek / OpenAI：

1. 在 Web 设置页「模型」添加，例如 DeepSeek：
   - 名称：`deepseek`
   - 类型：`自定义（OpenAI 兼容）`
   - 模型标识：`deepseek-chat`
   - API 地址：`https://api.deepseek.com`
   - API Key：`sk-你的key`
2. 点「激活」切换到该模型

API key 存 SQLite 数据库，不会进入 git。也可以留空 key、改用环境变量（`api_key_env` 字段指向的环境变量名）。

## 定时调度

`python -m stock_analysis.cli schedule` 会按两个市场时区注册任务：

| 时点（本地时区） | 任务 |
|---|---|
| 收盘后 | 生成次日预测（overnight） |
| 收盘后 +10 分钟 | 回填当日实际值 + 评估准确率 |
| 开盘前 | 刷新预测（refresh） |
| 盘前 | 竞价校准（calibrated） |

## 项目结构

```
stock_analysis/
├── cli.py            # 命令行入口
├── service.py        # 编排层（取数→预测→落库）
├── webapp.py         # Web HTTP 服务（标准库实现）
├── auth.py           # 用户认证（PBKDF2 加盐哈希）
├── config.py         # 配置加载与校验
├── models/           # 模型注册表 + 统计基线 + LLM 实现
├── data/             # 行情数据源（多源降级、重试、健康度）+ 新闻源
├── features/         # 技术指标（波动率、动量等）
├── predict/          # 区间计算、概率、仓位推导
├── store/            # SQLite 存储（预测、缓存、用户、日志）
├── scheduler/        # 定时任务
├── backtest/         # 回测引擎
├── evaluate.py       # 准确率评估
├── report/           # 终端 / JSON 报告
└── web/              # 前端页面（index.html / login.html）
```

## 运行测试

```powershell
python -m pytest -q
```
