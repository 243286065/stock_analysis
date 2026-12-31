"""Web 观测与管理界面（含用户认证）。

用标准库 http.server 提供轻量 Web 服务，前端为单页应用，
通过 JSON API 观测模型、缓存、预测、准确率，管理模型/缓存/用户。
除注册、登录、健康检查外，所有 API 均需携带 Bearer token。
"""

from __future__ import annotations

import json
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

from . import auth
from .config import (
    PROJECT_ROOT,
    RemoteModelConfig,
    StatModelConfig,
    SymbolConfig,
    compute_config_hash,
    load_settings,
)
from .schemas import Market, Stage
from .service import PredictionService

_INDEX_PATH = Path(__file__).parent / "web" / "index.html"
_LOGIN_PATH = Path(__file__).parent / "web" / "login.html"

# 复盘图展示的 K 线根数，与预测服务取数口径一致以复用行情缓存
_REVIEW_BAR_COUNT = 30

# auto 模式下依赖缺失会静默退回 mock，把实际生效的数据源暴露给用户
_PROVIDER_LABELS = {
    "CnProvider": "akshare",
    "UsProvider": "yfinance",
    "MockProvider": "mock 合成",
}

# 后台预测任务：{task_id: {status, result, error}}
# 只保留最近 _TASKS_MAX 条，结果里带完整预测对象，不设上限会一直涨内存
_TASKS: dict[str, dict] = {}
_TASKS_MAX = 64
_TASKS_LOCK = threading.Lock()
_EXECUTOR = ThreadPoolExecutor(max_workers=2)


def _set_task(task_id: str, status: str, result=None, error=None) -> None:
    with _TASKS_LOCK:
        _TASKS[task_id] = {"status": status, "result": result, "error": error}
        while len(_TASKS) > _TASKS_MAX:
            # dict 保序，弹出最早写入的那条
            _TASKS.pop(next(iter(_TASKS)))


def _friendly_error(exc: Exception) -> str:
    """把异常转成面向用户的中文提示。"""
    name = type(exc).__name__
    if name == "DataError":
        return "数据源异常，请稍后重试"
    if name == "AuthError":
        return str(exc)
    if name == "KeyError":
        detail = exc.args[0] if exc.args else str(exc)
        return f"未找到资源：{detail}"
    msg = str(exc)
    return msg if msg else "操作失败"


def activate_model(service: PredictionService, name: str) -> None:
    """切换 active model：内存生效并写回数据库持久化。"""
    if not service.registry.has(name):
        raise KeyError(f"模型 {name} 未定义，可用：{service.registry.names}")
    service.registry.set_active(name)


def infer_market(symbol: str) -> Market:
    """按代码推断市场：纯数字视为 A 股，否则视为美股。"""
    return Market.CN if symbol.isdigit() else Market.US


def _save_symbols(settings) -> None:
    path = PROJECT_ROOT / "config" / "settings.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw["symbols"] = [s.model_dump(mode="json") for s in settings.symbols]
    path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def add_symbol(service: PredictionService, symbol: str, name: str = "") -> dict:
    """添加股票到股票池并持久化到 settings.yaml。"""
    symbol = symbol.strip().upper()
    if not symbol:
        raise ValueError("股票代码不能为空")
    if any(s.symbol == symbol for s in service.settings.symbols):
        raise ValueError(f"股票 {symbol} 已在股票池中")
    cfg = SymbolConfig(symbol=symbol, market=infer_market(symbol), name=name.strip() or symbol)
    service.settings.symbols.append(cfg)
    _save_symbols(service.settings)
    return cfg.model_dump(mode="json")


def remove_symbol(service: PredictionService, symbol: str) -> str:
    """从股票池移除股票并持久化。"""
    symbol = symbol.strip().upper()
    before = len(service.settings.symbols)
    service.settings.symbols = [s for s in service.settings.symbols if s.symbol != symbol]
    if len(service.settings.symbols) == before:
        raise KeyError(f"股票池中没有 {symbol}")
    _save_symbols(service.settings)
    return symbol


def add_model(service: PredictionService, body: dict) -> dict:
    """新增模型配置并持久化到数据库，运行时立即生效。"""
    name = (body.get("name") or "").strip()
    provider = (body.get("provider") or "").strip().lower()
    if not name:
        raise ValueError("模型名称不能为空")
    if provider not in ("stat", "openai", "ollama", "custom"):
        raise ValueError("provider 必须是 stat/openai/ollama/custom")
    if service.registry.has(name):
        raise ValueError(f"模型 {name} 已存在")

    api_key = ""
    if provider == "stat":
        cfg = StatModelConfig(name=name)
    else:
        model = (body.get("model") or "").strip()
        if not model:
            raise ValueError("远端模型需要填写 model")
        kwargs = {"name": name, "provider": provider, "model": model}
        base_url = (body.get("base_url") or "").strip()
        if base_url:
            kwargs["base_url"] = base_url
        cfg = RemoteModelConfig(**kwargs)
        api_key = (body.get("api_key") or "").strip()

    service.registry.add(cfg, api_key=api_key)
    return {"name": name, "provider": provider, "config_hash": compute_config_hash(cfg)}


def remove_model(service: PredictionService, name: str) -> str:
    """从数据库移除模型。禁止删除当前激活模型和统计基线。"""
    name = name.strip()
    if name == service.registry.active_name:
        raise ValueError("不能删除当前激活的模型，请先切换到其它模型")
    if not service.registry.has(name):
        raise KeyError(f"模型 {name} 不存在")
    if service.registry.config(name).provider == "stat":
        raise ValueError("不能删除统计基线模型")
    service.registry.remove(name)
    return name


# 周期性预测调度器（BackgroundScheduler），随 Web 进程运行
_SCHEDULER = None
_SCHEDULER_LOCK = threading.Lock()


def _scheduler_status() -> dict:
    with _SCHEDULER_LOCK:
        scheduler = _SCHEDULER
    if scheduler is None or not scheduler.running:
        return {"running": False, "jobs": []}
    jobs = []
    for job in scheduler.get_jobs():
        next_run = getattr(job, "next_run_time", None)
        jobs.append({
            "name": job.name,
            "next_run": next_run.isoformat() if next_run else None,
        })
    return {"running": True, "jobs": jobs}


def _scheduler_start(service: PredictionService) -> bool:
    global _SCHEDULER
    with _SCHEDULER_LOCK:
        if _SCHEDULER is not None and _SCHEDULER.running:
            return False
        from apscheduler.schedulers.background import BackgroundScheduler
        from zoneinfo import ZoneInfo

        from .scheduler import register_jobs
        from .schemas import MARKET_TIMEZONES, Market

        scheduler = BackgroundScheduler(timezone=ZoneInfo(MARKET_TIMEZONES[Market.CN]))
        register_jobs(scheduler, service)
        scheduler.start()
        _SCHEDULER = scheduler
        return True


def _scheduler_stop() -> bool:
    global _SCHEDULER
    with _SCHEDULER_LOCK:
        if _SCHEDULER is None:
            return False
        _SCHEDULER.shutdown(wait=False)
        _SCHEDULER = None
        return True


class _Handler(BaseHTTPRequestHandler):
    service: PredictionService = None  # type: ignore[assignment]

    # ---------- 基础工具 ----------

    def _send_json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass  # 客户端已断开，静默忽略

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            return {}

    def _serve_file(self, path: Path) -> None:
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ---------- 认证 ----------

    def _bearer_token(self) -> str | None:
        header = self.headers.get("Authorization", "")
        if header.startswith("Bearer "):
            return header[7:].strip()
        return None

    def _current_user(self) -> dict | None:
        token = self._bearer_token()
        if not token:
            return None
        return auth.authenticate(self.service.store, token)

    def _require_auth(self) -> dict | None:
        user = self._current_user()
        if user is None:
            self._send_json({"error": "未登录或会话已过期"}, 401)
            return None
        return user

    def _require_admin(self) -> dict | None:
        user = self._require_auth()
        if user is None:
            return None
        if user["role"] != "admin":
            self._send_json({"error": "需要管理员权限"}, 403)
            return None
        return user

    def _query_params(self) -> dict[str, list[str]]:
        return parse_qs(urlparse(self.path).query)

    def _int_param(self, key: str, default: int) -> int:
        values = self._query_params().get(key)
        if not values:
            return default
        try:
            return int(values[0])
        except (ValueError, TypeError):
            return default

    # ---------- 数据组装 ----------

    def _model_list(self) -> list:
        active = self.service.registry.active_name
        return [
            {**entry, "active": entry["name"] == active}
            for entry in self.service.registry.describe()
        ]

    def _overview(self) -> dict:
        s = self.service
        active = s.registry.active_name
        preds = s.store.list_predictions(limit=1)
        last_backfill = s.store.last_log_time("backfill")
        return {
            "active_model": active,
            "data_provider": s.settings.data.provider,
            "data_sources": {
                m.value: _PROVIDER_LABELS.get(type(p).__name__, type(p).__name__)
                for m, p in s.providers.items()
            },
            "models": self._model_list(),
            "cache": s.store.cache_stats(),
            "symbols": [m.model_dump(mode="json") for m in s.settings.symbols],
            "symbols_count": len(s.settings.symbols),
            "last_prediction_at": preds[0].target_date if preds else None,
            "last_backfill_at": last_backfill,
        }

    def _predictions(self, limit: int = 50, offset: int = 0) -> list:
        return [
            p.model_dump(mode="json")
            for p in self.service.store.list_predictions(limit=limit, offset=offset)
        ]

    def _accuracy(self) -> dict:
        from .evaluate import Evaluator

        return Evaluator(self.service).accuracy()

    def _stock_detail(self, symbol: str) -> dict:
        """返回单只股票最近走势、预测记录与历史复盘（预测 vs 实际）。"""
        from .evaluate import Evaluator

        cfg = self.service.settings.find_symbol(symbol)
        provider = self.service.provider_for(cfg.market)
        try:
            bars = provider.recent_bars(symbol, date.today(), count=_REVIEW_BAR_COUNT)
            bars_json = [
                {
                    "date": str(row["date"]),
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": float(row["volume"]),
                }
                for _, row in bars.iterrows()
            ]
        except Exception:  # noqa: BLE001 - 走势拉取失败不阻断详情返回
            bars_json = []

        preds = self.service.store.list_predictions(symbol=symbol, limit=20)
        review = Evaluator(self.service).accuracy(symbol=symbol)
        return {
            "symbol": symbol,
            "market": cfg.market.value,
            "name": cfg.name,
            "bars": bars_json,
            "predictions": [p.model_dump(mode="json") for p in preds],
            "metrics": review["summary"][0]["metrics"] if review["summary"] else None,
            "details": review["details"],
        }

    def _send_task(self, task_id: str) -> None:
        with _TASKS_LOCK:
            task = _TASKS.get(task_id)
        if task is None:
            self._send_json({"error": "任务不存在"}, 404)
        else:
            self._send_json(task)

    # ---------- GET 路由 ----------

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == "/login":
                self._serve_file(_LOGIN_PATH)
            elif path in ("/", "/index.html"):
                self._serve_file(_INDEX_PATH)
            elif path == "/api/health":
                self._send_json({"status": "ok"})
            elif path == "/api/me":
                user = self._require_auth()
                if user:
                    self._send_json(user)
            elif path == "/api/users":
                admin = self._require_admin()
                if admin:
                    self._send_json(self.service.store.list_users())
            elif path == "/api/run-logs":
                if self._require_auth():
                    self._send_json(
                        self.service.store.list_run_logs(
                            self._int_param("limit", 100), self._int_param("offset", 0)
                        )
                    )
            elif path == "/api/overview":
                if self._require_auth():
                    self._send_json(self._overview())
            elif path == "/api/models":
                if self._require_auth():
                    self._send_json(self._model_list())
            elif path == "/api/scheduler":
                if self._require_auth():
                    self._send_json(_scheduler_status())
            elif path == "/api/cache":
                if self._require_auth():
                    self._send_json(self.service.store.cache_stats())
            elif path == "/api/predictions":
                if self._require_auth():
                    self._send_json(
                        self._predictions(
                            self._int_param("limit", 50), self._int_param("offset", 0)
                        )
                    )
            elif path == "/api/accuracy":
                if self._require_auth():
                    self._send_json(self._accuracy())
            elif path.startswith("/api/stock/"):
                if self._require_auth():
                    self._send_json(self._stock_detail(path[len("/api/stock/"):]))
            elif path.startswith("/api/tasks/"):
                if self._require_auth():
                    self._send_task(path[len("/api/tasks/"):])
            else:
                self._send_json({"error": "not found"}, 404)
        except auth.AuthError as exc:
            self._send_json({"error": str(exc)}, 401)
        except (ValueError, KeyError) as exc:
            self._send_json({"error": _friendly_error(exc)}, 400)
        except Exception as exc:  # noqa: BLE001 - 统一转成 500 返回给前端
            self._send_json({"error": _friendly_error(exc)}, 500)

    # ---------- POST 路由 ----------

    def do_POST(self):
        path = urlparse(self.path).path
        body = self._read_body()
        try:
            if path == "/api/register":
                self._register(body)
            elif path == "/api/login":
                self._login(body)
            elif path == "/api/logout":
                self._logout()
            elif path == "/api/users":
                self._create_user(body)
            elif path == "/api/users/toggle":
                self._toggle_user(body)
            elif path == "/api/users/delete":
                self._delete_user(body)
            elif path == "/api/models/activate":
                self._activate(body)
            elif path == "/api/models/add":
                self._add_model(body)
            elif path == "/api/models/delete":
                self._remove_model(body)
            elif path == "/api/scheduler/start":
                self._start_scheduler(body)
            elif path == "/api/scheduler/stop":
                self._stop_scheduler(body)
            elif path == "/api/cache/clear":
                self._clear_cache()
            elif path == "/api/cache/purge":
                self._purge_cache()
            elif path == "/api/predict":
                self._run_predict(body)
            elif path == "/api/backfill":
                self._backfill(body)
            elif path == "/api/symbols":
                self._add_symbol(body)
            elif path == "/api/symbols/delete":
                self._remove_symbol(body)
            else:
                self._send_json({"error": "not found"}, 404)
        except auth.AuthError as exc:
            self._send_json({"error": str(exc)}, 401)
        except (ValueError, KeyError) as exc:
            self._send_json({"error": _friendly_error(exc)}, 400)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": _friendly_error(exc)}, 500)

    # ---------- 认证处理 ----------

    def _register(self, body: dict) -> None:
        user = auth.register(
            self.service.store, body.get("username", ""), body.get("password", "")
        )
        self._send_json({"username": user["username"], "role": user["role"]})

    def _login(self, body: dict) -> None:
        token = auth.login(
            self.service.store, body.get("username", ""), body.get("password", "")
        )
        self._send_json({"token": token})

    def _logout(self) -> None:
        token = self._bearer_token()
        auth.logout(self.service.store, token)
        self._send_json({"ok": True})

    # ---------- 用户管理（admin） ----------

    def _create_user(self, body: dict) -> None:
        admin = self._require_admin()
        if not admin:
            return
        user = auth.register(
            self.service.store, body.get("username", ""), body.get("password", "")
        )
        self._send_json({"username": user["username"], "role": user["role"]})

    def _toggle_user(self, body: dict) -> None:
        admin = self._require_admin()
        if not admin:
            return
        username = body.get("username", "")
        if username == admin["username"]:
            self._send_json({"error": "不能禁用自己"}, 400)
            return
        target = self.service.store.get_user(username)
        if target is None:
            self._send_json({"error": "用户不存在"}, 404)
            return
        new_active = 0 if target["is_active"] else 1
        self.service.store.update_user(username, is_active=new_active)
        self.service.store.log_run(
            "user_toggle", f"{username} -> active={new_active}", admin["username"]
        )
        self._send_json({"username": username, "is_active": new_active})

    def _delete_user(self, body: dict) -> None:
        admin = self._require_admin()
        if not admin:
            return
        username = body.get("username", "")
        if username == admin["username"]:
            self._send_json({"error": "不能删除自己"}, 400)
            return
        if not self.service.store.delete_user(username):
            self._send_json({"error": "用户不存在"}, 404)
            return
        self.service.store.log_run("user_delete", username, admin["username"])
        self._send_json({"deleted": username})

    # ---------- 业务处理 ----------

    def _activate(self, body: dict) -> None:
        user = self._require_auth()
        if not user:
            return
        name = body.get("name", "")
        activate_model(self.service, name)
        self.service.store.log_run("model_activate", name, user["username"])
        self._send_json({"active_model": name})

    def _add_model(self, body: dict) -> None:
        user = self._require_auth()
        if not user:
            return
        cfg = add_model(self.service, body)
        self.service.store.log_run(
            "model_add", f"{cfg['name']} ({cfg['provider']})", user["username"]
        )
        self._send_json(cfg)

    def _remove_model(self, body: dict) -> None:
        user = self._require_auth()
        if not user:
            return
        name = remove_model(self.service, body.get("name", ""))
        self.service.store.log_run("model_remove", name, user["username"])
        self._send_json({"removed": name})

    def _start_scheduler(self, body: dict) -> None:
        user = self._require_auth()
        if not user:
            return
        started = _scheduler_start(self.service)
        self.service.store.log_run(
            "scheduler_start", "started" if started else "already_running", user["username"]
        )
        self._send_json({"running": True, "changed": started})

    def _stop_scheduler(self, body: dict) -> None:
        user = self._require_auth()
        if not user:
            return
        stopped = _scheduler_stop()
        self.service.store.log_run(
            "scheduler_stop", "stopped" if stopped else "not_running", user["username"]
        )
        self._send_json({"running": False, "changed": stopped})

    def _clear_cache(self) -> None:
        user = self._require_auth()
        if not user:
            return
        removed = self.service.store.cache_clear()
        self.service.store.log_run("cache_clear", f"removed={removed}", user["username"])
        self._send_json({"removed": removed})

    def _purge_cache(self) -> None:
        user = self._require_auth()
        if not user:
            return
        result = self.service.store.purge_expired()
        self.service.store.log_run("cache_purge", str(result), user["username"])
        self._send_json(result)

    def _run_predict(self, body: dict) -> None:
        user = self._require_auth()
        if not user:
            return
        task_id = uuid.uuid4().hex
        _set_task(task_id, "running")

        def run() -> None:
            try:
                result = self._do_predict(body, user["username"])
                _set_task(task_id, "done", result=result)
            except Exception as exc:  # noqa: BLE001
                _set_task(task_id, "error", error=_friendly_error(exc))

        _EXECUTOR.submit(run)
        self._send_json({"task_id": task_id})

    def _do_predict(self, body: dict, username: str) -> list:
        from .scheduler.jobs import resolve_target

        market = Market(body["market"]) if body.get("market") else None
        model = body.get("model") or None

        stages_raw = body.get("stages") or [body.get("stage") or "overnight"]
        stages = [Stage(s) for s in stages_raw]

        symbols = body.get("symbols")
        if not symbols:
            symbols = [body["symbol"]] if body.get("symbol") else None

        # 目标日与数据截止日按阶段解析，与调度口径一致（见 scheduler.jobs.resolve_target）：
        # overnight 预测下一个交易日、数据取到今天；refresh/calibrated 预测当天。
        # 旧实现对所有阶段都用下一交易日且 as_of=target，导致三阶段结果完全一样。
        preds: list = []
        if symbols:
            cfgs = [self.service.settings.find_symbol(s) for s in symbols]
            for stage in stages:
                for cfg in cfgs:
                    target, as_of = resolve_target(self.service, cfg.market, stage)
                    preds.append(
                        self.service.predict(
                            cfg, target, stage, as_of=as_of, model_name=model
                        )
                    )
        else:
            markets = [market] if market else [
                m
                for m in Market
                if any(s.market is m for s in self.service.settings.symbols)
            ]
            for stage in stages:
                for mkt in markets:
                    target, as_of = resolve_target(self.service, mkt, stage)
                    preds.extend(
                        self.service.predict_pool(
                            target, stage, market=mkt, model_name=model, as_of=as_of
                        )
                    )

        self.service.store.log_run(
            "predict",
            f"symbols={len(symbols) if symbols else 'pool'} "
            f"stages={[s.value for s in stages]} n={len(preds)}",
            username,
        )
        return [p.model_dump(mode="json") for p in preds]

    def _backfill(self, body: dict) -> None:
        user = self._require_auth()
        if not user:
            return
        from .evaluate import Evaluator

        result = Evaluator(self.service).backfill(symbol=body.get("symbol"))
        self.service.store.log_run("backfill", str(result), user["username"])
        self._send_json(result)

    def _add_symbol(self, body: dict) -> None:
        user = self._require_auth()
        if not user:
            return
        cfg = add_symbol(
            self.service, body.get("symbol", ""), body.get("name", "")
        )
        self.service.store.log_run(
            "symbol_add", f"{cfg['symbol']} ({cfg['market']})", user["username"]
        )
        self._send_json(cfg)

    def _remove_symbol(self, body: dict) -> None:
        user = self._require_auth()
        if not user:
            return
        symbol = remove_symbol(self.service, body.get("symbol", ""))
        self.service.store.log_run("symbol_remove", symbol, user["username"])
        self._send_json({"removed": symbol})

    def log_message(self, format, *args):  # noqa: A002 - 访问日志落到 stderr/日志文件
        try:
            sys.stderr.write(f"[web] {self.address_string()} {format % args}\n")
            sys.stderr.flush()
        except Exception:  # noqa: BLE001 - 日志失败不影响服务
            pass


def run_server(
    service: PredictionService,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    _Handler.service = service
    server = ThreadingHTTPServer((host, port), _Handler)
    print(f"Web 界面已启动：http://{host}:{port}  （Ctrl+C 退出）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _scheduler_stop()
        server.server_close()


def build_service() -> PredictionService:
    return PredictionService.from_settings(load_settings())
