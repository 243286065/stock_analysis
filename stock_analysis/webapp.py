"""Web 观测与管理界面（含用户认证）。

用标准库 http.server 提供轻量 Web 服务，前端为单页应用，
通过 JSON API 观测模型、缓存、预测、准确率，管理模型/缓存/用户。
除注册、登录、健康检查外，所有 API 均需携带 Bearer token。
"""

from __future__ import annotations

import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

from . import auth
from .config import PROJECT_ROOT, load_settings
from .schemas import Market, Stage
from .service import PredictionService

_INDEX_PATH = Path(__file__).parent / "web" / "index.html"
_LOGIN_PATH = Path(__file__).parent / "web" / "login.html"

# 后台预测任务：{task_id: {status, result, error}}
_TASKS: dict[str, dict] = {}
_TASKS_LOCK = threading.Lock()
_EXECUTOR = ThreadPoolExecutor(max_workers=2)


def _set_task(task_id: str, status: str, result=None, error=None) -> None:
    with _TASKS_LOCK:
        _TASKS[task_id] = {"status": status, "result": result, "error": error}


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
    """切换 active model：内存生效并写回 settings.yaml 持久化。"""
    if not service.registry.has(name):
        raise KeyError(f"模型 {name} 未定义，可用：{service.registry.names}")
    service.settings.active_model = name

    path = PROJECT_ROOT / "config" / "settings.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw["active_model"] = name
    path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


class _Handler(BaseHTTPRequestHandler):
    service: PredictionService = None  # type: ignore[assignment]

    # ---------- 基础工具 ----------

    def _send_json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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

    def _overview(self) -> dict:
        s = self.service
        models = []
        for entry in s.registry.describe():
            entry["active"] = entry["name"] == s.settings.active_model
            models.append(entry)
        return {
            "active_model": s.settings.active_model,
            "data_provider": s.settings.data.provider,
            "models": models,
            "cache": s.store.cache_stats(),
            "symbols": [m.model_dump(mode="json") for m in s.settings.symbols],
        }

    def _predictions(self, limit: int = 50, offset: int = 0) -> list:
        return [
            p.model_dump(mode="json")
            for p in self.service.store.list_predictions(limit=limit, offset=offset)
        ]

    def _default_target(self, market: Market | None) -> date:
        calendar = self.service.provider_for(market or Market.CN).calendar
        return calendar.next_trade_date(date.today())

    def _accuracy(self) -> dict:
        from .evaluate import Evaluator

        return Evaluator(self.service).accuracy()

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
                    self._send_json(self._overview()["models"])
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
            elif path.startswith("/api/tasks/"):
                if self._require_auth():
                    self._send_task(path[len("/api/tasks/"):])
            else:
                self._send_json({"error": "not found"}, 404)
        except auth.AuthError as exc:
            self._send_json({"error": str(exc)}, 401)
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
            elif path == "/api/cache/clear":
                self._clear_cache()
            elif path == "/api/cache/purge":
                self._purge_cache()
            elif path == "/api/predict":
                self._run_predict(body)
            elif path == "/api/backfill":
                self._backfill(body)
            else:
                self._send_json({"error": "not found"}, 404)
        except auth.AuthError as exc:
            self._send_json({"error": str(exc)}, 401)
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
        market = Market(body["market"]) if body.get("market") else None
        stage = Stage(body.get("stage", "overnight"))
        model = body.get("model") or None
        target = self._default_target(market)

        if body.get("symbol"):
            cfg = self.service.settings.find_symbol(body["symbol"])
            preds = [self.service.predict(cfg, target, stage, model_name=model)]
        else:
            preds = self.service.predict_pool(
                target, stage, market=market, model_name=model
            )
        self.service.store.log_run(
            "predict",
            f"symbol={body.get('symbol') or 'pool'} stage={stage.value} n={len(preds)}",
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

    def log_message(self, format, *args):  # noqa: A002 - 精简访问日志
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
        server.server_close()


def build_service() -> PredictionService:
    return PredictionService.from_settings(load_settings())
