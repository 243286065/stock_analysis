"""SQLite 存储：预测留档、模型推理缓存、行情缓存、回测记录。

行情与推理结果都带过期时间，过期后自动重新拉取，避免用到陈旧数据。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from ..schemas import Prediction, Stage

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol      TEXT NOT NULL,
    market      TEXT NOT NULL,
    target_date TEXT NOT NULL,
    stage       TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    payload     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    UNIQUE(symbol, market, target_date, stage, config_hash)
);

CREATE TABLE IF NOT EXISTS prediction_actuals (
    symbol      TEXT NOT NULL,
    market      TEXT NOT NULL,
    target_date TEXT NOT NULL,
    high        REAL NOT NULL,
    low         REAL NOT NULL,
    close       REAL NOT NULL,
    prev_close  REAL NOT NULL,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (symbol, target_date)
);

CREATE TABLE IF NOT EXISTS model_cache (
    cache_key   TEXT PRIMARY KEY,
    config_hash TEXT NOT NULL,
    payload     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    expires_at  TEXT
);

CREATE TABLE IF NOT EXISTS bars_cache (
    cache_key  TEXT PRIMARY KEY,
    payload    TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT
);

CREATE TABLE IF NOT EXISTS meta (
    key        TEXT PRIMARY KEY,
    payload    TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backtest_runs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol     TEXT NOT NULL,
    started_at TEXT NOT NULL,
    metrics    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    salt          TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'user',
    is_active     INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    token      TEXT PRIMARY KEY,
    username   TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_logs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT NOT NULL,
    detail     TEXT NOT NULL,
    username   TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    name       TEXT PRIMARY KEY,
    payload    TEXT NOT NULL,
    api_key    TEXT NOT NULL DEFAULT '',
    is_active  INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_model_cache_expiry ON model_cache(expires_at);
CREATE INDEX IF NOT EXISTS idx_bars_cache_expiry ON bars_cache(expires_at);
CREATE INDEX IF NOT EXISTS idx_predictions_target ON predictions(target_date, stage);
CREATE INDEX IF NOT EXISTS idx_sessions_expiry ON sessions(expires_at);
CREATE INDEX IF NOT EXISTS idx_run_logs_created ON run_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_run_logs_kind_created ON run_logs(kind, created_at);
"""


# 运行日志保留天数，purge 时按此裁剪
RUN_LOG_RETENTION_DAYS = 90


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _df_to_blob(df: pd.DataFrame) -> str:
    out = df.copy()
    out["date"] = [d.isoformat() for d in out["date"]]
    return out.to_json(orient="split")


def _blob_to_df(blob: str) -> pd.DataFrame:
    raw = json.loads(blob)
    df = pd.DataFrame(raw["data"], columns=raw["columns"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def _raw_conn(self) -> sqlite3.Connection:
        """获取当前线程的 SQLite 连接并复用；配置 WAL 与 busy_timeout。

        WAL 提升并发读写，busy_timeout 避免多线程同时写时报 database is locked。
        """
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=5.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        return conn

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._raw_conn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    # ---------- 预测留档 ----------

    def save_prediction(self, prediction: Prediction) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO predictions
                    (symbol, market, target_date, stage, config_hash, payload, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prediction.symbol,
                    str(prediction.market),
                    prediction.target_date.isoformat(),
                    str(prediction.stage),
                    prediction.model.config_hash,
                    prediction.model_dump_json(),
                    _iso(_utc_now()),
                ),
            )

    def list_predictions(
        self,
        target_date: str | None = None,
        stage: Stage | None = None,
        symbol: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[Prediction]:
        sql = "SELECT payload FROM predictions"
        clauses: list[str] = []
        params: list[Any] = []
        if target_date:
            clauses.append("target_date = ?")
            params.append(target_date)
        if stage:
            clauses.append("stage = ?")
            params.append(str(stage))
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
        params.append(limit)
        params.append(offset)
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [Prediction.model_validate_json(row["payload"]) for row in rows]

    # ---------- 预测实际值回填 ----------

    def save_actual(
        self,
        symbol: str,
        market: str,
        target_date: str,
        high: float,
        low: float,
        close: float,
        prev_close: float,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO prediction_actuals
                    (symbol, market, target_date, high, low, close, prev_close, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    market,
                    target_date,
                    high,
                    low,
                    close,
                    prev_close,
                    _iso(_utc_now()),
                ),
            )

    def get_actual(self, symbol: str, target_date: str) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM prediction_actuals WHERE symbol = ? AND target_date = ?",
                (symbol, target_date),
            ).fetchone()
        return None if row is None else dict(row)

    def list_actuals(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM prediction_actuals ORDER BY target_date DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    # ---------- 模型配置 ----------

    def list_models(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT name, payload, api_key, is_active, updated_at FROM models ORDER BY name"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_model(self, name: str) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT name, payload, api_key, is_active, updated_at FROM models WHERE name = ?",
                (name,),
            ).fetchone()
        return None if row is None else dict(row)

    def save_model(self, name: str, payload: str, api_key: str = "") -> None:
        """新增或更新模型配置；不改变其激活状态。"""
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO models (name, payload, api_key, is_active, updated_at)
                VALUES (?, ?, ?, 0, ?)
                ON CONFLICT(name) DO UPDATE SET
                    payload = excluded.payload,
                    api_key = excluded.api_key,
                    updated_at = excluded.updated_at
                """,
                (name, payload, api_key, _iso(_utc_now())),
            )

    def delete_model(self, name: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM models WHERE name = ?", (name,))

    def set_active_model(self, name: str) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE models SET is_active = 0")
            conn.execute("UPDATE models SET is_active = 1 WHERE name = ?", (name,))

    def get_active_model(self) -> str | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT name FROM models WHERE is_active = 1 LIMIT 1"
            ).fetchone()
        return None if row is None else row["name"]

    # ---------- 模型推理缓存 ----------

    def cache_get(self, cache_key: str) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT payload, expires_at FROM model_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        if row["expires_at"] and _utc_now() > datetime.fromisoformat(row["expires_at"]):
            self.cache_delete(cache_key)
            return None
        return json.loads(row["payload"])

    def cache_set(
        self,
        cache_key: str,
        payload: dict,
        config_hash: str,
        ttl_hours: float | None = None,
    ) -> None:
        expires = None if ttl_hours is None else _iso(_utc_now() + timedelta(hours=ttl_hours))
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO model_cache
                    (cache_key, config_hash, payload, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cache_key, config_hash, json.dumps(payload, ensure_ascii=False),
                 _iso(_utc_now()), expires),
            )

    def cache_delete(self, cache_key: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM model_cache WHERE cache_key = ?", (cache_key,))

    def cache_clear(self) -> int:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM model_cache")
            return cur.rowcount

    def cache_stats(self) -> dict:
        """统计各类缓存的规模与过期情况，用于观测缓存是否按预期工作。"""
        now = _iso(_utc_now())

        def _count(table: str) -> dict:
            with self._conn() as conn:
                total = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                active = conn.execute(
                    f"SELECT COUNT(*) FROM {table} "
                    "WHERE expires_at IS NULL OR expires_at >= ?",
                    (now,),
                ).fetchone()[0]
            return {"total": total, "active": active}

        with self._conn() as conn:
            predictions = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]

        return {
            "model_cache": _count("model_cache"),
            "bars_cache": _count("bars_cache"),
            "predictions": predictions,
        }

    # ---------- 行情缓存 ----------

    def bars_get(self, cache_key: str) -> pd.DataFrame | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT payload, expires_at FROM bars_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        if row["expires_at"] and _utc_now() > datetime.fromisoformat(row["expires_at"]):
            self.bars_delete(cache_key)
            return None
        return _blob_to_df(row["payload"])

    def bars_set(self, cache_key: str, df: pd.DataFrame, ttl_hours: float) -> None:
        expires = _iso(_utc_now() + timedelta(hours=ttl_hours))
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO bars_cache
                    (cache_key, payload, created_at, expires_at)
                VALUES (?, ?, ?, ?)
                """,
                (cache_key, _df_to_blob(df), _iso(_utc_now()), expires),
            )

    def bars_delete(self, cache_key: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM bars_cache WHERE cache_key = ?", (cache_key,))

    # ---------- 小型元数据（如节假日表） ----------

    def meta_get(self, key: str) -> Any:
        with self._conn() as conn:
            row = conn.execute("SELECT payload FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else json.loads(row["payload"])

    def meta_set(self, key: str, value: Any) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, payload, updated_at) VALUES (?, ?, ?)",
                (key, json.dumps(value, ensure_ascii=False), _iso(_utc_now())),
            )

    # ---------- 回测记录 ----------

    def save_backtest(self, symbol: str, metrics: dict) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO backtest_runs (symbol, started_at, metrics) VALUES (?, ?, ?)",
                (symbol, _iso(_utc_now()), json.dumps(metrics, ensure_ascii=False)),
            )

    # ---------- 维护 ----------

    def purge_expired(self) -> dict[str, int]:
        now = _iso(_utc_now())
        logs_cutoff = _iso(_utc_now() - timedelta(days=RUN_LOG_RETENTION_DAYS))
        with self._conn() as conn:
            model_removed = conn.execute(
                "DELETE FROM model_cache WHERE expires_at IS NOT NULL AND expires_at < ?",
                (now,),
            ).rowcount
            bars_removed = conn.execute(
                "DELETE FROM bars_cache WHERE expires_at IS NOT NULL AND expires_at < ?",
                (now,),
            ).rowcount
            logs_removed = conn.execute(
                "DELETE FROM run_logs WHERE created_at < ?", (logs_cutoff,)
            ).rowcount
        return {
            "model_cache": model_removed,
            "bars_cache": bars_removed,
            "run_logs": logs_removed,
        }

    # ---------- 用户与会话 ----------

    def create_user(
        self,
        username: str,
        password_hash: str,
        salt: str,
        role: str = "user",
    ) -> dict | None:
        """创建用户；用户名已存在时返回 None。"""
        try:
            with self._conn() as conn:
                conn.execute(
                    """
                    INSERT INTO users (username, password_hash, salt, role, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (username, password_hash, salt, role, _iso(_utc_now())),
                )
        except sqlite3.IntegrityError:
            return None
        return {"username": username, "role": role}

    def get_user(self, username: str) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()
        return None if row is None else dict(row)

    def list_users(self) -> list[dict]:
        """列出用户（不含密码哈希与盐）。"""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, username, role, is_active, created_at FROM users ORDER BY id"
            ).fetchall()
        return [dict(row) for row in rows]

    def update_user(
        self,
        username: str,
        *,
        role: str | None = None,
        is_active: int | None = None,
    ) -> bool:
        with self._conn() as conn:
            if role is not None:
                conn.execute(
                    "UPDATE users SET role = ? WHERE username = ?", (role, username)
                )
            if is_active is not None:
                conn.execute(
                    "UPDATE users SET is_active = ? WHERE username = ?",
                    (is_active, username),
                )
        return True

    def delete_user(self, username: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM users WHERE username = ?", (username,))
            if cur.rowcount == 0:
                return False
            conn.execute("DELETE FROM sessions WHERE username = ?", (username,))
        return True

    def count_users(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    def create_session(self, token: str, username: str, expires_at: str) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (token, username, created_at, expires_at)
                VALUES (?, ?, ?, ?)
                """,
                (token, username, _iso(_utc_now()), expires_at),
            )

    def get_session(self, token: str) -> dict | None:
        """返回有效会话，过期或不存在返回 None。"""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE token = ?", (token,)
            ).fetchone()
        if row is None:
            return None
        session = dict(row)
        if _utc_now() > datetime.fromisoformat(session["expires_at"]):
            self.delete_session(token)
            return None
        return session

    def delete_session(self, token: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))

    def purge_expired_sessions(self) -> int:
        now = _iso(_utc_now())
        with self._conn() as conn:
            return conn.execute(
                "DELETE FROM sessions WHERE expires_at < ?", (now,)
            ).rowcount

    # ---------- 运行日志 ----------

    def log_run(self, kind: str, detail: str, username: str | None = None) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO run_logs (kind, detail, username, created_at) VALUES (?, ?, ?, ?)",
                (kind, detail, username, _iso(_utc_now())),
            )

    def list_run_logs(self, limit: int = 100, offset: int = 0) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM run_logs ORDER BY id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    def last_log_time(self, kind: str) -> str | None:
        """返回某类日志最近一次的时间，供概览等只关心最新一条的场景使用。"""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT MAX(created_at) FROM run_logs WHERE kind = ?", (kind,)
            ).fetchone()
        return None if row is None or row[0] is None else row[0]