"""用户认证：密码哈希、注册、登录、会话校验。

密码用 PBKDF2-SHA256 加盐哈希，会话用随机 token 存 SQLite。
"""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone

SESSION_TTL_HOURS = 24 * 7  # 会话有效期 7 天

# 密码哈希迭代次数；LEGACY 用于兼容加固前注册的旧账号
PBKDF2_ITERATIONS = 600_000
LEGACY_PBKDF2_ITERATIONS = 100_000

# 会话校验结果缓存：每个请求都要过认证，缓存两次 SQLite 查询避免重复开销
_SESSION_CACHE_TTL = 30.0
_SESSION_CACHE_MAX = 512
_SESSION_CACHE: dict[str, tuple[dict | None, float]] = {}
_CACHE_LOCK = threading.Lock()

# 登录失败限速
_LOGIN_MAX_FAILURES = 5
_LOGIN_WINDOW_SECONDS = 300.0
_LOGIN_BLOCK_SECONDS = 60.0
_LOGIN_FAILURES: dict[str, list[float]] = {}


class AuthError(Exception):
    """认证失败（凭据错误、用户名冲突等）。"""


def _digest(password: str, salt: str, iterations: int) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations
    ).hex()


# 用户不存在时也走一遍哈希，避免通过响应快慢枚举用户名
_DUMMY_SALT = "0" * 32


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    """返回 (hash, salt)；salt 为 None 时生成新盐。"""
    if salt is None:
        salt = secrets.token_hex(16)
    return _digest(password, salt, PBKDF2_ITERATIONS), salt


def verify_password(password: str, salt: str, expected_hash: str) -> bool:
    """校验密码；同时兼容旧迭代次数的历史哈希，避免升级后旧账号无法登录。"""
    for iterations in (PBKDF2_ITERATIONS, LEGACY_PBKDF2_ITERATIONS):
        if secrets.compare_digest(_digest(password, salt, iterations), expected_hash):
            return True
    return False


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def register(store, username: str, password: str) -> dict:
    """注册用户。第一个注册的用户自动成为 admin。"""
    username = (username or "").strip()
    if not 3 <= len(username) <= 32:
        raise AuthError("用户名长度需在 3-32 个字符之间")
    if len(password) < 6:
        raise AuthError("密码至少 6 位")

    role = "admin" if store.count_users() == 0 else "user"
    password_hash, salt = hash_password(password)
    user = store.create_user(username, password_hash, salt, role)
    if user is None:
        raise AuthError("用户名已存在")
    store.log_run("register", username, username)
    return user


def login(store, username: str, password: str) -> str:
    """校验凭据，成功返回 session token。"""
    username = (username or "").strip()
    _check_login_rate(username)
    user = store.get_user(username)
    if user is None:
        # 仍然算一次哈希，让用户存在与不存在的耗时接近
        verify_password(password, _DUMMY_SALT, "0" * 128)
        raise AuthError("用户名或密码错误")
    if not user["is_active"]:
        raise AuthError("用户名或密码错误")
    if not verify_password(password, user["salt"], user["password_hash"]):
        _record_failure(username)
        raise AuthError("用户名或密码错误")

    _clear_failures(username)
    token = secrets.token_urlsafe(32)
    expires = _utc_now() + timedelta(hours=SESSION_TTL_HOURS)
    store.purge_expired_sessions()
    store.create_session(token, user["username"], expires.isoformat())
    store.log_run("login", user["username"], user["username"])
    return token


def _check_login_rate(username: str) -> None:
    """连续失败过多时暂时拒绝登录，防止离线暴力猜密码。"""
    now = time.monotonic()
    with _CACHE_LOCK:
        failures = [t for t in _LOGIN_FAILURES.get(username, ()) if now - t < _LOGIN_WINDOW_SECONDS]
        _LOGIN_FAILURES[username] = failures
        if len(failures) < _LOGIN_MAX_FAILURES:
            return
        blocked_until = failures[-1] + _LOGIN_BLOCK_SECONDS
    if now < blocked_until:
        raise AuthError("失败次数过多，请 1 分钟后再试")


def _record_failure(username: str) -> None:
    with _CACHE_LOCK:
        _LOGIN_FAILURES.setdefault(username, []).append(time.monotonic())


def _clear_failures(username: str) -> None:
    with _CACHE_LOCK:
        _LOGIN_FAILURES.pop(username, None)


def authenticate(store, token: str) -> dict | None:
    """校验 token，返回脱敏用户 {username, role} 或 None。"""
    if not token:
        return None
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _SESSION_CACHE.get(token)
        if cached is not None and cached[1] > now:
            return cached[0]
        if cached is not None:
            _SESSION_CACHE.pop(token, None)

    user = _resolve_session(store, token)
    result = None if user is None else {"username": user["username"], "role": user["role"]}
    with _CACHE_LOCK:
        if len(_SESSION_CACHE) >= _SESSION_CACHE_MAX:
            for key in [k for k, (_, exp) in _SESSION_CACHE.items() if exp <= now]:
                _SESSION_CACHE.pop(key, None)
        _SESSION_CACHE[token] = (result, now + _SESSION_CACHE_TTL)
    return result


def _resolve_session(store, token: str) -> dict | None:
    session = store.get_session(token)
    if session is None:
        return None
    user = store.get_user(session["username"])
    if user is None or not user["is_active"]:
        return None
    return user


def invalidate_session(token: str) -> None:
    """登出或改权限后立即失效缓存，不必等 TTL。"""
    with _CACHE_LOCK:
        _SESSION_CACHE.pop(token, None)


def logout(store, token: str) -> None:
    if token:
        invalidate_session(token)
        store.delete_session(token)
