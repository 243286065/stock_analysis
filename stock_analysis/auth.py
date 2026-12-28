"""用户认证：密码哈希、注册、登录、会话校验。

密码用 PBKDF2-SHA256 加盐哈希，会话用随机 token 存 SQLite。
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone

SESSION_TTL_HOURS = 24 * 7  # 会话有效期 7 天

# 密码哈希迭代次数；LEGACY 用于兼容加固前注册的旧账号
PBKDF2_ITERATIONS = 600_000
LEGACY_PBKDF2_ITERATIONS = 100_000


class AuthError(Exception):
    """认证失败（凭据错误、用户名冲突等）。"""


def _digest(password: str, salt: str, iterations: int) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations
    ).hex()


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
    user = store.get_user((username or "").strip())
    if user is None or not user["is_active"]:
        raise AuthError("用户名或密码错误")
    if not verify_password(password, user["salt"], user["password_hash"]):
        raise AuthError("用户名或密码错误")

    token = secrets.token_urlsafe(32)
    expires = _utc_now() + timedelta(hours=SESSION_TTL_HOURS)
    store.purge_expired_sessions()
    store.create_session(token, user["username"], expires.isoformat())
    store.log_run("login", user["username"], user["username"])
    return token


def authenticate(store, token: str) -> dict | None:
    """校验 token，返回脱敏用户 {username, role} 或 None。"""
    if not token:
        return None
    session = store.get_session(token)
    if session is None:
        return None
    user = store.get_user(session["username"])
    if user is None or not user["is_active"]:
        return None
    return {"username": user["username"], "role": user["role"]}


def logout(store, token: str) -> None:
    if token:
        store.delete_session(token)
