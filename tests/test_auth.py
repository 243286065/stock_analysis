"""用户认证的测试：密码哈希、注册、登录、会话校验、禁用。"""

from __future__ import annotations

import pytest

from stock_analysis.auth import (
    AuthError,
    authenticate,
    hash_password,
    login,
    logout,
    register,
    verify_password,
)
from stock_analysis.store import Store


@pytest.fixture()
def store(tmp_path) -> Store:
    return Store(tmp_path / "auth.db")


def test_hash_and_verify():
    digest, salt = hash_password("secret123")
    assert verify_password("secret123", salt, digest)
    assert not verify_password("wrong", salt, digest)


def test_first_user_is_admin(store):
    assert register(store, "alice", "password1")["role"] == "admin"
    assert register(store, "bob", "password2")["role"] == "user"


def test_register_duplicate_username(store):
    register(store, "alice", "password1")
    with pytest.raises(AuthError):
        register(store, "alice", "password1")


def test_register_rejects_short_username(store):
    with pytest.raises(AuthError):
        register(store, "ab", "password1")


def test_register_rejects_short_password(store):
    with pytest.raises(AuthError):
        register(store, "alice", "123")


def test_login_and_authenticate(store):
    register(store, "alice", "password1")
    token = login(store, "alice", "password1")
    user = authenticate(store, token)
    assert user == {"username": "alice", "role": "admin"}


def test_login_wrong_password(store):
    register(store, "alice", "password1")
    with pytest.raises(AuthError):
        login(store, "alice", "wrongpass")


def test_disabled_user_cannot_authenticate(store):
    register(store, "alice", "password1")
    token = login(store, "alice", "password1")
    store.update_user("alice", is_active=0)
    assert authenticate(store, token) is None


def test_logout_invalidates_token(store):
    register(store, "alice", "password1")
    token = login(store, "alice", "password1")
    logout(store, token)
    assert authenticate(store, token) is None


def test_users_do_not_leak_password_hash(store):
    register(store, "alice", "password1")
    users = store.list_users()
    assert users[0]["username"] == "alice"
    assert "password_hash" not in users[0]
    assert "salt" not in users[0]