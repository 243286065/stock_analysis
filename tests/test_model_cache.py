"""模型自定义配置与缓存的测试。

覆盖 config_hash 的稳定性与敏感性、实例缓存复用、推理缓存读写与过期，
以及 LLM 缓存键对配置变化的敏感性。全部离线。
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from stock_analysis.config import RemoteModelConfig, StatModelConfig, compute_config_hash
from stock_analysis.models.base import ModelContext
from stock_analysis.models.llm import LLMProvider
from stock_analysis.models.registry import ModelRegistry
from stock_analysis.schemas import Market, Stage


def _make_bars() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 25)],
            "open": [100.0, 101.0, 102.0],
            "high": [102.0, 103.0, 104.0],
            "low": [99.0, 100.0, 101.0],
            "close": [101.0, 102.0, 103.0],
            "volume": [1000.0, 1000.0, 1000.0],
        }
    )


def _make_ctx(bars: pd.DataFrame | None = None) -> ModelContext:
    bars = bars if bars is not None else _make_bars()
    return ModelContext(
        symbol="600519",
        market=Market.CN,
        target_date=date(2026, 12, 28),
        stage=Stage.OVERNIGHT,
        as_of=date(2026, 12, 25),
        bars=bars,
        reference_price=103.0,
        volatility=0.02,
        stat_high_point=105.0,
        stat_low_point=101.0,
        stat_up_probability=0.6,
    )


def test_config_hash_stable_for_identical_config():
    a = StatModelConfig(name="m", momentum_window=5)
    b = StatModelConfig(name="m", momentum_window=5)
    assert compute_config_hash(a) == compute_config_hash(b)


def test_config_hash_changes_when_param_changes():
    a = StatModelConfig(name="m", momentum_window=5)
    b = StatModelConfig(name="m", momentum_window=10)
    assert compute_config_hash(a) != compute_config_hash(b)


def test_remote_config_hash_changes_with_model_name():
    a = RemoteModelConfig(provider="openai", name="m", model="gpt-4o")
    b = RemoteModelConfig(provider="openai", name="m", model="gpt-4o-mini")
    assert compute_config_hash(a) != compute_config_hash(b)


def test_registry_reuses_instance():
    registry = ModelRegistry([StatModelConfig(name="s1")])
    assert registry.get("s1") is registry.get("s1")


def test_registry_distinct_entries_have_distinct_hash():
    registry = ModelRegistry(
        [
            StatModelConfig(name="s1"),
            StatModelConfig(name="s2", momentum_window=9),
        ]
    )
    assert registry.config_hash("s1") != registry.config_hash("s2")


def test_store_cache_roundtrip_and_expiry(tmp_path):
    from stock_analysis.store import Store

    store = Store(tmp_path / "cache.db")
    store.cache_set("k1", {"a": 1}, "hash1", ttl_hours=1)
    assert store.cache_get("k1") == {"a": 1}

    # 负 TTL 保证立即过期
    store.cache_set("k2", {"b": 2}, "hash2", ttl_hours=-1)
    assert store.cache_get("k2") is None

    stats = store.cache_stats()
    assert stats["model_cache"]["total"] >= 1
    assert stats["predictions"] == 0


def test_store_cache_clear(tmp_path):
    from stock_analysis.store import Store

    store = Store(tmp_path / "cache.db")
    store.cache_set("k1", {"a": 1}, "h", ttl_hours=1)
    removed = store.cache_clear()
    assert removed == 1
    assert store.cache_get("k1") is None


def test_llm_cache_key_stable_for_same_input():
    cfg = RemoteModelConfig(provider="openai", name="m", model="gpt-4o")
    provider = LLMProvider(cfg, compute_config_hash(cfg), store=None)
    assert provider._cache_key(_make_ctx()) == provider._cache_key(_make_ctx())


def test_llm_cache_key_sensitive_to_config_hash():
    cfg = RemoteModelConfig(provider="openai", name="m", model="gpt-4o")
    p1 = LLMProvider(cfg, "hash-aaa", store=None)
    p2 = LLMProvider(cfg, "hash-bbb", store=None)
    assert p1._cache_key(_make_ctx()) != p2._cache_key(_make_ctx())


def test_llm_cache_key_sensitive_to_data():
    cfg = RemoteModelConfig(provider="openai", name="m", model="gpt-4o")
    provider = LLMProvider(cfg, compute_config_hash(cfg), store=None)
    key_a = provider._cache_key(_make_ctx())
    bars_b = _make_bars()
    bars_b.loc[2, "close"] = 999.0  # 改变最后一根 K 线的收盘价
    key_b = provider._cache_key(_make_ctx(bars_b))
    assert key_a != key_b