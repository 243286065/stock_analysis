"""数据源重试与自动降级的测试。

全部离线，用 monkeypatch 替换数据源取数函数，不触碰网络。
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from stock_analysis.data.base import retry_call


def _make_bars(symbol: str, start: date, end: date) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-12-25"],
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "volume": [100.0],
        }
    )


def _fail(*args, **kwargs):
    raise RuntimeError("data source down")


def test_retry_call_succeeds_after_retries():
    calls: list[int] = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ValueError("transient")
        return "ok"

    assert retry_call(flaky, attempts=3, base_delay=0) == "ok"
    assert len(calls) == 3


def test_retry_call_gives_up_and_raises():
    calls: list[int] = []

    def always_fail():
        calls.append(1)
        raise ValueError("boom")

    with pytest.raises(ValueError):
        retry_call(always_fail, attempts=2, base_delay=0)
    assert len(calls) == 2


def test_cn_provider_falls_back_to_next_source(monkeypatch):
    from stock_analysis.data import cn as cn_mod

    # 第一个源失败，第二个源成功，验证降级
    monkeypatch.setattr(
        cn_mod,
        "_SOURCES",
        [
            ("tx", _fail, 1),
            ("sina", _make_bars, 1),
        ],
    )
    provider = cn_mod.CnProvider(store=None)
    df = provider.daily_bars("600519", date(2026, 12, 1), date(2026, 12, 25))
    assert len(df) == 1
    assert df["close"].iloc[0] == 1.5


def test_cn_provider_raises_when_all_sources_fail(monkeypatch):
    from stock_analysis.data import cn as cn_mod
    from stock_analysis.data.base import DataError

    monkeypatch.setattr(
        cn_mod,
        "_SOURCES",
        [
            ("tx", _fail, 1),
            ("sina", _fail, 1),
            ("em", _fail, 1),
        ],
    )
    provider = cn_mod.CnProvider(store=None)
    with pytest.raises(DataError):
        provider.daily_bars("600519", date(2026, 12, 1), date(2026, 12, 25))


def _make_health(fail_threshold=2, cooldown_seconds=60.0):
    from stock_analysis.data.base import SourceHealth

    return SourceHealth(fail_threshold=fail_threshold, cooldown_seconds=cooldown_seconds)


def test_health_enters_cooldown_after_threshold():
    health = _make_health(fail_threshold=2)
    assert not health.is_cooling_down("tx")
    health.record_failure("tx")
    assert not health.is_cooling_down("tx")  # 1 次未达阈值
    health.record_failure("tx")
    assert health.is_cooling_down("tx")  # 2 次进入冷却


def test_health_success_resets_counter():
    health = _make_health(fail_threshold=2)
    health.record_failure("tx")
    health.record_success("tx")
    health.record_failure("tx")
    assert not health.is_cooling_down("tx")  # 中间成功，计数被重置


def test_health_available_filters_cooling_source():
    health = _make_health(fail_threshold=1)
    sources = [("tx", None, 1), ("sina", None, 1), ("em", None, 1)]
    health.record_failure("tx")  # 阈值 1，立即冷却
    assert [s[0] for s in health.available(sources)] == ["sina", "em"]


def test_health_falls_back_when_all_cooling():
    health = _make_health(fail_threshold=1)
    sources = [("tx", None, 1), ("sina", None, 1)]
    health.record_failure("tx")
    health.record_failure("sina")
    assert len(health.available(sources)) == 2  # 全部冷却时兜底返回全部


def test_health_cooldown_expires():
    import time

    health = _make_health(fail_threshold=1, cooldown_seconds=0.05)
    health.record_failure("tx")
    assert health.is_cooling_down("tx")
    time.sleep(0.2)
    assert not health.is_cooling_down("tx")


def test_us_provider_falls_back_to_next_source(monkeypatch):
    from stock_analysis.data import us as us_mod

    monkeypatch.setattr(
        us_mod,
        "_SOURCES",
        [
            ("yf", _fail, 1),
            ("sina", _make_bars, 1),
        ],
    )
    provider = us_mod.UsProvider(store=None)
    df = provider.daily_bars("AAPL", date(2026, 12, 1), date(2026, 12, 25))
    assert len(df) == 1
    assert df["close"].iloc[0] == 1.5


def test_us_provider_raises_when_all_sources_fail(monkeypatch):
    from stock_analysis.data import us as us_mod
    from stock_analysis.data.base import DataError

    monkeypatch.setattr(
        us_mod,
        "_SOURCES",
        [
            ("yf", _fail, 1),
            ("sina", _fail, 1),
        ],
    )
    provider = us_mod.UsProvider(store=None)
    with pytest.raises(DataError):
        provider.daily_bars("AAPL", date(2026, 12, 1), date(2026, 12, 25))