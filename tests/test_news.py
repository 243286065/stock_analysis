"""新闻源测试：标题摘要、缓存、失败降级。全部离线。"""

from __future__ import annotations

from stock_analysis.data.news import NewsProvider
from stock_analysis.store import Store


def test_headlines_and_cache(monkeypatch, tmp_path):
    calls: list[str] = []

    def fake_fetch(symbol, limit):
        calls.append(symbol)
        return ["标题A（来源1）", "标题B（来源2）"]

    monkeypatch.setattr(NewsProvider, "_fetch", staticmethod(fake_fetch))

    provider = NewsProvider(store=Store(tmp_path / "n.db"))
    first = provider.headlines("600519")
    second = provider.headlines("600519")  # 命中缓存，不再调 _fetch

    assert first == ["标题A（来源1）", "标题B（来源2）"]
    assert second == first
    assert len(calls) == 1


def test_fetch_failure_returns_empty(monkeypatch):
    def fail(symbol, limit):
        raise RuntimeError("news down")

    monkeypatch.setattr(NewsProvider, "_fetch", staticmethod(fail))
    assert NewsProvider(store=None).headlines("600519") == []


def test_limit_is_applied(monkeypatch, tmp_path):
    monkeypatch.setattr(
        NewsProvider,
        "_fetch",
        staticmethod(lambda symbol, limit: ["a", "b", "c", "d", "e"]),
    )
    provider = NewsProvider(store=Store(tmp_path / "n.db"))
    assert len(provider.headlines("600519", limit=3)) == 3