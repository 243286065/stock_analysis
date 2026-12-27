"""个股新闻源（东方财富）。

新闻只喂给 LLM 做方向判断，因此只取标题摘要（不取全文），
控制输入 token；网络失败时返回空列表，不阻断预测流程。
"""

from __future__ import annotations

from datetime import datetime, timedelta

from ..store import Store


class NewsProvider:
    def __init__(self, store: Store | None = None, cache_hours: int = 6):
        self._store = store
        self._cache_hours = cache_hours

    def headlines(self, symbol: str, limit: int = 5) -> list[str]:
        """返回个股新闻标题摘要（含来源），失败返回空列表。"""
        cache_key = f"news:{symbol}"
        if self._store is not None:
            cached = self._store.meta_get(cache_key)
            if cached:
                fetched_at = datetime.fromisoformat(cached["fetched_at"])
                if datetime.now().astimezone() - fetched_at < timedelta(
                    hours=self._cache_hours
                ):
                    return cached["headlines"][:limit]

        try:
            headlines = self._fetch(symbol, limit)
        except Exception:  # noqa: BLE001 - 新闻是可选增强，失败静默降级
            headlines = []

        if headlines and self._store is not None:
            self._store.meta_set(
                cache_key,
                {
                    "fetched_at": datetime.now().astimezone().isoformat(),
                    "headlines": headlines,
                },
            )
        return headlines[:limit]

    @staticmethod
    def _fetch(symbol: str, limit: int) -> list[str]:
        try:
            import akshare as ak

            df = ak.stock_news_em(symbol=symbol)
        except Exception:  # noqa: BLE001 - 新闻是可选增强，失败静默降级
            return []
        if df is None or df.empty:
            return []

        result: list[str] = []
        for _, row in df.head(limit).iterrows():
            title = str(row.get("新闻标题", "")).strip()
            if not title:
                continue
            source = str(row.get("文章来源", "")).strip()
            result.append(f"{title}（{source}）" if source else title)
        return result
