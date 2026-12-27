"""美股数据源（yfinance）。

yfinance 没有可用的交易日历接口，日历退化成「排除周末」，
美国法定节假日会被当成交易日，表现为当天拉不到数据。
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from ..schemas import Market
from ..store import Store
from .base import DataError, MarketDataProvider, pick_column, retry_call
from .calendar import WeekdayCalendar

_ALIASES = {
    "date": ("Date", "date"),
    "open": ("Open", "open"),
    "high": ("High", "high"),
    "low": ("Low", "low"),
    "close": ("Close", "close"),
    "volume": ("Volume", "volume"),
}


class UsProvider(MarketDataProvider):
    def __init__(self, store: Store | None = None, cache_hours: int = 12):
        super().__init__(Market.US)
        self._store = store
        self._cache_hours = cache_hours

    @property
    def calendar(self) -> WeekdayCalendar:
        return WeekdayCalendar()

    def daily_bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        cache_key = f"bars:US:{symbol}:{start.isoformat()}:{end.isoformat()}"
        if self._store is not None:
            hit = self._store.bars_get(cache_key)
            if hit is not None:
                return hit

        try:
            import yfinance as yf

            # yfinance 的 end 是开区间，需要多加一天
            def _download():
                return yf.download(
                    symbol,
                    start=start.isoformat(),
                    end=(end + timedelta(days=1)).isoformat(),
                    progress=False,
                    auto_adjust=False,
                    threads=False,
                )

            raw = retry_call(_download, attempts=3, base_delay=1.0)
        except Exception as exc:
            raise DataError(f"拉取美股 {symbol} 失败：{exc}") from exc

        if raw is None or raw.empty:
            raise DataError(f"美股 {symbol} 在 {start} ~ {end} 没有行情数据")

        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.reset_index()

        df = pd.DataFrame(
            {
                "date": pd.to_datetime(pick_column(raw, "date", _ALIASES["date"])).dt.date,
                "open": pick_column(raw, "open", _ALIASES["open"]).astype(float).to_numpy(),
                "high": pick_column(raw, "high", _ALIASES["high"]).astype(float).to_numpy(),
                "low": pick_column(raw, "low", _ALIASES["low"]).astype(float).to_numpy(),
                "close": pick_column(raw, "close", _ALIASES["close"]).astype(float).to_numpy(),
                "volume": pick_column(raw, "volume", _ALIASES["volume"]).astype(float).to_numpy(),
            }
        )
        df = df.sort_values("date").reset_index(drop=True)

        if self._store is not None:
            self._store.bars_set(cache_key, df, self._cache_hours)
        return df

    def pre_market_price(self, symbol: str) -> float | None:
        """美股没有集合竞价，取盘前最新成交价作为校准依据。"""
        try:
            import yfinance as yf

            fast_info = yf.Ticker(symbol).fast_info
        except Exception:
            return None

        for key in ("lastPrice", "preMarketPrice", "regularMarketPrice"):
            try:
                value = fast_info[key]
            except (KeyError, IndexError, TypeError):
                continue
            if value:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
        return None