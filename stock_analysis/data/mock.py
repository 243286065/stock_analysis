"""离线合成数据源。

用固定种子生成可复现的随机游走，让整条流程在没有网络时也能跑通。
合成数据不含任何真实市场信息，只能用来验证流程，不能用来评估策略效果。
"""

from __future__ import annotations

import zlib
from datetime import date

import numpy as np
import pandas as pd

from ..schemas import Market
from .base import BAR_COLUMNS, DataError, MarketDataProvider
from .calendar import WeekdayCalendar


def _seed_for(market: Market, symbol: str) -> int:
    return zlib.crc32(f"{market}:{symbol}".encode("utf-8"))


def _base_price(market: Market, symbol: str) -> float:
    return 20.0 + zlib.crc32(symbol.encode("utf-8")) % 480


class MockProvider(MarketDataProvider):
    def __init__(self, market: Market):
        super().__init__(market)

    @property
    def calendar(self) -> WeekdayCalendar:
        return WeekdayCalendar()

    def daily_bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        dates = self.calendar.trade_dates(start, end)
        if not dates:
            return pd.DataFrame(columns=BAR_COLUMNS)

        seed = _seed_for(self.market, symbol)
        base = _base_price(self.market, symbol)
        vol = 0.012 + (seed % 100) / 10_000
        drift = 0.0003 + (seed % 100) / 1_000_000
        anchor = date(2020, 1, 1).toordinal()

        rows = []
        for d in dates:
            # 每个交易日独立播种，保证同一日期在任何 start/end 下生成相同 K 线
            rng = np.random.default_rng(seed ^ d.toordinal())
            trend = 1 + drift * (d.toordinal() - anchor)
            close = base * trend * float(np.exp(rng.normal(0, vol)))
            open_ = close * float(np.exp(rng.normal(0, vol * 0.4)))
            spread = abs(rng.normal(0, vol * 0.5))
            high = max(open_, close) * (1 + spread)
            low = min(open_, close) * (1 - spread)
            rows.append(
                {
                    "date": d,
                    "open": round(open_, 2),
                    "high": round(high, 2),
                    "low": round(low, 2),
                    "close": round(close, 2),
                    "volume": float(rng.integers(500_000, 5_000_000)),
                }
            )
        return pd.DataFrame(rows)

    def pre_market_price(self, symbol: str) -> float | None:
        today = date.today()
        try:
            bars = self.recent_bars(symbol, today, count=1)
        except DataError:
            return None
        if bars.empty:
            return None
        rng = np.random.default_rng(_seed_for(self.market, symbol) ^ today.toordinal())
        last_close = float(bars["close"].iloc[-1])
        return round(last_close * float(1 + rng.normal(0, 0.008)), 2)