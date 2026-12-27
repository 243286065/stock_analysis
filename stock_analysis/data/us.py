"""美股数据源（yfinance + akshare 新浪，多源降级）。

yfinance 没有可用的交易日历接口，日历退化成「排除周末」，
美国法定节假日会被当成交易日，表现为当天拉不到数据。
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from typing import Callable

import pandas as pd

from ..schemas import Market
from ..store import Store
from .base import DataError, MarketDataProvider, SourceHealth, pick_column, retry_call
from .calendar import WeekdayCalendar

_ALIASES = {
    "date": ("Date", "date"),
    "open": ("Open", "open"),
    "high": ("High", "high"),
    "low": ("Low", "low"),
    "close": ("Close", "close"),
    "volume": ("Volume", "volume"),
}


def _fetch_yf(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Yahoo Finance，接口稳定但易限流。end 是开区间，需多加一天。"""
    import yfinance as yf

    return yf.download(
        symbol,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        progress=False,
        auto_adjust=False,
        threads=False,
    )


def _fetch_us_sina(symbol: str, start: date, end: date) -> pd.DataFrame:
    """akshare 新浪美股，返回全部历史，这里按日期范围过滤。"""
    import akshare as ak

    raw = ak.stock_us_hist_sina(symbol=symbol)
    if raw is None or raw.empty:
        return raw
    date_col = "date" if "date" in raw.columns else raw.columns[0]
    raw = raw.copy()
    raw[date_col] = pd.to_datetime(raw[date_col]).dt.date
    return raw[(raw[date_col] >= start) & (raw[date_col] <= end)]


# 降级链：按稳定性排序，每个元素为 (源名, 取数函数, 重试次数)。
_SOURCES: list[tuple[str, Callable[[str, date, date], pd.DataFrame], int]] = [
    ("yf", _fetch_yf, 2),
    ("sina", _fetch_us_sina, 2),
]


class UsProvider(MarketDataProvider):
    def __init__(
        self,
        store: Store | None = None,
        cache_hours: int = 12,
        fail_threshold: int = 2,
        cooldown_seconds: float = 300.0,
    ):
        super().__init__(Market.US)
        self._store = store
        self._cache_hours = cache_hours
        self._health = SourceHealth(
            fail_threshold=fail_threshold,
            cooldown_seconds=cooldown_seconds,
        )

    @property
    def calendar(self) -> WeekdayCalendar:
        return WeekdayCalendar()

    def daily_bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        cache_key = f"bars:US:{symbol}:{start.isoformat()}:{end.isoformat()}"
        if self._store is not None:
            hit = self._store.bars_get(cache_key)
            if hit is not None:
                return hit

        errors: list[str] = []
        primary = _SOURCES[0][0]
        for name, fetch, attempts in self._health.available(_SOURCES):
            try:
                raw = retry_call(lambda: fetch(symbol, start, end), attempts=attempts)
            except Exception as exc:  # noqa: BLE001 - 数据源异常类型不确定
                self._health.record_failure(name)
                errors.append(f"{name}: {type(exc).__name__}")
                continue

            if raw is None or raw.empty:
                self._health.record_failure(name)
                errors.append(f"{name}: 空数据")
                continue

            try:
                df = self._to_bars(raw)
            except DataError as exc:
                self._health.record_failure(name)
                errors.append(f"{name}: {exc}")
                continue

            self._health.record_success(name)
            if name != primary:
                print(f"[数据源降级] {symbol} 使用备选源 {name}", file=sys.stderr)

            if self._store is not None:
                self._store.bars_set(cache_key, df, self._cache_hours)
            return df

        detail = "；".join(errors) if errors else "无可用数据源"
        raise DataError(
            f"美股 {symbol} 在 {start} ~ {end} 拉取失败（已尝试全部数据源）：{detail}"
        )

    @staticmethod
    def _to_bars(raw: pd.DataFrame) -> pd.DataFrame:
        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw.copy()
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
        return df.sort_values("date").reset_index(drop=True)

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
