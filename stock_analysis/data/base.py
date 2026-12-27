"""行情数据源接口与工厂。

所有实现都返回统一列约定的 DataFrame：date, open, high, low, close, volume。
"""

from __future__ import annotations

import importlib.util
import time
from abc import ABC, abstractmethod
from datetime import date, timedelta

import pandas as pd

from ..config import DataConfig
from ..schemas import Market
from ..store import Store
from .calendar import WeekdayCalendar

BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume"]

# recent_bars 用日历天数反推起始日期时的放大系数，保证能凑够 count 根日 K 线
_CALENDAR_SPAN_FACTOR = 2.5
_CALENDAR_SPAN_PAD = 30


class DataError(RuntimeError):
    """数据源不可用，或返回的数据不符合约定。"""


def pick_column(df: pd.DataFrame, column: str, aliases: tuple[str, ...]) -> pd.Series:
    """从列名不稳定的数据源里取出一列。

    akshare 用中文列名且会随版本变化，yfinance 用英文，这里统一做别名匹配。
    """
    for alias in aliases:
        if alias in df.columns:
            return df[alias]
    raise DataError(f"行情数据缺少 {column} 列（尝试过 {aliases}），实际列：{list(df.columns)}")


def retry_call(
    fn,
    attempts: int = 3,
    base_delay: float = 1.0,
    backoff: float = 2.0,
):
    """带指数退避地调用 fn，直到成功或重试耗尽。

    全部失败时抛出最后一次异常。attempts=1 表示只尝试一次、不重试，
    适合限流类接口（重试反而会延长封禁）。
    """
    last_exc: Exception | None = None
    for attempt in range(max(1, attempts)):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - 数据源异常类型不确定，统一重试
            last_exc = exc
            if attempt >= attempts - 1:
                break
            time.sleep(base_delay * (backoff**attempt))
    assert last_exc is not None
    raise last_exc


class SourceHealth:
    """数据源健康度记忆。

    连续失败达到阈值后，把该源移出降级链一段时间（冷却期），
    避免每次请求都先撞一遍已经失效的源。冷却期过后自动恢复尝试资格。
    """

    def __init__(self, fail_threshold: int = 2, cooldown_seconds: float = 300.0):
        self._fail_threshold = fail_threshold
        self._cooldown_seconds = cooldown_seconds
        self._consecutive_failures: dict[str, int] = {}
        self._cooldown_until: dict[str, float] = {}

    def record_success(self, name: str) -> None:
        self._consecutive_failures.pop(name, None)
        self._cooldown_until.pop(name, None)

    def record_failure(self, name: str) -> None:
        self._consecutive_failures[name] = self._consecutive_failures.get(name, 0) + 1
        if self._consecutive_failures[name] >= self._fail_threshold:
            self._cooldown_until[name] = time.monotonic() + self._cooldown_seconds
            self._consecutive_failures.pop(name, None)

    def is_cooling_down(self, name: str) -> bool:
        until = self._cooldown_until.get(name)
        if until is None:
            return False
        if time.monotonic() >= until:
            self._cooldown_until.pop(name, None)
            return False
        return True

    def available(self, sources) -> list:
        healthy = [item for item in sources if not self.is_cooling_down(item[0])]
        return healthy or list(sources)


class MarketDataProvider(ABC):
    """行情数据源。实现只需关心各自市场的取数细节。"""

    def __init__(self, market: Market):
        self.market = market

    @abstractmethod
    def daily_bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """返回 [start, end] 闭区间内的日 K 线，按日期升序。"""

    @abstractmethod
    def pre_market_price(self, symbol: str) -> float | None:
        """返回盘前/集合竞价得到的最新价，拿不到时返回 None。"""

    @property
    @abstractmethod
    def calendar(self) -> WeekdayCalendar:
        """该市场的交易日历。"""

    def trade_dates(self, start: date, end: date) -> list[date]:
        return self.calendar.trade_dates(start, end)

    def recent_bars(self, symbol: str, as_of: date, count: int) -> pd.DataFrame:
        """取 as_of（含当天）及之前最近 count 根日 K 线。"""
        span = int(count * _CALENDAR_SPAN_FACTOR) + _CALENDAR_SPAN_PAD
        start = as_of - timedelta(days=span)
        bars = self.daily_bars(symbol, start, as_of)
        if bars.empty:
            raise DataError(f"{self.market} {symbol} 在 {start} ~ {as_of} 没有行情数据")
        return bars.tail(count).reset_index(drop=True)

    def latest_close(self, symbol: str, as_of: date) -> float:
        bars = self.recent_bars(symbol, as_of, count=1)
        return float(bars["close"].iloc[-1])


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def build_provider(
    market: Market,
    cfg: DataConfig,
    store: Store | None = None,
    on_fallback=None,
) -> MarketDataProvider:
    """按配置构造数据源。

    auto 模式下如果对应市场的依赖没装，会打一条提示并退回到 mock 数据源，
    保证流程在任何机器上都能跑通。
    """
    from .cn import CnProvider
    from .mock import MockProvider
    from .us import UsProvider

    if cfg.provider == "mock":
        return MockProvider(market)

    want_cn = (cfg.provider == "cn" and market is Market.CN) or (
        cfg.provider == "auto" and market is Market.CN
    )
    want_us = (cfg.provider == "us" and market is Market.US) or (
        cfg.provider == "auto" and market is Market.US
    )

    if want_cn:
        if _has_module("akshare"):
            return CnProvider(
                store=store,
                cache_hours=cfg.cache_hours,
                fail_threshold=cfg.source_fail_threshold,
                cooldown_seconds=cfg.source_cooldown_seconds,
            )
        if cfg.provider == "cn":
            raise DataError("provider=cn 需要安装 akshare：pip install akshare")

    if want_us:
        if _has_module("yfinance") or _has_module("akshare"):
            return UsProvider(
                store=store,
                cache_hours=cfg.cache_hours,
                fail_threshold=cfg.source_fail_threshold,
                cooldown_seconds=cfg.source_cooldown_seconds,
            )
        if cfg.provider == "us":
            raise DataError("provider=us 需要安装 yfinance 或 akshare")

    if on_fallback is not None:
        on_fallback(f"{market} 的数据源依赖缺失，已退回 mock 合成数据")
    return MockProvider(market)