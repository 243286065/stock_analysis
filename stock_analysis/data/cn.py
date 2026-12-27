"""A 股数据源（akshare）。

akshare 的列名是中文且会随版本变动，这里做了别名匹配。
真实交易日表会缓存到数据库，避免每天重复拉取。
"""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta
from typing import Callable

import pandas as pd

from ..schemas import Market
from ..store import Store
from .base import DataError, MarketDataProvider, pick_column, retry_call
from .calendar import TradeDateCalendar, WeekdayCalendar

_ALIASES = {
    "date": ("日期", "trade_date", "date"),
    "open": ("开盘", "开盘价", "open"),
    "high": ("最高", "最高价", "high"),
    "low": ("最低", "最低价", "low"),
    "close": ("收盘", "收盘价", "close"),
    "volume": ("成交量", "volume"),
}

_TRADE_DATE_CACHE_KEY = "calendar:CN:trade_dates"
_TRADE_DATE_TTL_DAYS = 7


def _sina_symbol(symbol: str) -> str:
    """把 6 位 A 股代码转成新浪接口需要的带前缀代码。

    规则：6/9 开头为沪市（sh），0/2/3 开头为深市（sz），4/8 开头为北交所（bj）。
    """
    code = symbol.strip()
    if code.startswith(("6", "9")):
        return f"sh{code}"
    if code.startswith(("0", "2", "3")):
        return f"sz{code}"
    if code.startswith(("4", "8")):
        return f"bj{code}"
    return code


def _fetch_tx(symbol: str, start: date, end: date) -> pd.DataFrame:
    """腾讯数据源，接口稳定、列名为英文。"""
    import os

    import akshare as ak

    os.environ.setdefault("TQDM_DISABLE", "1")
    return ak.stock_zh_a_hist_tx(
        symbol=_sina_symbol(symbol),
        start_date=start.strftime("%Y%m%d"),
        end_date=end.strftime("%Y%m%d"),
        adjust="",
    )


def _fetch_sina(symbol: str, start: date, end: date) -> pd.DataFrame:
    """新浪数据源，内部还会请求股本接口，相对脆弱。"""
    import akshare as ak

    return ak.stock_zh_a_hist_sina(
        symbol=_sina_symbol(symbol),
        start_date=start.strftime("%Y%m%d"),
        end_date=end.strftime("%Y%m%d"),
        adjust="",
    )


def _fetch_em(symbol: str, start: date, end: date) -> pd.DataFrame:
    """东方财富数据源，数据质量高但 push2 接口易限流。"""
    import akshare as ak

    return ak.stock_zh_a_hist_em(
        symbol=symbol,
        period="daily",
        start_date=start.strftime("%Y%m%d"),
        end_date=end.strftime("%Y%m%d"),
        adjust="",
    )


# 降级链：按稳定性排序，每个元素为 (源名, 取数函数, 重试次数)。
# 限流类接口（东方财富）重试次数设为 1，避免重试延长封禁。
_SOURCES: list[tuple[str, Callable[[str, date, date], pd.DataFrame], int]] = [
    ("tx", _fetch_tx, 2),
    ("sina", _fetch_sina, 3),
    ("em", _fetch_em, 1),
]

# 健康度：连续失败达到阈值后进入冷却，冷却期内不再参与降级尝试。
_SOURCE_FAIL_THRESHOLD = 2
_SOURCE_COOLDOWN_SECONDS = 300.0


class _SourceHealth:
    """数据源健康度记忆。

    连续失败达到阈值后，把该源移出降级链一段时间（冷却期），
    避免每次请求都先撞一遍已经失效的源。冷却期过后自动恢复尝试资格。
    """

    def __init__(
        self,
        fail_threshold: int = _SOURCE_FAIL_THRESHOLD,
        cooldown_seconds: float = _SOURCE_COOLDOWN_SECONDS,
    ):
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
        """返回当前可尝试的源。

        若全部源都处于冷却，则忽略冷却兜底返回全部，避免完全拿不到数据。
        """
        healthy = [item for item in sources if not self.is_cooling_down(item[0])]
        return healthy or list(sources)


class CnProvider(MarketDataProvider):
    def __init__(
        self,
        store: Store | None = None,
        cache_hours: int = 12,
        fail_threshold: int = _SOURCE_FAIL_THRESHOLD,
        cooldown_seconds: float = _SOURCE_COOLDOWN_SECONDS,
    ):
        super().__init__(Market.CN)
        self._store = store
        self._cache_hours = cache_hours
        self._calendar: WeekdayCalendar | None = None
        self._health = _SourceHealth(
            fail_threshold=fail_threshold,
            cooldown_seconds=cooldown_seconds,
        )

    @property
    def calendar(self) -> WeekdayCalendar:
        if self._calendar is None:
            trade_dates = self._load_trade_dates()
            self._calendar = (
                TradeDateCalendar(trade_dates) if trade_dates else WeekdayCalendar()
            )
        return self._calendar

    def _load_trade_dates(self) -> set[date]:
        """拉取权威交易日表，缓存 7 天。失败时返回空集合，退化成排除周末。"""
        cached = self._store.meta_get(_TRADE_DATE_CACHE_KEY) if self._store else None
        if cached:
            fetched_at = datetime.fromisoformat(cached["fetched_at"])
            if datetime.now().astimezone() - fetched_at < timedelta(
                days=_TRADE_DATE_TTL_DAYS
            ):
                return {date.fromisoformat(item) for item in cached["dates"]}

        try:
            import akshare as ak

            raw = ak.calendar_trade_date_hist_sina()
        except Exception:
            return set()

        try:
            dates = sorted({d.isoformat() for d in pd.to_datetime(raw["trade_date"]).dt.date})
        except (KeyError, TypeError, ValueError):
            return set()

        if self._store and dates:
            self._store.meta_set(
                _TRADE_DATE_CACHE_KEY,
                {"fetched_at": datetime.now().astimezone().isoformat(), "dates": dates},
            )
        return {date.fromisoformat(item) for item in dates}

    def daily_bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        cache_key = f"bars:CN:{symbol}:{start.isoformat()}:{end.isoformat()}"
        if self._store is not None:
            hit = self._store.bars_get(cache_key)
            if hit is not None:
                return hit

        errors: list[str] = []
        primary = _SOURCES[0][0]
        for name, fetch, attempts in self._health.available(_SOURCES):
            try:
                raw = retry_call(lambda: fetch(symbol, start, end), attempts=attempts)
            except Exception as exc:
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
                import sys

                print(f"[数据源降级] {symbol} 使用备选源 {name}", file=sys.stderr)

            if self._store is not None:
                self._store.bars_set(cache_key, df, self._cache_hours)
            return df

        detail = "；".join(errors) if errors else "无可用数据源"
        raise DataError(
            f"A 股 {symbol} 在 {start} ~ {end} 拉取失败（已尝试全部数据源）：{detail}"
        )

    @staticmethod
    def _to_bars(raw: pd.DataFrame) -> pd.DataFrame:
        """把任意数据源的原始返回解析成统一列约定的 DataFrame。"""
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
        """取集合竞价后的最新价。9:25 产生开盘价，9:26 即可拿到。"""
        try:
            import akshare as ak

            raw = ak.stock_bid_ask_em(symbol=symbol)
        except Exception:
            return None
        if raw is None or raw.empty:
            return None

        try:
            lookup = dict(zip(raw.iloc[:, 0], raw.iloc[:, 1]))
        except (IndexError, TypeError):
            return None

        for key in ("最新", "最新价", "今开", "开盘"):
            value = lookup.get(key)
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if number > 0:
                return number
        return None