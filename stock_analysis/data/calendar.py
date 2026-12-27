"""交易日历。

A 股可以通过 akshare 拿到真实节假日表；美股没有稳定的免费日历接口，
骨架阶段用「排除周末」兜底，美国法定节假日会被误判为交易日，
表现为当天拉不到行情，调用方需要容忍空结果。
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Iterable


class WeekdayCalendar:
    """排除周末和已知节假日的日历。"""

    def __init__(self, holidays: Iterable[date] = ()):
        self._holidays = set(holidays)

    def is_trade_date(self, day: date) -> bool:
        return day.weekday() < 5 and day not in self._holidays

    def trade_dates(self, start: date, end: date) -> list[date]:
        if end < start:
            return []
        out: list[date] = []
        cursor = start
        while cursor <= end:
            if self.is_trade_date(cursor):
                out.append(cursor)
            cursor += timedelta(days=1)
        return out

    def next_trade_date(self, day: date) -> date:
        """返回 day 之后的第一个交易日（不含 day 本身）。"""
        cursor = day + timedelta(days=1)
        while not self.is_trade_date(cursor):
            cursor += timedelta(days=1)
        return cursor

    def previous_trade_date(self, day: date) -> date:
        """返回 day 之前（不含 day）的最后一个交易日。"""
        cursor = day - timedelta(days=1)
        while not self.is_trade_date(cursor):
            cursor -= timedelta(days=1)
        return cursor


class TradeDateCalendar(WeekdayCalendar):
    """以真实交易日集合为准的日历。

    能拿到权威交易日表时优先用它，这样节假日不会被误判成交易日。
    """

    def __init__(self, trade_dates: Iterable[date]):
        super().__init__()
        self._dates = set(trade_dates)

    def is_trade_date(self, day: date) -> bool:
        return day in self._dates

    def trade_dates(self, start: date, end: date) -> list[date]:
        return sorted(d for d in self._dates if start <= d <= end)

    def next_trade_date(self, day: date) -> date:
        later = [d for d in self._dates if d > day]
        return min(later) if later else day + timedelta(days=1)

    def previous_trade_date(self, day: date) -> date:
        earlier = [d for d in self._dates if d < day]
        return max(earlier) if earlier else day - timedelta(days=1)