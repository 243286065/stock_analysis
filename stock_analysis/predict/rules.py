"""涨跌停等交易规则。

A 股：主板 ±10%，创业板/科创板 ±20%，北交所 ±30%，ST ±5%。
美股没有涨跌停，返回 None 表示不做约束。
"""

from __future__ import annotations

from ..schemas import Market

_MAIN_BOARD = 0.10
_GEM_AND_STAR = 0.20
_BSE = 0.30
_ST = 0.05

_GEM_PREFIXES = ("300", "301")
_STAR_PREFIXES = ("688", "689")
_BSE_PREFIXES = ("43", "83", "87", "92")


def price_limit_ratio(market: Market, symbol: str, is_st: bool = False) -> float | None:
    """返回该标的的日内涨跌幅限制比例，无限制时返回 None。"""
    if market is not Market.CN:
        return None
    if is_st:
        return _ST
    code = symbol.strip()
    if code.startswith(_GEM_PREFIXES) or code.startswith(_STAR_PREFIXES):
        return _GEM_AND_STAR
    if code.startswith(_BSE_PREFIXES):
        return _BSE
    return _MAIN_BOARD


def clamp_to_limit(point: float, reference: float, limit: float | None) -> float:
    """把价格点估计限制在涨跌停允许的范围内。"""
    if limit is None or reference <= 0:
        return point
    return min(max(point, reference * (1 - limit)), reference * (1 + limit))