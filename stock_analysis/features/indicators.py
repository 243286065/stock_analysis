"""技术指标与波动率。

全部是确定性的纯函数，输入统一列约定的 DataFrame，输出单个浮点数。
样本不足时退回保守估计，不抛异常，保证流程不中断。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# 日波动率的兜底值，样本太少时用 2%
_FALLBACK_DAILY_VOL = 0.02
_TRADING_DAYS_PER_YEAR = 252


def log_returns(df: pd.DataFrame) -> pd.Series:
    return np.log(df["close"] / df["close"].shift(1)).dropna()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> float:
    """平均真实波幅。样本不足时返回收盘价的 2% 作为兜底。"""
    last_close = float(df["close"].iloc[-1])
    if len(df) < 2:
        return last_close * _FALLBACK_DAILY_VOL
    tr = true_range(df).iloc[-period:]
    return float(tr.mean())


def atr_ratio(df: pd.DataFrame, period: int = 14) -> float:
    """ATR 占收盘价的比例，用于跨标的比较波动幅度。"""
    last_close = float(df["close"].iloc[-1])
    if last_close <= 0:
        return _FALLBACK_DAILY_VOL
    return atr(df, period) / last_close


def realized_volatility(df: pd.DataFrame, period: int = 20) -> float:
    """收盘价对数收益率的标准差，即日波动率。"""
    returns = log_returns(df)
    if len(returns) < 2:
        return _FALLBACK_DAILY_VOL
    return float(returns.iloc[-period:].std(ddof=1))


def parkinson_volatility(df: pd.DataFrame, period: int = 20) -> float:
    """用最高最低价估计的日内波动率，比收盘价法对盘中波动更敏感。"""
    window = df.iloc[-period:]
    if len(window) < 2:
        return _FALLBACK_DAILY_VOL
    ratio = np.log(window["high"] / window["low"]).replace([np.inf, -np.inf], np.nan).dropna()
    if ratio.empty:
        return _FALLBACK_DAILY_VOL
    variance = float((ratio**2).mean()) / (4 * math.log(2))
    return math.sqrt(max(variance, 0.0))


def blended_volatility(df: pd.DataFrame, period: int = 20) -> float:
    """取 Parkinson 与收盘价法的较大值。

    Parkinson 只用到最高最低价，遇到跳空或长上下影线会低估隔夜风险，
    所以两者取大者作为保守估计。
    """
    return max(parkinson_volatility(df, period), realized_volatility(df, period))


def momentum(df: pd.DataFrame, window: int = 5) -> float:
    """window 日的对数收益率，作为短期趋势的代理。"""
    if len(df) <= window:
        return 0.0
    return float(math.log(df["close"].iloc[-1] / df["close"].iloc[-1 - window]))


def overnight_gap(df: pd.DataFrame) -> float:
    """最近一根 K 线的隔夜跳空幅度。"""
    if len(df) < 2:
        return 0.0
    prev_close = float(df["close"].iloc[-2])
    if prev_close <= 0:
        return 0.0
    return float(df["open"].iloc[-1] / prev_close - 1)


def annualized_volatility(df: pd.DataFrame, period: int = 20) -> float:
    return blended_volatility(df, period) * math.sqrt(_TRADING_DAYS_PER_YEAR)