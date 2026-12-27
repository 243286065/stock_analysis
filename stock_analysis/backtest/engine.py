"""回测引擎。

只回测统计基线（确定性、可复现），因为 LLM 的训练语料可能包含历史行情，
直接回测会产生数据泄漏，结果不可信。
"""

from __future__ import annotations

from datetime import date, timedelta

from ..config import SymbolConfig
from ..metrics import compute_metrics
from ..schemas import BacktestMetrics, Stage
from ..service import PredictionService


class Backtester:
    def __init__(self, service: PredictionService):
        self._service = service

    def run(
        self,
        symbol_cfg: SymbolConfig,
        start: date,
        end: date,
        model_name: str = "stat-baseline",
        min_bars: int = 30,
    ) -> BacktestMetrics:
        provider = self._service.provider_for(symbol_cfg.market)
        calendar = provider.calendar

        buffer_start = start - timedelta(days=220)
        bars = provider.daily_bars(symbol_cfg.symbol, buffer_start, end).reset_index(drop=True)

        samples: list[dict] = []
        for target in calendar.trade_dates(start, end):
            prev = calendar.previous_trade_date(target)
            hist = bars[bars["date"] <= prev]
            if len(hist) < min_bars:
                continue
            target_row = bars[bars["date"] == target]
            if target_row.empty:
                continue

            prediction = self._service.compute_prediction(
                symbol_cfg,
                target,
                Stage.OVERNIGHT,
                hist.reset_index(drop=True),
                model_name=model_name,
            )

            actual = target_row.iloc[0]
            prev_close = float(hist["close"].iloc[-1])
            samples.append(
                {
                    "high": float(actual["high"]),
                    "low": float(actual["low"]),
                    "close": float(actual["close"]),
                    "prev_close": prev_close,
                    "pred": prediction,
                }
            )

        return compute_metrics(symbol_cfg.symbol, symbol_cfg.market, samples)