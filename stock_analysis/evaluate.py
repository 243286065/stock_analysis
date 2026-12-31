"""预测准确性回顾。

把历史落库的预测与目标日实际高低点配对，回填实际值并统计准确率，
用与回测完全相同的指标口径（见 metrics.compute_metrics）。
"""

from __future__ import annotations

from .metrics import compute_metrics
from .schemas import Market, Prediction, Stage
from .service import PredictionService

# 同一天可能有多条不同阶段的预测，评估时只保留阶段最晚的一条，
# 否则超额收益会被重复复利。数值越大代表越靠后、越权威。
STAGE_RANK = {Stage.OVERNIGHT: 1, Stage.REFRESH: 2, Stage.CALIBRATED: 3}


class Evaluator:
    def __init__(self, service: PredictionService):
        self._service = service

    def backfill(
        self,
        symbol: str | None = None,
        market: Market | None = None,
        limit: int = 2000,
    ) -> dict:
        """对已落库但尚未回填的预测，拉取目标日实际高低点并入库。

        返回 {filled, skipped, pending}：
        filled 本次回填数，skipped 已回填跳过数，pending 目标日尚无数据数。
        """
        predictions = self._service.store.list_predictions(limit=limit)
        existing = {
            (row["symbol"], row["target_date"])
            for row in self._service.store.list_actuals()
        }
        filled = 0
        skipped = 0
        pending = 0
        for pred in predictions:
            if symbol and pred.symbol != symbol:
                continue
            if market and pred.market != market:
                continue
            if (pred.symbol, pred.target_date.isoformat()) in existing:
                skipped += 1
                continue
            actual = self._fetch_actual(pred)
            if actual is None:
                pending += 1
                continue
            self._service.store.save_actual(
                pred.symbol,
                str(pred.market),
                pred.target_date.isoformat(),
                actual["high"],
                actual["low"],
                actual["close"],
                actual["prev_close"],
            )
            filled += 1
            existing.add((pred.symbol, pred.target_date.isoformat()))
        return {"filled": filled, "skipped": skipped, "pending": pending}

    def _fetch_actual(self, pred: Prediction) -> dict | None:
        """拉取目标日的实际高低收盘价，以及前一交易日收盘价。"""
        provider = self._service.provider_for(pred.market)
        calendar = provider.calendar
        prev = calendar.previous_trade_date(pred.target_date)
        bars = provider.daily_bars(pred.symbol, prev, pred.target_date)
        if bars is None or bars.empty:
            return None
        target_row = bars[bars["date"] == pred.target_date]
        if target_row.empty:
            return None
        row = target_row.iloc[0]
        prev_rows = bars[bars["date"] <= prev]
        prev_close = (
            float(prev_rows["close"].iloc[-1])
            if not prev_rows.empty
            else float(row["open"])
        )
        return {
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "prev_close": prev_close,
        }

    def accuracy(
        self,
        symbol: str | None = None,
        market: Market | None = None,
        limit: int = 2000,
    ) -> dict:
        """统计已回填预测的准确率。

        同一 (股票, 目标日) 可能落有多条不同阶段的预测，只取阶段最晚的那条参与
        统计，避免超额收益被重复复利。

        返回 {summary, details}：summary 按股票分组给出整体指标，
        details 是逐条预测的命中情况。
        """
        predictions = self._service.store.list_predictions(limit=limit)
        actuals = {
            (row["symbol"], row["target_date"]): row
            for row in self._service.store.list_actuals()
        }

        # 同一 (股票, 目标日) 只保留阶段最晚的一条
        chosen: dict[tuple[str, str], Prediction] = {}
        for pred in predictions:
            if symbol and pred.symbol != symbol:
                continue
            if market and pred.market != market:
                continue
            if (pred.symbol, pred.target_date.isoformat()) not in actuals:
                continue
            key = (pred.symbol, pred.target_date.isoformat())
            current = chosen.get(key)
            if current is None or STAGE_RANK.get(pred.stage, 0) >= STAGE_RANK.get(current.stage, 0):
                chosen[key] = pred

        by_symbol: dict[str, list[dict]] = {}
        details: list[dict] = []
        for (sym, target_date), pred in chosen.items():
            actual = actuals[(sym, target_date)]
            by_symbol.setdefault(sym, []).append(
                {
                    "pred": pred,
                    "high": actual["high"],
                    "low": actual["low"],
                    "close": actual["close"],
                    "prev_close": actual["prev_close"],
                }
            )
            details.append(self._detail(pred, actual))

        summary = []
        for sym, samples in by_symbol.items():
            mkt = samples[0]["pred"].market
            metrics = compute_metrics(sym, mkt, samples)
            summary.append(
                {
                    "symbol": sym,
                    "market": str(mkt),
                    "metrics": metrics.model_dump(mode="json"),
                }
            )
        details.sort(key=lambda item: item["target_date"], reverse=True)
        return {"summary": summary, "details": details}

    @staticmethod
    def _detail(pred: Prediction, actual: dict) -> dict:
        high_hit = actual["high"] <= pred.range.high.high
        low_hit = actual["low"] >= pred.range.low.low
        ret = actual["close"] / actual["prev_close"] - 1 if actual["prev_close"] else 0.0
        actual_up = 1 if ret > 0 else 0
        predicted_up = 1 if pred.up_probability > 0.5 else 0
        return {
            "symbol": pred.symbol,
            "market": str(pred.market),
            "target_date": pred.target_date.isoformat(),
            "stage": str(pred.stage),
            "predicted_high": pred.range.high.point,
            "predicted_low": pred.range.low.point,
            "actual_high": actual["high"],
            "actual_low": actual["low"],
            "high_hit": high_hit,
            "low_hit": low_hit,
            "up_probability": pred.up_probability,
            "actual_direction": actual_up,
            "direction_correct": actual_up == predicted_up,
        }