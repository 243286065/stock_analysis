"""预测准确性指标计算。

回测与「预测结果回顾」共用同一套口径，避免两处算法漂移。
"""

from __future__ import annotations

from statistics import mean

from .schemas import BacktestMetrics, Market


def compute_metrics(
    symbol: str,
    market: Market,
    samples: list[dict],
) -> BacktestMetrics:
    """由 (预测, 实际) 配对样本计算准确性指标。

    samples 每个元素为 dict，需包含：
        pred       : Prediction 对象
        high       : 实际最高价
        low        : 实际最低价
        close      : 实际收盘价
        prev_close : 前一日收盘价
    """
    n = len(samples)
    if n == 0:
        return BacktestMetrics(
            symbol=symbol,
            market=market,
            samples=0,
            high_coverage=0.0,
            low_coverage=0.0,
            high_mape=0.0,
            low_mape=0.0,
            direction_accuracy=0.0,
            brier_score=0.0,
            strategy_return=0.0,
            benchmark_return=0.0,
        )

    high_cov: list[bool] = []
    low_cov: list[bool] = []
    high_mape: list[float] = []
    low_mape: list[float] = []
    direction_hits: list[int] = []
    brier: list[float] = []
    strategy = 1.0
    benchmark = 1.0

    for item in samples:
        pred = item["pred"]
        actual_high = item["high"]
        actual_low = item["low"]

        # 覆盖口径：高点不超过预测上界、低点不低于预测下界，即为覆盖。
        # 这是「区间覆盖」而非「点估计落带」，与 coverage 参数（z 分位）语义一致。
        high_cov.append(actual_high <= pred.range.high.high)
        low_cov.append(actual_low >= pred.range.low.low)
        high_mape.append(abs(pred.range.high.point - actual_high) / actual_high)
        low_mape.append(abs(pred.range.low.point - actual_low) / actual_low)

        ret = item["close"] / item["prev_close"] - 1
        actual_up = 1 if ret > 0 else 0
        predicted_up = 1 if pred.up_probability > 0.5 else 0
        direction_hits.append(1 if actual_up == predicted_up else 0)
        brier.append((pred.up_probability - actual_up) ** 2)

        ratio = pred.position.ratio
        strategy *= 1 + ratio * ret
        benchmark *= 1 + ret

    return BacktestMetrics(
        symbol=symbol,
        market=market,
        samples=n,
        high_coverage=round(mean(high_cov), 4),
        low_coverage=round(mean(low_cov), 4),
        high_mape=round(mean(high_mape), 4),
        low_mape=round(mean(low_mape), 4),
        direction_accuracy=round(mean(direction_hits), 4),
        brier_score=round(mean(brier), 4),
        strategy_return=round(strategy - 1, 4),
        benchmark_return=round(benchmark - 1, 4),
    )