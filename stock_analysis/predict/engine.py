"""统计基线与预测组装。

核心原则：**价格区间只由确定性统计量给出**。模型（尤其是 LLM）只能输出
方向概率和对点估计的相对修正，且修正幅度被 max_adjust 截断。
这样无论换哪个模型，产出都可以用同一套回测指标检验。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from statistics import NormalDist

import pandas as pd

from ..config import PredictionConfig, StatModelConfig
from ..features import blended_volatility, momentum, overnight_gap
from ..schemas import (
    Market,
    ModelRef,
    PositionAdvice,
    PredictedRange,
    PriceBand,
    Prediction,
    Stage,
)
from .rules import clamp_to_limit

# 视为「正常」的日波动率基准，用于波动率缩放
_NORMAL_DAILY_VOL = 0.02


def clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


@dataclass(frozen=True)
class StatBaseline:
    """统计基线的产出。模型修正都以此为锚点。"""

    high_point: float
    low_point: float
    up_probability: float
    volatility: float
    reference_price: float
    notes: tuple[str, ...] = field(default_factory=tuple)


def stat_up_probability(bars: pd.DataFrame, cfg: StatModelConfig) -> float:
    """由短期动量与隔夜跳空推导上涨概率。

    tanh 把信号压到 [-1, 1]，再映射到概率。波动率越高，信号越不可信，
    概率越向 0.5 收缩，避免高波动标的给出极端概率。
    """
    vol = max(blended_volatility(bars, cfg.vol_window), 1e-6)
    total_weight = cfg.weight_momentum + cfg.weight_gap
    if total_weight <= 0:
        return 0.5

    trend = math.tanh(momentum(bars, cfg.momentum_window) / vol)
    gap = math.tanh(overnight_gap(bars) / vol)
    signal = (cfg.weight_momentum * trend + cfg.weight_gap * gap) / total_weight

    shrink = _NORMAL_DAILY_VOL / (_NORMAL_DAILY_VOL + vol)
    amplitude = 0.5 * shrink
    return clamp(0.5 + signal * amplitude, 0.02, 0.98)


def build_stat_baseline(
    bars: pd.DataFrame,
    cfg: PredictionConfig,
    model_cfg: StatModelConfig,
    reference_price: float | None = None,
    limit_ratio: float | None = None,
) -> StatBaseline:
    """用波动率推出目标交易日的高低点估计。

    以对数收益的正态近似为基础：点估计 = 参考价 × exp(漂移 ± z × 日波动率)，
    z 取 coverage 对应的双侧分位数。漂移取动量的一半并限幅，避免趋势外推过度。

    coverage 控制基础宽度（双侧分位数 z 决定区间半宽 z×σ），band_width 是叠加
    在上界/下界之外的额外肥尾缓冲（单位是波动率的倍数）。命中口径见 metrics：
    高点 ≤ 上界、低点 ≥ 下界即视为覆盖，因此 coverage 就是名义覆盖率。
    """
    reference = float(reference_price if reference_price else bars["close"].iloc[-1])
    volatility = blended_volatility(bars, model_cfg.vol_window)
    z = _normal_quantile(cfg.coverage)

    mom = momentum(bars, model_cfg.momentum_window)
    drift = clamp(mom * 0.5, -0.5 * volatility, 0.5 * volatility)

    high_point = clamp_to_limit(
        reference * math.exp(drift + z * volatility), reference, limit_ratio
    )
    low_point = clamp_to_limit(
        reference * math.exp(drift - z * volatility), reference, limit_ratio
    )

    notes = [
        f"日波动率 {volatility:.2%}",
        f"参考动量 {mom:+.2%}",
        f"目标覆盖率 {cfg.coverage:.0%} (z={z:.3f})",
    ]
    if limit_ratio is not None:
        notes.append(f"涨跌停限制 ±{limit_ratio:.0%}")

    return StatBaseline(
        high_point=high_point,
        low_point=low_point,
        up_probability=stat_up_probability(bars, model_cfg),
        volatility=volatility,
        reference_price=reference,
        notes=tuple(notes),
    )


def _normal_quantile(coverage: float) -> float:
    """双侧置信区间的分位数，例如 coverage=0.80 时返回 1.2816。"""
    return NormalDist().inv_cdf((1 + coverage) / 2)


def apply_adjust(point: float, adjust: float, max_adjust: float) -> tuple[float, float]:
    """把模型的相对修正施加到点估计上，返回修正后的点估计与实际生效的幅度。"""
    bounded = clamp(adjust, -max_adjust, max_adjust)
    return point * (1 + bounded), bounded


def build_range(
    high_point: float,
    low_point: float,
    band_width: float,
    reference: float,
    limit_ratio: float | None,
    volatility: float,
) -> PredictedRange:
    """把点估计扩展成覆盖区间。

    band_width 是波动率的倍数：边界外扩 band_width×volatility，作为肥尾缓冲。
    高点覆盖看上界（high_high），低点覆盖看下界（low_low）。
    """
    band = band_width * volatility
    high_low = clamp_to_limit(high_point * (1 - band), reference, limit_ratio)
    high_high = clamp_to_limit(high_point * (1 + band), reference, limit_ratio)
    low_low = clamp_to_limit(low_point * (1 - band), reference, limit_ratio)
    low_high = clamp_to_limit(low_point * (1 + band), reference, limit_ratio)
    return PredictedRange(
        high=PriceBand(point=round(high_point, 2), low=round(high_low, 2), high=round(high_high, 2)),
        low=PriceBand(point=round(low_point, 2), low=round(low_low, 2), high=round(low_high, 2)),
    )


def derive_position(
    up_probability: float,
    volatility: float,
    max_ratio: float,
) -> PositionAdvice:
    """由上涨概率推导推荐仓位。

    基础仓位随概率单调上升：概率 0.5 → 0%，概率 1.0 → 100%（再被上限截断）。
    波动率超过基准时按倍数缩减，保证「越看好推荐值越高」的同时控制风险。
    """
    base = clamp((up_probability - 0.5) * 2, 0.0, 1.0)
    vol_factor = max(1.0, volatility / _NORMAL_DAILY_VOL)
    ratio = clamp(base / vol_factor, 0.0, max_ratio)
    return PositionAdvice(
        ratio=round(ratio, 2),
        rule="probability_scaled",
        up_probability=round(up_probability, 4),
    )


def assemble_prediction(
    symbol: str,
    market: Market,
    target_date: date,
    stage: Stage,
    baseline: StatBaseline,
    predicted_range: PredictedRange,
    up_probability: float,
    model_ref: ModelRef,
    reason: str,
    cfg: PredictionConfig,
    from_cache: bool = False,
) -> Prediction:
    """把统计基线、模型修正与仓位建议组装成最终预测。"""
    probability = clamp(up_probability, 0.0, 1.0)
    return Prediction(
        symbol=symbol,
        market=market,
        target_date=target_date,
        stage=stage,
        range=predicted_range,
        up_probability=round(probability, 4),
        position=derive_position(probability, baseline.volatility, cfg.max_position),
        reason=reason,
        model=model_ref,
        generated_at=datetime.now(timezone.utc),
        from_cache=from_cache,
    )