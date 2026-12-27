"""核心数据结构。

历史 K 线统一使用 pandas.DataFrame，列约定为：
    date, open, high, low, close, volume
索引为 0..n-1 的整数，按日期升序排列。
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class Market(StrEnum):
    CN = "CN"
    US = "US"


class Stage(StrEnum):
    """预测所处的阶段。

    overnight  : T 日收盘后生成，目标是下一个交易日
    refresh    : T+1 日开盘前用最新数据刷新
    calibrated : T+1 日集合竞价/盘前数据校准后的最终版本
    """

    OVERNIGHT = "overnight"
    REFRESH = "refresh"
    CALIBRATED = "calibrated"


STAGE_LABELS: dict[Stage, str] = {
    Stage.OVERNIGHT: "隔夜初版",
    Stage.REFRESH: "开盘前刷新",
    Stage.CALIBRATED: "盘前校准",
}

MARKET_TIMEZONES: dict[Market, str] = {
    Market.CN: "Asia/Shanghai",
    Market.US: "America/New_York",
}


class PriceBand(BaseModel):
    """一个价格点的点估计与区间边界。"""

    point: float
    low: float
    high: float


class PredictedRange(BaseModel):
    high: PriceBand
    low: PriceBand


class PositionAdvice(BaseModel):
    """买入推荐。ratio 为建议仓位占总资金的比例。"""

    ratio: float = Field(ge=0.0, le=1.0)
    rule: str
    up_probability: float = Field(ge=0.0, le=1.0)


class ModelRef(BaseModel):
    """产出该预测的模型标识，便于追溯与对比。"""

    provider: str
    name: str
    config_hash: str


class Prediction(BaseModel):
    """单只股票单个目标交易日的最终预测结果。"""

    symbol: str
    market: Market
    target_date: date
    stage: Stage
    range: PredictedRange
    up_probability: float = Field(ge=0.0, le=1.0)
    position: PositionAdvice
    reason: str = ""
    model: ModelRef
    generated_at: datetime
    from_cache: bool = False


class BacktestMetrics(BaseModel):
    """回测指标。coverage 越高说明区间越可靠，mape 越低说明点估计越准。"""

    symbol: str
    market: Market
    samples: int
    high_coverage: float
    low_coverage: float
    high_mape: float
    low_mape: float
    direction_accuracy: float
    brier_score: float
    strategy_return: float
    benchmark_return: float

    @property
    def excess_return(self) -> float:
        return self.strategy_return - self.benchmark_return