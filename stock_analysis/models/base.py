"""模型接口。

`ModelProvider` 只负责「判断」，不负责算价格。价格区间始终由
`predict.engine` 的统计基线给出，模型输出的是方向概率和对点估计的
相对修正，这样任何模型的结果都能被同一套回测指标检验。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd
from pydantic import BaseModel

from ..schemas import Market, ModelRef, Stage


@dataclass(frozen=True)
class ModelContext:
    """推理上下文。bars 截止到 as_of，不含目标日数据。"""

    symbol: str
    market: Market
    target_date: date
    stage: Stage
    as_of: date
    bars: pd.DataFrame
    reference_price: float
    volatility: float
    stat_high_point: float
    stat_low_point: float
    stat_up_probability: float
    pre_market_price: float | None = None
    news: tuple[str, ...] = field(default_factory=tuple)


class ModelVerdict(BaseModel):
    """模型对方向与区间的判断。

    high_adjust / low_adjust 是相对比例，例如 0.01 表示把统计高点上调 1%。
    """

    up_probability: float
    high_adjust: float = 0.0
    low_adjust: float = 0.0
    reason: str = ""
    from_cache: bool = False


class ModelProvider(ABC):
    def __init__(self, config: Any, config_hash: str):
        self.config = config
        self.config_hash = config_hash

    @property
    @abstractmethod
    def ref(self) -> ModelRef:
        """产出预测时记录的模型标识。"""

    @abstractmethod
    def predict(self, ctx: ModelContext) -> ModelVerdict:
        """给出方向概率与区间修正。"""

    def build_ref(self) -> ModelRef:
        return ModelRef(
            provider=str(self.config.provider),
            name=str(self.config.name),
            config_hash=self.config_hash,
        )