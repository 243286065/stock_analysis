"""统计基线模型。

不调用任何外部服务，结果完全可复现。它既是一个可用的预测源，
也是评估其它模型有没有增益的参照物。
"""

from __future__ import annotations

from ..schemas import ModelRef
from .base import ModelContext, ModelProvider, ModelVerdict


class StatProvider(ModelProvider):
    @property
    def ref(self) -> ModelRef:
        return self.build_ref()

    def predict(self, ctx: ModelContext) -> ModelVerdict:
        return ModelVerdict(
            up_probability=ctx.stat_up_probability,
            high_adjust=0.0,
            low_adjust=0.0,
            reason="统计基线，不做修正",
        )