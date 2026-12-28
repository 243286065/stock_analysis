"""远端模型 Provider（OpenAI 兼容接口）。

三个关键约束：
1. 只接受 JSON 输出，字段经 pydantic 校验，解析失败时退回统计基线
2. 修正幅度被 max_adjust 截断，防止模型编造离谱价格
3. 响应按 (股票, 目标日, 阶段, config_hash, prompt 版本, 数据快照) 缓存，
   同一天同一阶段重跑不会重复调用，省钱且保证结果一致
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any

import httpx
from pydantic import BaseModel

from ..config import RemoteModelConfig
from ..schemas import ModelRef
from ..store import Store
from .base import ModelContext, ModelProvider, ModelVerdict

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)

_SYSTEM_PROMPT = """你是一名日内交易分析师。基于给出的量化指标，判断目标交易日的方向，并对统计模型的高低点估计做小幅修正。

硬性约束：
- 只输出一个 JSON 对象，不要输出 Markdown 代码块或任何解释文字
- high_adjust 和 low_adjust 是相对比例，必须落在 [{low:.4f}, {high:.4f}] 区间内
- 不要给出具体价格数字，价格区间由统计模型计算
- 信息不足或不确定时，把 up_probability 保持在 0.5 附近

JSON 字段：
- up_probability: 0 到 1 之间的小数，表示上涨概率
- high_adjust: 相对最高价点估计的修正比例
- low_adjust: 相对最低价点估计的修正比例
- reason: 不超过 60 个字的中文理由"""


class _RawVerdict(BaseModel):
    """LLM 返回的原始结构，字段都可选，便于容错。"""

    up_probability: float | None = None
    high_adjust: float = 0.0
    low_adjust: float = 0.0
    reason: str = ""


class LLMProvider(ModelProvider):
    def __init__(
        self,
        config: RemoteModelConfig,
        config_hash: str,
        store: Store | None = None,
    ):
        super().__init__(config, config_hash)
        self._store = store

    @property
    def ref(self) -> ModelRef:
        return self.build_ref()

    def predict(self, ctx: ModelContext) -> ModelVerdict:
        cache_key = self._cache_key(ctx)
        if self._store is not None:
            cached = self._store.cache_get(cache_key)
            if cached is not None:
                verdict = ModelVerdict.model_validate(cached)
                verdict.from_cache = True
                return verdict

        try:
            content = self._call_api(ctx)
            verdict = self._parse(content, ctx)
        except Exception as exc:  # 网络、超时、解析失败都退回基线
            detail = str(exc).strip() or type(exc).__name__
            return ModelVerdict(
                up_probability=ctx.stat_up_probability,
                reason=f"模型调用失败，退回统计基线：{detail[:80]}",
            )

        if self._store is not None:
            payload = verdict.model_dump(mode="json")
            payload.pop("from_cache", None)
            self._store.cache_set(
                cache_key,
                payload,
                self.config_hash,
                ttl_hours=self.config.cache_ttl_hours,
            )
        return verdict

    # ---------- 内部实现 ----------

    def _cache_key(self, ctx: ModelContext) -> str:
        """数据快照只取最后几根 K 线的关键值，数据没变则命中缓存。"""
        tail = ctx.bars.tail(3)
        snapshot = "|".join(
            f"{row.date.isoformat()}:{row.close:.4f}:{row.high:.4f}:{row.low:.4f}"
            for row in tail.itertuples()
        )
        material = json.dumps(
            {
                "symbol": ctx.symbol,
                "market": str(ctx.market),
                "target_date": ctx.target_date.isoformat(),
                "stage": str(ctx.stage),
                "config_hash": self.config_hash,
                "prompt_version": self.config.prompt_version,
                "reference_price": round(ctx.reference_price, 4),
                "pre_market_price": ctx.pre_market_price,
                "news": list(ctx.news),
                "snapshot": snapshot,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def _build_messages(self, ctx: ModelContext) -> list[dict[str, str]]:
        system = _SYSTEM_PROMPT.format(
            low=-self.config.max_adjust, high=self.config.max_adjust
        )
        # 不逐根喂 K 线：统计模型已算好波动率/概率/高低点，这里只给聚合后的关键数，
        # 避免让 LLM 重复读原始行情，节省输入 token。
        closes = ctx.bars["close"].to_numpy()
        last = float(closes[-1])
        prev = float(closes[-5]) if len(closes) >= 5 else float(closes[0])
        ret5 = (last / prev - 1.0) if prev else 0.0

        news_lines = "；".join(str(item)[:40] for item in ctx.news[:3]) or "无"

        user = (
            f"标的：{ctx.symbol}（{ctx.market}）目标日 {ctx.target_date.isoformat()}（{ctx.stage}）\n"
            f"统计基线：最高 {ctx.stat_high_point:.2f}，最低 {ctx.stat_low_point:.2f}，"
            f"上涨概率 {ctx.stat_up_probability:.2%}，波动率 {ctx.volatility:.2%}\n"
            f"参考价 {ctx.reference_price:.2f}，盘前/竞价 {ctx.pre_market_price if ctx.pre_market_price else '无'}，"
            f"近5日涨跌 {ret5:+.2%}\n"
            f"消息面：{news_lines}\n"
            "请仅输出 JSON 对象，字段：up_probability、high_adjust、low_adjust、reason。"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _resolve_api_key(self) -> str | None:
        # 优先用配置里直接填的 key，其次用环境变量
        if self.config.api_key:
            return self.config.api_key
        env_name = self.config.api_key_env
        if not env_name:
            return None
        return os.environ.get(env_name) or None

    def _call_api(self, ctx: ModelContext) -> str:
        api_key = self._resolve_api_key()
        # 本地 Ollama 无需 key；其它远端模型缺 key 时立即失败，避免空等网络超时
        if not api_key and self.config.provider != "ollama":
            raise RuntimeError(
                f"未配置 API Key（模型 {self.config.name}），请在设置页填写"
            )

        url = self.config.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body = {
            "model": self.config.model,
            "messages": self._build_messages(ctx),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        response = httpx.post(url, json=body, headers=headers, timeout=self.config.timeout)
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        return payload["choices"][0]["message"]["content"]

    def _parse(self, content: str, ctx: ModelContext) -> ModelVerdict:
        match = _JSON_BLOCK.search(content or "")
        if match is None:
            raise ValueError("模型输出中没有找到 JSON")

        raw = _RawVerdict.model_validate_json(match.group(0))
        probability = raw.up_probability
        if probability is None:
            probability = ctx.stat_up_probability

        probability = min(max(probability, self.config.min_probability),
                          self.config.max_probability)
        return ModelVerdict(
            up_probability=probability,
            high_adjust=raw.high_adjust,
            low_adjust=raw.low_adjust,
            reason=raw.reason.strip()[:120],
        )