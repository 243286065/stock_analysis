"""编排层：把数据、模型、预测串成一条可调用的流水线。

这是唯一需要被 CLI / 调度器 / 回测共同调用的入口，保证三处的预测逻辑一致。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

from .config import RemoteModelConfig, Settings, SymbolConfig, load_settings
from .data import MarketDataProvider, build_provider
from .data.news import NewsProvider
from .models import ModelContext, ModelProvider, ModelRegistry
from .predict import (
    apply_adjust,
    assemble_prediction,
    build_range,
    build_stat_baseline,
    price_limit_ratio,
)
from .schemas import Market, Prediction, Stage
from .store import Store


def build_providers(settings: Settings, store: Store | None = None) -> dict[Market, MarketDataProvider]:
    """按配置为每个市场构造一个数据源，构造一次后复用。"""
    return {
        market: build_provider(market, settings.data, store)
        for market in Market
    }


class PredictionService:
    """股票预测服务的编排入口。"""

    def __init__(
        self,
        settings: Settings,
        store: Store,
        registry: ModelRegistry,
        providers: dict[Market, MarketDataProvider],
    ):
        self._settings = settings
        self._store = store
        self._registry = registry
        self._providers = providers
        self._news = NewsProvider(store)

    @classmethod
    def from_settings(cls, settings: Settings | None = None, store: Store | None = None) -> "PredictionService":
        settings = settings or load_settings()
        store = store or Store(settings.resolve(settings.database.path))
        registry = ModelRegistry.from_settings(settings, store=store)
        return cls(settings, store, registry, build_providers(settings, store))

    # ---------- 只读访问 ----------

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def store(self) -> Store:
        return self._store

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    @property
    def providers(self) -> dict[Market, MarketDataProvider]:
        return self._providers

    def provider_for(self, market: Market) -> MarketDataProvider:
        return self._providers[market]

    # ---------- 核心预测 ----------

    def compute_prediction(
        self,
        symbol_cfg: SymbolConfig,
        target_date: date,
        stage: Stage,
        bars: pd.DataFrame,
        reference_price: float | None = None,
        pre_market_price: float | None = None,
        model_name: str | None = None,
        news: tuple[str, ...] = (),
    ) -> Prediction:
        """从已经准备好的 K 线计算出预测，不涉及取数与落库。

        回测直接调用它并传入切片后的历史 K 线，从而避免逐日联网。
        """
        symbol = symbol_cfg.symbol
        market = symbol_cfg.market
        pred_cfg = self._settings.prediction

        reference = float(reference_price if reference_price else bars["close"].iloc[-1])
        limit = (
            price_limit_ratio(market, symbol, symbol_cfg.st)
            if pred_cfg.limit_aware
            else None
        )

        baseline = build_stat_baseline(
            bars, pred_cfg, pred_cfg.baseline_model_config(), reference, limit
        )

        model = self._registry.get(model_name or self._registry.active_name)
        ctx = ModelContext(
            symbol=symbol,
            market=market,
            target_date=target_date,
            stage=stage,
            as_of=bars["date"].iloc[-1],
            bars=bars,
            reference_price=reference,
            volatility=baseline.volatility,
            stat_high_point=baseline.high_point,
            stat_low_point=baseline.low_point,
            stat_up_probability=baseline.up_probability,
            pre_market_price=pre_market_price,
            news=news,
        )
        verdict = model.predict(ctx)

        max_adjust = self._max_adjust(model)
        high_point, _ = apply_adjust(baseline.high_point, verdict.high_adjust, max_adjust)
        low_point, _ = apply_adjust(baseline.low_point, verdict.low_adjust, max_adjust)

        predicted_range = build_range(
            high_point, low_point, pred_cfg.band_width, reference, limit,
            baseline.volatility,
        )

        reason = "；".join(baseline.notes)
        if verdict.reason:
            reason = f"{reason}；{verdict.reason}"

        return assemble_prediction(
            symbol=symbol,
            market=market,
            target_date=target_date,
            stage=stage,
            baseline=baseline,
            predicted_range=predicted_range,
            up_probability=verdict.up_probability,
            model_ref=model.ref,
            reason=reason,
            cfg=pred_cfg,
            from_cache=verdict.from_cache,
        )

    def predict(
        self,
        symbol_cfg: SymbolConfig,
        target_date: date,
        stage: Stage,
        as_of: date | None = None,
        news: tuple[str, ...] = (),
        model_name: str | None = None,
        persist: bool = True,
    ) -> Prediction:
        """取数 → 计算 → 落库，生成单只股票单个目标日的预测。"""
        provider = self.provider_for(symbol_cfg.market)
        as_of = as_of or target_date
        bars = provider.recent_bars(
            symbol_cfg.symbol, as_of, self._settings.data.history_days
        )

        reference: float | None = None
        pre_market: float | None = None
        if stage is Stage.CALIBRATED:
            pre_market = provider.pre_market_price(symbol_cfg.symbol)
            if pre_market and pre_market > 0:
                reference = pre_market

        # 仅当启用 LLM 模型时才拉新闻，统计基线不需要，避免无谓网络开销
        if not news and self._should_fetch_news(model_name) and symbol_cfg.market is Market.CN:
            news = tuple(self._news.headlines(symbol_cfg.symbol))

        prediction = self.compute_prediction(
            symbol_cfg, target_date, stage, bars, reference, pre_market, model_name, news
        )
        if persist:
            self._store.save_prediction(prediction)
        return prediction

    def predict_pool(
        self,
        target_date: date,
        stage: Stage,
        market: Market | None = None,
        model_name: str | None = None,
        persist: bool = True,
        max_workers: int = 4,
        as_of: date | None = None,
    ) -> list[Prediction]:
        """对股票池内（可指定市场）的所有标的并发预测，保持输入顺序。"""
        symbols = [
            item
            for item in self._settings.symbols
            if market is None or item.market is market
        ]
        if not symbols:
            return []
        if len(symbols) == 1:
            return [
                self.predict(
                    symbols[0], target_date, stage,
                    as_of=as_of, model_name=model_name, persist=persist,
                )
            ]

        def _run(item: SymbolConfig) -> Prediction:
            return self.predict(
                item, target_date, stage,
                as_of=as_of, model_name=model_name, persist=persist,
            )

        workers = min(max_workers, len(symbols))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(executor.map(_run, symbols))

    # ---------- 内部 ----------

    def _should_fetch_news(self, model_name: str | None) -> bool:
        """仅当实际使用的模型是远端 LLM 时才需要新闻，统计基线不需要。"""
        model = self._registry.get(model_name or self._registry.active_name)
        return isinstance(model.config, RemoteModelConfig)

    @staticmethod
    def _max_adjust(model: ModelProvider) -> float:
        if isinstance(model.config, RemoteModelConfig):
            return model.config.max_adjust
        return 0.0