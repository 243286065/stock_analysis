"""模型注册表：解析配置、计算 config_hash、缓存已构造的实例。

配置不变时同一个模型只会构造一次，切换 active_model 无需改代码。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from ..config import (
    RemoteModelConfig,
    StatModelConfig,
    compute_config_hash,
    load_model_configs,
    load_settings,
)
from ..store import Store
from .base import ModelProvider
from .llm import LLMProvider
from .stat import StatProvider


@dataclass
class _Entry:
    config: StatModelConfig | RemoteModelConfig
    config_hash: str
    provider: ModelProvider | None = None


class ModelRegistry:
    def __init__(self, configs: list[StatModelConfig | RemoteModelConfig], store: Store | None = None):
        self._store = store
        self._lock = threading.Lock()
        self._entries: dict[str, _Entry] = {}
        for config in configs:
            self._entries[config.name] = _Entry(
                config=config, config_hash=compute_config_hash(config)
            )

    @classmethod
    def from_settings(cls, settings=None, store: Store | None = None) -> "ModelRegistry":
        settings = settings or load_settings()
        return cls(load_model_configs(settings), store=store)

    @property
    def names(self) -> list[str]:
        return list(self._entries)

    def has(self, name: str) -> bool:
        return name in self._entries

    def config_hash(self, name: str) -> str:
        return self._require(name).config_hash

    def describe(self) -> list[dict[str, str]]:
        return [
            {
                "name": name,
                "provider": str(entry.config.provider),
                "config_hash": entry.config_hash,
            }
            for name, entry in self._entries.items()
        ]

    def add(self, config: StatModelConfig | RemoteModelConfig) -> None:
        """运行时新增一个模型配置，立即生效。"""
        with self._lock:
            self._entries[config.name] = _Entry(
                config=config, config_hash=compute_config_hash(config)
            )

    def remove(self, name: str) -> None:
        """运行时移除一个模型配置，立即生效。"""
        with self._lock:
            self._entries.pop(name, None)

    def get(self, name: str) -> ModelProvider:
        """取模型实例。同一 name 只会构造一次，后续复用缓存实例。"""
        entry = self._require(name)
        if entry.provider is None:
            with self._lock:
                # 双重检查，避免并发下重复构造
                if entry.provider is None:
                    entry.provider = self._construct(entry)
        return entry.provider

    def _construct(self, entry: _Entry) -> ModelProvider:
        if isinstance(entry.config, StatModelConfig):
            return StatProvider(entry.config, entry.config_hash)
        if isinstance(entry.config, RemoteModelConfig):
            return LLMProvider(entry.config, entry.config_hash, store=self._store)
        raise ValueError(f"未知模型类型：{type(entry.config).__name__}")

    def _require(self, name: str) -> _Entry:
        entry = self._entries.get(name)
        if entry is None:
            raise KeyError(f"模型 {name} 未在配置中定义，可用：{self.names}")
        return entry