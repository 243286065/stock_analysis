"""模型注册表：从数据库加载配置、缓存已构造的实例。

模型配置（含 api_key）以数据库为准；models.yaml 仅作首次种子，数据库为空时导入。
切换 active_model 无需改代码，运行时增删立即生效并写回数据库。
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass

from ..config import (
    RemoteModelConfig,
    StatModelConfig,
    compute_config_hash,
    load_model_configs,
    load_settings,
    parse_model_config,
)
from ..store import Store
from .base import ModelProvider
from .llm import LLMProvider
from .stat import StatProvider


def _payload(config: StatModelConfig | RemoteModelConfig) -> str:
    """序列化模型配置，api_key 因 exclude 不会进入 payload。"""
    return json.dumps(config.model_dump(mode="json"), ensure_ascii=False)


def _config_from_row(row: dict) -> StatModelConfig | RemoteModelConfig:
    config = parse_model_config(json.loads(row["payload"]))
    if isinstance(config, RemoteModelConfig) and row.get("api_key"):
        config.api_key = row["api_key"]
    return config


@dataclass
class _Entry:
    config: StatModelConfig | RemoteModelConfig
    config_hash: str
    provider: ModelProvider | None = None


class ModelRegistry:
    def __init__(
        self,
        configs: list[StatModelConfig | RemoteModelConfig],
        store: Store | None = None,
        active_name: str | None = None,
    ):
        self._store = store
        self._lock = threading.Lock()
        self._entries: dict[str, _Entry] = {}
        for config in configs:
            self._entries[config.name] = _Entry(
                config=config, config_hash=compute_config_hash(config)
            )
        self._active_name = active_name or (next(iter(self._entries), None))

    @classmethod
    def from_settings(cls, settings=None, store: Store | None = None) -> "ModelRegistry":
        settings = settings or load_settings()
        store = store or Store(settings.resolve(settings.database.path))

        stored = store.list_models()
        if stored:
            # 数据库已有模型，以数据库为准
            configs = [_config_from_row(row) for row in stored]
            active_name = store.get_active_model() or settings.active_model
            names = {c.name for c in configs}
            if active_name not in names:
                active_name = configs[0].name if configs else None
        else:
            # 首次运行：把 models.yaml（含 secrets 注入的 api_key）种子写入数据库
            configs = load_model_configs(settings)
            active_name = settings.active_model
            names = {c.name for c in configs}
            if active_name not in names:
                active_name = configs[0].name if configs else None
            for config in configs:
                api_key = (
                    config.api_key if isinstance(config, RemoteModelConfig) else ""
                )
                store.save_model(config.name, _payload(config), api_key)
            if active_name:
                store.set_active_model(active_name)

        return cls(configs, store=store, active_name=active_name)

    # ---------- 只读访问 ----------

    @property
    def names(self) -> list[str]:
        return list(self._entries)

    @property
    def active_name(self) -> str | None:
        return self._active_name

    def has(self, name: str) -> bool:
        return name in self._entries

    def config(self, name: str) -> StatModelConfig | RemoteModelConfig:
        return self._require(name).config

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

    # ---------- 运行时变更 ----------

    def add(self, config: StatModelConfig | RemoteModelConfig, api_key: str = "") -> None:
        """运行时新增一个模型配置并持久化到数据库。"""
        if isinstance(config, RemoteModelConfig) and api_key:
            config.api_key = api_key
        with self._lock:
            self._entries[config.name] = _Entry(
                config=config, config_hash=compute_config_hash(config)
            )
            if self._active_name is None:
                self._active_name = config.name
            if self._store is not None:
                self._store.save_model(config.name, _payload(config), api_key)

    def remove(self, name: str) -> None:
        """运行时移除一个模型配置并删除数据库记录。"""
        with self._lock:
            self._entries.pop(name, None)
            if self._active_name == name:
                self._active_name = next(iter(self._entries), None)
            if self._store is not None:
                self._store.delete_model(name)

    def set_active(self, name: str) -> None:
        """切换当前激活模型，并写回数据库。"""
        self._require(name)
        with self._lock:
            self._active_name = name
            if self._store is not None:
                self._store.set_active_model(name)

    # ---------- 实例获取 ----------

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
