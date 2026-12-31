"""配置加载、校验与模型配置哈希。

模型配置决定两件事：
1. config_hash —— 用于模型实例缓存，配置不变则复用已初始化实例
2. 推理缓存键的一部分 —— 配置变了缓存自然失效
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, Field, TypeAdapter

from .schemas import Market

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class StatModelConfig(BaseModel):
    """统计基线模型。全部参数都是确定性的，可复现、可回测。"""

    provider: Literal["stat"] = "stat"
    name: str
    momentum_window: int = 5
    vol_window: int = 20
    weight_momentum: float = 0.35
    weight_gap: float = 0.10


class RemoteModelConfig(BaseModel):
    """远端模型（OpenAI 兼容接口）配置。

    LLM 只做方向判断与有限修正，价格区间由统计模型给出，
    max_adjust 限制了它能把点估计推离统计基线的幅度。
    """

    provider: Literal["openai", "anthropic", "ollama", "custom"]
    name: str
    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    # API key 存 config/secrets.yaml（已 gitignore），不落 models.yaml、不参与哈希
    api_key: str = Field(default="", exclude=True)
    temperature: float = 0.2
    max_tokens: int = 800
    timeout: float = 60.0
    cache_ttl_hours: int = 12
    max_adjust: float = 0.03
    min_probability: float = 0.05
    max_probability: float = 0.95
    prompt_version: str = "v1"


ModelConfig = Annotated[
    StatModelConfig | RemoteModelConfig,
    Field(discriminator="provider"),
]


_MODEL_ADAPTER: TypeAdapter[StatModelConfig | RemoteModelConfig] = TypeAdapter(ModelConfig)


def parse_model_config(entry: dict) -> StatModelConfig | RemoteModelConfig:
    """按 provider 字段把一条 YAML 配置解析成具体的模型配置对象。"""
    return _MODEL_ADAPTER.validate_python(entry)


def compute_config_hash(cfg: StatModelConfig | RemoteModelConfig) -> str:
    """对模型配置做稳定序列化后取哈希前 12 位。"""
    blob = json.dumps(
        cfg.model_dump(mode="json"),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


class SymbolConfig(BaseModel):
    symbol: str
    market: Market
    name: str = ""
    # ST 股涨跌停限制是 5%，与主板 10% 不同
    st: bool = False


class DatabaseConfig(BaseModel):
    path: str = "data/stock_analysis.db"


class DataConfig(BaseModel):
    provider: Literal["auto", "mock", "cn", "us"] = "auto"
    history_days: int = 120
    cache_hours: int = 12
    # 数据源健康度：连续失败几次进入冷却
    source_fail_threshold: int = Field(default=2, ge=1)
    # 冷却时长（秒），期间该源不参与降级尝试
    source_cooldown_seconds: float = Field(default=300.0, ge=0.0)


class PredictionConfig(BaseModel):
    coverage: float = Field(default=0.80, gt=0.5, lt=1.0)
    # 区间边界之外的额外肥尾缓冲，单位是日波动率的倍数；真实行情下 0 已足够覆盖极值
    band_width: float = Field(default=0.0, ge=0.0, le=2.0)
    max_position: float = Field(default=0.50, gt=0.0, le=1.0)
    limit_aware: bool = True
    # 参数搜索建议更优时是否自动写回 settings.yaml（false 则只建议不应用）
    auto_apply: bool = True
    # 统计基线始终独立于所选模型，换模型不会改变区间算法
    baseline_momentum_window: int = 5
    baseline_vol_window: int = 20
    baseline_weight_momentum: float = 0.35
    baseline_weight_gap: float = 0.10

    def baseline_model_config(self) -> "StatModelConfig":
        return StatModelConfig(
            name="baseline",
            momentum_window=self.baseline_momentum_window,
            vol_window=self.baseline_vol_window,
            weight_momentum=self.baseline_weight_momentum,
            weight_gap=self.baseline_weight_gap,
        )


class BenchmarkConfig(BaseModel):
    CN: str = "000300"
    US: str = "SPY"


class BacktestConfig(BaseModel):
    start: str = "2025-01-01"
    end: str = "2025-12-31"
    benchmark: BenchmarkConfig = BenchmarkConfig()


class ScheduleConfig(BaseModel):
    markets: list[Market] = [Market.CN, Market.US]


class ReportConfig(BaseModel):
    formats: list[str] = ["terminal", "json"]
    output_dir: str = "data/reports"
    notifiers: list[str] = ["console"]


class Settings(BaseModel):
    database: DatabaseConfig = DatabaseConfig()
    models_file: str = "config/models.yaml"
    active_model: str
    symbols: list[SymbolConfig]
    data: DataConfig = DataConfig()
    prediction: PredictionConfig = PredictionConfig()
    backtest: BacktestConfig = BacktestConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    report: ReportConfig = ReportConfig()

    def find_symbol(self, code: str) -> SymbolConfig:
        for item in self.symbols:
            if item.symbol == code:
                return item
        raise KeyError(f"股票池中没有 {code}")

    def resolve(self, relative: str) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else PROJECT_ROOT / path


def load_settings(path: str | Path | None = None) -> Settings:
    target = Path(path) if path else PROJECT_ROOT / "config" / "settings.yaml"
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return Settings.model_validate(raw)


SECRETS_PATH = PROJECT_ROOT / "config" / "secrets.yaml"


def load_secrets() -> dict[str, str]:
    """读取 API keys（按模型名映射）。文件不存在返回空字典。"""
    if not SECRETS_PATH.exists():
        return {}
    raw = yaml.safe_load(SECRETS_PATH.read_text(encoding="utf-8")) or {}
    return raw.get("api_keys") or {}


def save_secret(name: str, api_key: str) -> None:
    """写入或更新某个模型的 API key。"""
    secrets = load_secrets()
    secrets[name] = api_key
    _write_secrets(secrets)


def delete_secret(name: str) -> None:
    """删除某个模型的 API key。"""
    secrets = load_secrets()
    if name not in secrets:
        return
    secrets.pop(name)
    if secrets:
        _write_secrets(secrets)
    elif SECRETS_PATH.exists():
        SECRETS_PATH.unlink()


def _write_secrets(secrets: dict[str, str]) -> None:
    SECRETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SECRETS_PATH.write_text(
        yaml.safe_dump({"api_keys": secrets}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def load_model_configs(settings: Settings) -> list[StatModelConfig | RemoteModelConfig]:
    raw = yaml.safe_load(
        settings.resolve(settings.models_file).read_text(encoding="utf-8")
    ) or {}
    entries = raw.get("models") or []
    configs = [parse_model_config(item) for item in entries]
    secrets = load_secrets()
    for cfg in configs:
        if isinstance(cfg, RemoteModelConfig) and cfg.name in secrets:
            cfg.api_key = secrets[cfg.name]
    return configs