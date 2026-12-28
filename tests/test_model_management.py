"""模型添加/删除的测试。用临时数据库与临时 models.yaml，不触碰真实配置。"""

from __future__ import annotations

import pytest


@pytest.fixture()
def service(tmp_path):
    from stock_analysis.config import load_settings
    from stock_analysis.service import PredictionService

    settings = load_settings()
    settings.database.path = str(tmp_path / "test.db")
    settings.active_model = "stat-baseline"
    models_file = tmp_path / "models.yaml"
    models_file.write_text(
        "models:\n"
        "  - provider: stat\n"
        "    name: stat-baseline\n"
        "  - provider: stat\n"
        "    name: stat-extra\n"
        "  - provider: openai\n"
        "    name: llm-gpt-4o\n"
        "    model: gpt-4o\n",
        encoding="utf-8",
    )
    settings.models_file = str(models_file)
    return PredictionService.from_settings(settings)


def test_add_and_remove_model(service):
    from stock_analysis.webapp import add_model, remove_model

    cfg = add_model(
        service,
        {
            "name": "test-llm",
            "provider": "ollama",
            "model": "qwen2.5:14b",
            "base_url": "http://localhost:11434/v1",
        },
    )
    assert cfg["name"] == "test-llm"
    assert cfg["provider"] == "ollama"
    assert service.registry.has("test-llm")

    remove_model(service, "test-llm")
    assert not service.registry.has("test-llm")


def test_add_duplicate_model_raises(service):
    from stock_analysis.webapp import add_model

    add_model(service, {"name": "dup", "provider": "stat"})
    with pytest.raises(ValueError):
        add_model(service, {"name": "dup", "provider": "stat"})


def test_add_remote_model_requires_model_field(service):
    from stock_analysis.webapp import add_model

    with pytest.raises(ValueError):
        add_model(service, {"name": "no-model", "provider": "openai"})


def test_remove_active_model_raises(service):
    from stock_analysis.webapp import remove_model

    with pytest.raises(ValueError):
        remove_model(service, service.registry.active_name)


def test_remove_stat_model_raises(service):
    from stock_analysis.webapp import remove_model

    with pytest.raises(ValueError):
        remove_model(service, "stat-extra")


def test_add_model_with_api_key(service):
    from stock_analysis.webapp import add_model

    add_model(
        service,
        {
            "name": "deepseek",
            "provider": "custom",
            "model": "deepseek-chat",
            "base_url": "https://api.deepseek.com",
            "api_key": "sk-test123",
        },
    )
    entry = service.registry.get("deepseek")
    assert entry.config.api_key == "sk-test123"
    assert entry.config.base_url == "https://api.deepseek.com"
    # key 存数据库，且不参与 payload（exclude）
    assert service.store.get_model("deepseek")["api_key"] == "sk-test123"
    assert "api_key" not in entry.config.model_dump()
