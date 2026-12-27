"""并发安全的测试：多线程写库不报锁冲突、模型实例只构造一次。"""

from __future__ import annotations

import threading

from stock_analysis.config import StatModelConfig
from stock_analysis.models.registry import ModelRegistry
from stock_analysis.store import Store


def test_concurrent_writes_no_lock_error(tmp_path):
    store = Store(tmp_path / "c.db")
    errors: list[Exception] = []

    def worker(i: int):
        try:
            for j in range(50):
                store.log_run("test", f"{i}-{j}", "user")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], errors
    assert len(store.list_run_logs(limit=1000)) == 8 * 50


def test_registry_concurrent_get_single_instance():
    registry = ModelRegistry([StatModelConfig(name="s1")])
    results: list = []

    def worker():
        results.append(registry.get("s1"))

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(r is results[0] for r in results)