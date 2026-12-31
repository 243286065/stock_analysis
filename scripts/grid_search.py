"""统计基线参数网格搜索 + 样本外验证。

遍历 coverage / band_width / weight_momentum 三个核心旋钮，在训练区间上
评估每个组合，按超额收益排序；再取样本内最优的前几组，在验证区间上
检验它们是否稳健——样本内最优在样本外失效，就是过拟合的典型信号。

只回测确定性统计基线（stat-baseline），不涉及 LLM，避免训练语料含
历史行情造成的数据泄漏（见 backtest/engine.py 顶部注释）。

用法：
    python scripts/grid_search.py --provider mock --symbols 600519
    python scripts/grid_search.py --top 5 --coverage 0.7,0.8,0.9
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import date, datetime
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stock_analysis.backtest import Backtester
from stock_analysis.config import load_settings
from stock_analysis.schemas import BacktestMetrics, Market
from stock_analysis.service import PredictionService


def _parse_date(s: str) -> date:
    return date.fromisoformat(s)


def _parse_floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _aggregate(metrics: list[BacktestMetrics]) -> dict | None:
    """把多只股票的指标按样本数加权平均成一个可排序的数。"""
    total = sum(m.samples for m in metrics)
    if total == 0:
        return None

    def wavg(attr: str) -> float:
        return sum(getattr(m, attr) * m.samples for m in metrics) / total

    return {
        "samples": total,
        "excess_return": wavg("excess_return"),
        "high_coverage": wavg("high_coverage"),
        "low_coverage": wavg("low_coverage"),
        "high_mape": wavg("high_mape"),
        "low_mape": wavg("low_mape"),
        "direction_accuracy": wavg("direction_accuracy"),
        "brier_score": wavg("brier_score"),
    }


def _apply_params(service: PredictionService, coverage: float, band_width: float, weight_momentum: float) -> None:
    """原地改统计基线参数，回测会通过 service.settings.prediction 读到。"""
    p = service.settings.prediction
    p.coverage = coverage
    p.band_width = band_width
    p.baseline_weight_momentum = weight_momentum


def _run_window(
    service: PredictionService,
    symbols,
    start: date,
    end: date,
    model_name: str,
) -> dict | None:
    backtester = Backtester(service)
    results: list[BacktestMetrics] = []
    for cfg in symbols:
        metrics = backtester.run(cfg, start, end, model_name=model_name)
        if metrics.samples > 0:
            results.append(metrics)
    return _aggregate(results)


def _print_table(rows: list[dict], mark_baseline: bool = False) -> None:
    header = (
        f"{'coverage':>8} {'band':>6} {'w_mom':>6} {'样本':>6} "
        f"{'超额':>8} {'高覆盖':>8} {'低覆盖':>8} {'高MAPE':>8} {'低MAPE':>8} {'校准误差':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        flag = " *" if mark_baseline and r["is_baseline"] else "  "
        print(
            f"{r['coverage']:>8.2f} {r['band_width']:>6.3f} {r['weight_momentum']:>6.2f} "
            f"{r['samples']:>6} {r['excess_return']:>+8.2%} "
            f"{r['high_coverage']:>8.1%} {r['low_coverage']:>8.1%} "
            f"{r['high_mape']:>8.2%} {r['low_mape']:>8.2%} "
            f"{r['calib_error']:>8.1%}{flag}"
        )


def _print_verified(verified: list[dict], objective: str) -> None:
    if objective == "calibration":
        header = (
            f"{'coverage':>8} {'band':>6} {'w_mom':>6} "
            f"{'训练校准误差':>10} {'验证校准误差':>10} {'训练低覆盖':>8} {'验证低覆盖':>8}"
        )
        print(header)
        print("-" * len(header))
        for r in verified:
            t = r["test"]
            print(
                f"{r['coverage']:>8.2f} {r['band_width']:>6.3f} {r['weight_momentum']:>6.2f} "
                f"{r['calib_error']:>10.1%} {t['calib_error']:>10.1%} "
                f"{r['low_coverage']:>8.1%} {t['low_coverage']:>8.1%}"
            )
        return

    header = (
        f"{'coverage':>8} {'band':>6} {'w_mom':>6} "
        f"{'训练超额':>8} {'验证超额':>8} {'训练Brier':>8} {'验证Brier':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in verified:
        t = r["test"]
        print(
            f"{r['coverage']:>8.2f} {r['band_width']:>6.3f} {r['weight_momentum']:>6.2f} "
            f"{r['excess_return']:>+8.2%} {t['excess_return']:>+8.2%} "
            f"{r['brier_score']:>8.3f} {t['brier_score']:>8.3f}"
        )


def _write_csv(rows: list[dict], verified: list[dict], path: Path) -> None:
    fields = [
        "coverage", "band_width", "weight_momentum", "samples",
        "excess_return", "high_coverage", "low_coverage",
        "direction_accuracy", "brier_score", "calib_error", "is_baseline",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fields})
    print(f"\n训练集结果已写入 {path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="统计基线参数网格搜索 + 样本外验证")
    p.add_argument("--symbols", help="逗号分隔的股票代码，缺省为整个股票池")
    p.add_argument("--market", help="CN/US，缺省不限")
    p.add_argument("--model", default="stat-baseline", help="只回测统计基线")
    p.add_argument("--train-start", type=_parse_date, default=date(2025, 1, 1))
    p.add_argument("--train-end", type=_parse_date, default=date(2025, 6, 30))
    p.add_argument("--test-start", type=_parse_date, default=date(2025, 7, 1))
    p.add_argument("--test-end", type=_parse_date, default=date(2025, 12, 31))
    p.add_argument("--top", type=int, default=5, help="样本内前几名进入样本外验证")
    p.add_argument(
        "--objective",
        choices=["excess_return", "calibration"],
        default="excess_return",
        help="excess_return 按超额收益排序（方向信号）；calibration 按区间覆盖率偏离名义 coverage 的程度排序（宽度校准）",
    )
    p.add_argument("--coverage", help="逗号分隔的覆盖率候选，如 0.7,0.8,0.9")
    p.add_argument("--band-width", help="逗号分隔的带宽候选，如 0.008,0.012,0.016")
    p.add_argument("--weight-momentum", help="逗号分隔的动量权重候选")
    p.add_argument("--provider", help="覆盖数据源，如 mock 可离线快速验证")
    p.add_argument("--db", help="覆盖数据库路径（缺省用生产库，复用行情缓存）")
    p.add_argument("--out", help="训练集结果 CSV 路径，缺省写到 report.output_dir")
    return p


def main() -> int:
    args = build_parser().parse_args()

    settings = load_settings()
    if args.provider:
        settings.data.provider = args.provider
    if args.db:
        settings.database.path = args.db

    service = PredictionService.from_settings(settings)

    symbols = list(settings.symbols)
    if args.market:
        market = Market(args.market)
        symbols = [s for s in symbols if s.market is market]
    if args.symbols:
        wanted = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
        symbols = [s for s in symbols if s.symbol in wanted]
    if not symbols:
        print("没有匹配的股票，请检查 --symbols / --market")
        return 1

    base = settings.prediction
    baseline_key = (base.coverage, base.band_width, base.baseline_weight_momentum)

    coverage_grid = _parse_floats(args.coverage) if args.coverage else [0.70, 0.80, 0.90]
    band_grid = _parse_floats(args.band_width) if args.band_width else [0.0, 0.15, 0.30]
    if args.weight_momentum:
        weight_grid = _parse_floats(args.weight_momentum)
    elif args.objective == "calibration":
        # 校准只关心区间宽度，方向旋钮固定为基线值，聚焦 coverage × band_width
        weight_grid = [base.baseline_weight_momentum]
    else:
        weight_grid = [0.25, 0.35, 0.45]

    grid = list(product(coverage_grid, band_grid, weight_grid))
    print(
        f"股票 {len(symbols)} 只，网格 {len(grid)} 组，"
        f"训练 {args.train_start}~{args.train_end}，验证 {args.test_start}~{args.test_end}"
    )

    rows: list[dict] = []
    for i, (cov, band, wm) in enumerate(grid, 1):
        _apply_params(service, cov, band, wm)
        agg = _run_window(service, symbols, args.train_start, args.train_end, args.model)
        if agg is None:
            continue
        calib_error = (abs(agg["high_coverage"] - cov) + abs(agg["low_coverage"] - cov)) / 2
        rows.append({
            "coverage": cov,
            "band_width": band,
            "weight_momentum": wm,
            "is_baseline": (cov, band, wm) == baseline_key,
            "calib_error": calib_error,
            **agg,
        })

    if not rows:
        print("训练区间没有得到任何样本，请检查日期/数据源。")
        return 1

    if args.objective == "calibration":
        rows.sort(key=lambda r: r["calib_error"])
        print("\n=== 训练区间排名（按区间校准误差升序，* = 当前配置） ===")
    else:
        rows.sort(key=lambda r: r["excess_return"], reverse=True)
        print("\n=== 训练区间排名（按超额收益降序，* = 当前配置） ===")
    _print_table(rows, mark_baseline=True)

    top_k = rows[: args.top]
    print(f"\n=== 样本外验证（训练集 top {len(top_k)}） ===")
    verified: list[dict] = []
    for r in top_k:
        _apply_params(service, r["coverage"], r["band_width"], r["weight_momentum"])
        agg = _run_window(service, symbols, args.test_start, args.test_end, args.model)
        if agg is None:
            continue
        test_calib = (abs(agg["high_coverage"] - r["coverage"]) + abs(agg["low_coverage"] - r["coverage"])) / 2
        verified.append({**r, "test": {**agg, "calib_error": test_calib}})
    _print_verified(verified, args.objective)

    if args.out:
        out_path = Path(args.out)
    else:
        out_path = settings.resolve(settings.report.output_dir) / (
            f"grid_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
    _write_csv(rows, verified, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
