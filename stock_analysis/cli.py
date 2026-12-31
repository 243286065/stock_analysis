"""命令行入口。"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .backtest import Backtester
from .config import PROJECT_ROOT, load_settings
from .report import export, render_detail, render_terminal
from .scheduler import register_jobs, run_stage
from .schemas import MARKET_TIMEZONES, Market, Stage
from .service import PredictionService


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def _stage(value: str) -> Stage:
    return Stage(value)


def _market(value: str) -> Market:
    return Market(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stock-ai",
        description="股票 AI 分析系统：每日盘前预测高低区间并给出买入建议。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("models", help="列出已配置的模型")

    p = sub.add_parser("predict", help="生成预测")
    p.add_argument("--symbol", help="只预测某只股票，缺省预测整个股票池")
    p.add_argument("--target-date", type=_parse_date, help="目标交易日 YYYY-MM-DD")
    p.add_argument("--stage", type=_stage, default=Stage.OVERNIGHT, help="overnight/refresh/calibrated")
    p.add_argument("--market", type=_market, help="CN/US，缺省不限")
    p.add_argument("--model", help="覆盖 active_model")
    p.add_argument("--no-persist", action="store_true", help="不写入数据库")
    p.add_argument("--detail", action="store_true", help="输出单只股票的完整详情")

    b = sub.add_parser("backtest", help="用历史数据回测统计基线")
    b.add_argument("--symbol", help="回测某只股票，缺省回测整个股票池")
    b.add_argument("--start", type=_parse_date, default=date(2025, 1, 1))
    b.add_argument("--end", type=_parse_date, default=date(2025, 12, 31))
    b.add_argument("--model", default="stat-baseline")

    r = sub.add_parser("run-once", help="手动执行某个市场某个阶段的任务")
    r.add_argument("--stage", type=_stage, default=Stage.OVERNIGHT)
    r.add_argument("--market", type=_market, default=Market.CN)

    s = sub.add_parser("schedule", help="启动定时调度（阻塞）")
    s.add_argument("--dry-run", action="store_true", help="只打印已注册的任务，不启动")

    c = sub.add_parser("cache", help="查看与管理缓存")
    c.add_argument(
        "action",
        choices=["stats", "clear", "purge"],
        help="stats 查看统计 / clear 清空模型推理缓存 / purge 清理过期缓存",
    )

    w = sub.add_parser("web", help="启动 Web 观测与管理界面")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--daemon", action="store_true", help="以后台进程运行")
    w.add_argument("--log", default=None, help="后台运行时的日志文件路径（默认 data/web.log）")
    w.add_argument("--stop", action="store_true", help="停止正在运行的 Web 服务（依据 data/web.pid）")

    e = sub.add_parser("evaluate", help="回填实际值并统计预测准确率")
    e.add_argument("--symbol", help="只统计某只股票")
    e.add_argument("--no-backfill", action="store_true", help="跳过回填，只用已有实际值")

    sub.add_parser("report", help="生成每周预测准确率评估报告并留档")

    p = sub.add_parser("param", help="查看参数变更历史或回退最近一次自动应用")
    p.add_argument(
        "action",
        choices=["history", "rollback"],
        help="history 查看历史 / rollback 回退最近一次",
    )

    return parser


def _load_service() -> PredictionService:
    settings = load_settings()
    return PredictionService.from_settings(settings)


def cmd_models(args, service: PredictionService) -> int:
    print(f"active_model: {service.registry.active_name}")
    print(f"{'name':<16} {'provider':<10} {'config_hash':<14}")
    print("-" * 42)
    for entry in service.registry.describe():
        marker = " *" if entry["name"] == service.registry.active_name else ""
        print(f"{entry['name']:<16} {entry['provider']:<10} {entry['config_hash']:<14}{marker}")
    return 0


def cmd_predict(args, service: PredictionService) -> int:
    target_date = args.target_date
    if target_date is None:
        calendar = service.provider_for(args.market or Market.CN).calendar
        today = date.today()
        target_date = calendar.next_trade_date(today)

    if args.symbol:
        symbol_cfg = service.settings.find_symbol(args.symbol)
        prediction = service.predict(
            symbol_cfg,
            target_date,
            args.stage,
            model_name=args.model,
            persist=not args.no_persist,
        )
        print(render_detail(prediction))
    else:
        predictions = service.predict_pool(
            target_date,
            args.stage,
            market=args.market,
            model_name=args.model,
            persist=not args.no_persist,
        )
        print(render_terminal(predictions))
        export(
            predictions,
            service.settings.resolve(service.settings.report.output_dir),
            service.settings.report.formats,
        )
    return 0


def cmd_backtest(args, service: PredictionService) -> int:
    backtester = Backtester(service)
    symbols = service.settings.symbols
    if args.symbol:
        symbols = [service.settings.find_symbol(args.symbol)]

    print(f"{'代码':<10} {'样本':>5} {'高点覆盖':>8} {'低点覆盖':>8} "
          f"{'高MAPE':>8} {'低MAPE':>8} {'方向':>6} {'超额收益':>8}")
    print("-" * 76)
    for symbol_cfg in symbols:
        metrics = backtester.run(symbol_cfg, args.start, args.end, model_name=args.model)
        print(
            f"{metrics.symbol:<10} {metrics.samples:>5} {metrics.high_coverage:>8.1%} "
            f"{metrics.low_coverage:>8.1%} {metrics.high_mape:>8.2%} "
            f"{metrics.low_mape:>8.2%} {metrics.direction_accuracy:>6.1%} "
            f"{metrics.excess_return:>8.2%}"
        )
        service.store.save_backtest(metrics.symbol, metrics.model_dump(mode="json"))
    return 0


def cmd_run_once(args, service: PredictionService) -> int:
    run_stage(service, args.market, args.stage)
    return 0


def cmd_schedule(args, service: PredictionService) -> int:
    from apscheduler.schedulers.blocking import BlockingScheduler

    scheduler = BlockingScheduler(timezone=ZoneInfo(MARKET_TIMEZONES[Market.CN]))
    register_jobs(scheduler, service)
    jobs = scheduler.get_jobs()
    print(f"已注册 {len(jobs)} 个任务：")
    for job in jobs:
        print(f"  - {job.id:<18} {job.name:<14} {job.trigger}")
    if args.dry_run:
        return 0
    print("启动调度器，Ctrl+C 退出。")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        pass
    return 0


def cmd_cache(args, service: PredictionService) -> int:
    store = service.store
    if args.action == "stats":
        stats = store.cache_stats()
        model = stats["model_cache"]
        bars = stats["bars_cache"]
        print(f"{'缓存':<14} {'总量':>6} {'有效':>6}")
        print("-" * 28)
        print(f"{'模型推理缓存':<14} {model['total']:>6} {model['active']:>6}")
        print(f"{'行情缓存':<14} {bars['total']:>6} {bars['active']:>6}")
        print(f"{'预测留档':<14} {stats['predictions']:>6} {'' :>6}")
        return 0
    if args.action == "clear":
        removed = store.cache_clear()
        print(f"已清空模型推理缓存，删除 {removed} 条。")
        return 0
    if args.action == "purge":
        removed = store.purge_expired()
        print(
            f"已清理过期缓存：模型推理 {removed['model_cache']} 条，"
            f"行情 {removed['bars_cache']} 条，"
            f"运行日志 {removed['run_logs']} 条。"
        )
        return 0
    return 1


def cmd_web(args, service: PredictionService) -> int:
    from .webapp import run_server

    if args.stop:
        return _stop_web()
    if args.daemon:
        return _run_web_daemon(args)

    _write_pid(os.getpid(), args.host, args.port)
    try:
        run_server(service, args.host, args.port)
    finally:
        _clear_pid()
    return 0


# ---------- Web 服务的 PID 文件与进程控制 ----------

# 后台启动后等待多久再确认子进程是否存活
_DAEMON_STARTUP_WAIT = 2.5


def _pid_file() -> Path:
    return PROJECT_ROOT / "data" / "web.pid"


def _write_pid(pid: int, host: str, port: int) -> None:
    path = _pid_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "pid": pid,
                "host": host,
                "port": port,
                "started_at": datetime.now().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _read_pid() -> dict | None:
    path = _pid_file()
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _clear_pid() -> None:
    path = _pid_file()
    if path.exists():
        path.unlink()


def _pid_alive(pid: int) -> bool:
    """判断进程是否仍在运行（不使用 psutil 依赖）。"""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _process_exe(pid: int) -> str:
    """返回进程可执行文件路径，取不到返回空串（用于避免误杀）。"""
    if sys.platform != "win32":
        try:
            return str(Path(f"/proc/{pid}/exe").resolve())
        except OSError:
            return ""
    import ctypes
    from ctypes import wintypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buffer = ctypes.create_unicode_buffer(size.value)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return buffer.value
        return ""
    finally:
        kernel32.CloseHandle(handle)


def _terminate(pid: int) -> None:
    if sys.platform == "win32":
        import ctypes

        PROCESS_TERMINATE = 0x0001
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, pid)
        if handle:
            try:
                kernel32.TerminateProcess(handle, 1)
            finally:
                kernel32.CloseHandle(handle)
        return
    os.kill(pid, signal.SIGTERM)


def _stop_web() -> int:
    """依据 PID 文件停止 Web 服务；校验进程身份，避免误杀被复用的 PID。"""
    info = _read_pid()
    if info is None:
        print("未找到 data/web.pid，服务可能不是通过本命令启动的。")
        print("可手动查找：")
        print(
            '  Get-CimInstance Win32_Process -Filter "Name=\'python.exe\'" | '
            'Where-Object { $_.CommandLine -like "*stock_analysis.cli web*" }'
        )
        return 1

    pid = int(info.get("pid", 0))
    if not _pid_alive(pid):
        _clear_pid()
        print(f"服务已不在运行（PID {pid}），已清理 PID 文件。")
        return 0

    exe = _process_exe(pid)
    if exe and "python" not in Path(exe).name.lower():
        print(f"PID {pid} 对应的进程不是 Python（{exe}），为安全起见不终止。")
        print("可能是 PID 被系统复用，请手动确认后再处理。")
        return 1

    _terminate(pid)
    for _ in range(30):
        if not _pid_alive(pid):
            break
        time.sleep(0.1)

    if _pid_alive(pid):
        print(f"已发送终止信号，但 PID {pid} 仍在运行，请手动检查。")
        return 1

    _clear_pid()
    print(f"已停止 Web 服务（PID {pid}，端口 {info.get('port')}）。")
    return 0


def _run_web_daemon(args) -> int:
    """以后台进程启动 Web 服务，输出重定向到日志文件。"""
    existing = _read_pid()
    if existing:
        pid = int(existing.get("pid", 0))
        if _pid_alive(pid):
            print(
                f"已有 Web 服务在运行（PID {pid}，端口 {existing.get('port')}）。"
            )
            print("如需重启，请先执行：python -m stock_analysis.cli web --stop")
            return 1
        _clear_pid()

    log_path = Path(args.log) if args.log else PROJECT_ROOT / "data" / "web.log"
    if not log_path.is_absolute():
        log_path = PROJECT_ROOT / log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "stock_analysis.cli",
        "web",
        "--host", args.host,
        "--port", str(args.port),
    ]
    popen_kwargs: dict = {"cwd": str(PROJECT_ROOT)}
    if sys.platform == "win32":
        # 脱离控制台、独立进程组，父进程退出后服务继续运行
        popen_kwargs["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        )
    else:
        popen_kwargs["start_new_session"] = True

    with open(log_path, "a", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            **popen_kwargs,
        )

    # 子进程可能因为端口占用、配置错误等原因立刻退出，等一会儿确认它还活着再报成功
    time.sleep(_DAEMON_STARTUP_WAIT)
    code = proc.poll()
    if code is not None:
        print(f"Web 服务启动失败（子进程退出码 {code}）。日志末尾：")
        _print_log_tail(log_path)
        return 1

    _write_pid(proc.pid, args.host, args.port)
    print(f"Web 服务已在后台启动（PID {proc.pid}）。")
    print(f"访问地址：http://{args.host}:{args.port}")
    print(f"日志文件：{log_path}")
    print("停止服务：python -m stock_analysis.cli web --stop")
    return 0


def _print_log_tail(log_path: Path, lines: int = 15) -> None:
    try:
        content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    for line in content[-lines:]:
        print(f"  | {line}")


def cmd_evaluate(args, service: PredictionService) -> int:
    from .evaluate import Evaluator

    evaluator = Evaluator(service)
    if not args.no_backfill:
        result = evaluator.backfill(symbol=args.symbol)
        print(
            f"回填：新增 {result['filled']}，已存在 {result['skipped']}，"
            f"待数据 {result['pending']}"
        )

    report = evaluator.accuracy(symbol=args.symbol)
    if not report["summary"]:
        print("暂无已回填的预测，无法统计准确率。")
        return 0

    print(f"\n{'代码':<10} {'样本':>5} {'高点覆盖':>8} {'低点覆盖':>8} "
          f"{'高MAPE':>8} {'低MAPE':>8} {'方向':>6} {'超额收益':>8}")
    print("-" * 74)
    for item in report["summary"]:
        m = item["metrics"]
        print(
            f"{item['symbol']:<10} {m['samples']:>5} {m['high_coverage']:>8.1%} "
            f"{m['low_coverage']:>8.1%} {m['high_mape']:>8.2%} {m['low_mape']:>8.2%} "
            f"{m['direction_accuracy']:>6.1%} "
            f"{m['strategy_return'] - m['benchmark_return']:>8.2%}"
        )

    print(f"\n{'代码':<10} {'目标日':<12} {'预测高':>9} {'实际高':>9} {'预测低':>9} "
          f"{'实际低':>9} {'高命中':<6} {'低命中':<6} {'方向':<4}")
    print("-" * 96)
    for d in report["details"]:
        print(
            f"{d['symbol']:<10} {d['target_date']:<12} {d['predicted_high']:>9.2f} "
            f"{d['actual_high']:>9.2f} {d['predicted_low']:>9.2f} {d['actual_low']:>9.2f} "
            f"{'是' if d['high_hit'] else '否':<6} {'是' if d['low_hit'] else '否':<6} "
            f"{'↑' if d['actual_direction'] else '↓':<4}"
        )
    return 0


def cmd_report(args, service: PredictionService) -> int:
    from .report.weekly import build_report, render, save_snapshot

    report = build_report(service)
    print(render(service, report))
    path = save_snapshot(service, report)
    print(f"评估报告已写入 {path}")
    return 0


def cmd_param(args, service: PredictionService) -> int:
    from . import optimize

    if args.action == "history":
        items = optimize.history()
        if not items:
            print("暂无参数变更历史。")
            return 0
        print(f"{'时间':<20} {'coverage 前→后':<18} {'band 前→后':<16} 原因")
        print("-" * 88)
        for h in items:
            print(
                f"{h['ts']:<20} {h['coverage_before']:.2f}→{h['coverage_after']:.2f}   "
                f"{h['band_before']:.2f}→{h['band_after']:.2f}   {h['reason']}"
            )
        return 0
    if args.action == "rollback":
        result = optimize.rollback(service)
        if result["rolled_back"]:
            print(
                f"已回退：coverage {result['from_coverage']} → {result['coverage']}，"
                f"band_width {result['from_band_width']} → {result['band_width']}"
            )
        else:
            print(result["reason"])
        return 0
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    service = _load_service()

    handlers = {
        "models": cmd_models,
        "predict": cmd_predict,
        "backtest": cmd_backtest,
        "run-once": cmd_run_once,
        "schedule": cmd_schedule,
        "cache": cmd_cache,
        "web": cmd_web,
        "evaluate": cmd_evaluate,
        "report": cmd_report,
        "param": cmd_param,
    }
    return handlers[args.command](args, service)


if __name__ == "__main__":
    sys.exit(main())