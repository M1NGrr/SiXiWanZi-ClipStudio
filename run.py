"""SiXiWanZi-ClipStudio 统一 CLI 入口."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from clipstudio.config import load_settings
from clipstudio.llm import OpenRouterClient
from clipstudio.pipeline import ClipPipeline
from clipstudio.source_db import SourceCorpusDB, format_sec
from clipstudio.studio_db import StudioDB


def cmd_list_sessions(args: argparse.Namespace) -> int:
    settings = load_settings()
    source_db = SourceCorpusDB(settings.source_db_path)
    studio_db = StudioDB(settings.studio_db_path)
    studio_db.init_db()

    analyzed = {s["session_id"]: s for s in studio_db.list_analyzed_sessions(limit=500)}
    sessions = source_db.list_sessions(member=args.member, limit=args.limit, scene_type=args.scene)
    if not sessions:
        print("未找到符合条件的直播场次。")
        return 0

    print(f"{'状态':<6} {'场次ID':<16} {'日期':<12} {'成员':<6} {'分P':<4} {'字幕数':<7} {'时长':<9} 标题")
    print("-" * 88)
    for s in sessions:
        st = analyzed.get(s.session_id)
        badge = f"已评({st['pick_count']})" if st and st["status"] == "done" else ("失败" if st and st["status"] == "failed" else "未分析")
        print(
            f"{badge:<6} {s.session_id:<16} {s.live_date:<12} {s.up_name:<6} "
            f"{s.part_count:<4} {s.total_lines:<7} {format_sec(s.total_duration_sec):<9} {s.session_title}"
        )
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    settings = load_settings()
    source_db = SourceCorpusDB(settings.source_db_path)
    studio_db = StudioDB(settings.studio_db_path)
    studio_db.init_db()
    llm = OpenRouterClient(settings, studio_db=studio_db)
    pipeline = ClipPipeline(settings, source_db, studio_db, llm, progress_cb=print)

    target_ids = []
    if args.session:
        target_ids = list(args.session)
    else:
        analyzed = {
            s["session_id"]
            for s in studio_db.list_analyzed_sessions(limit=1000)
            if s["status"] == "done"
        }
        candidates = source_db.list_sessions(member=args.member, limit=max(args.latest * 4, 20))
        for s in candidates:
            if not args.force and s.session_id in analyzed:
                continue
            target_ids.append(s.session_id)
            if len(target_ids) >= args.latest:
                break

    if not target_ids:
        print("没有需要分析的新场次（可使用 --force 重新分析）。")
        return 0

    for sid in target_ids:
        print(f"\n========== 开始分析场次：{sid} ==========")
        report = pipeline.analyze_session(sid, skip_links=args.skip_links, reuse_events=args.reuse_events)
        print(
            f"完成：{report.session_id} | 事件 {report.event_count} | 选题卡 {report.pick_count} | "
            f"历史关联 {report.link_count} | 费用 ${report.total_cost_usd:.5f}"
        )
    return 0


def cmd_stats(_args: argparse.Namespace) -> int:
    settings = load_settings()
    studio_db = StudioDB(settings.studio_db_path)
    studio_db.init_db()
    st = studio_db.get_stats()
    print("=== SiXiWanZi-ClipStudio 统计 ===")
    print(f"已分析场次：{st['analyzed_sessions']}")
    print(f"已沉淀事件：{st['events']}")
    print(f"生成选题卡：{st['picks']}  状态分布：{st['pick_status_counts']}")
    print(f"已核验关联：{st['related_links']}")
    print(
        f"LLM 调用：{st['llm_runs']} 次 | Prompt Tokens: {st['prompt_tokens']:,} | "
        f"Completion Tokens: {st['completion_tokens']:,} | 累计费用: ${st['total_cost_usd']:.6f}"
    )
    if st["by_stage"]:
        print("\n按环节拆分：")
        for row in st["by_stage"]:
            print(f"  - {row['stage']:<8} | {row['model']:<30} | {row['runs']} 次 | ${row['cost_usd']:.6f}")
    return 0


def cmd_export_packet(args: argparse.Namespace) -> int:
    settings = load_settings()
    source_db = SourceCorpusDB(settings.source_db_path)
    studio_db = StudioDB(settings.studio_db_path)
    studio_db.init_db()
    llm = OpenRouterClient(settings, studio_db=studio_db)
    pipeline = ClipPipeline(settings, source_db, studio_db, llm)
    out = Path(args.output) if args.output else Path("data") / f"t3_review_{args.session}.md"
    saved = pipeline.export_t3_review_packet(args.session, out)
    print(f"已导出 T3 精审包：{saved.resolve()}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = load_settings()
    host = args.host or settings.host
    port = args.port or settings.port
    print(f"启动 SiXiWanZi-ClipStudio 本地选题台：http://{host}:{port}")
    uvicorn.run("clipstudio.server:app", host=host, port=port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SiXiWanZi-ClipStudio · 四禧丸子切片选题室")
    sub = p.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-sessions", help="查看只读主库中的直播场次")
    p_list.add_argument("--member", default="沐霂", help="成员简称（默认：沐霂；传空查全团）")
    p_list.add_argument("--scene", default=None, help="场次类型 solo / group")
    p_list.add_argument("--limit", type=int, default=15, help="显示条数")
    p_list.set_defaults(func=cmd_list_sessions)

    p_ana = sub.add_parser("analyze", help="运行 4 步切片选题分析管线")
    p_ana.add_argument("--session", nargs="+", help="指定一个或多个 session_id")
    p_ana.add_argument("--member", default="沐霂", help="按成员分析最近 N 场（默认：沐霂）")
    p_ana.add_argument("--latest", type=int, default=1, help="分析最近 N 场未分析场次")
    p_ana.add_argument("--force", action="store_true", help="即使已分析过也强制重跑")
    p_ana.add_argument("--reuse-events", action="store_true", help="复用已落盘的 Step 2 事件，仅重跑精选与历史关联")
    p_ana.add_argument("--skip-links", action="store_true", help="跳过 Step 4 跨场历史关联核验")
    p_ana.set_defaults(func=cmd_analyze)

    p_stats = sub.add_parser("stats", help="查看选题统计与模型 API 花费")
    p_stats.set_defaults(func=cmd_stats)

    p_exp = sub.add_parser("export-packet", help="导出可供 T3 前沿模型精审的场次上下文包")
    p_exp.add_argument("--session", required=True, help="session_id")
    p_exp.add_argument("--output", default="", help="输出 Markdown 文件路径")
    p_exp.set_defaults(func=cmd_export_packet)

    p_srv = sub.add_parser("serve", help="启动本地 Web 选题台")
    p_srv.add_argument("--host", default=None)
    p_srv.add_argument("--port", type=int, default=None)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "member", None) == "":
        args.member = None
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
