"""SiXiWanZi-ClipStudio 四步核心分析管线."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import Settings
from .llm import LLMBackend
from .prompts import (
    LINK_SYSTEM_PROMPT,
    PICK_SYSTEM_PROMPT,
    SEGMENT_SYSTEM_PROMPT,
    build_link_user_prompt,
    build_pick_user_prompt,
    build_segment_user_prompt,
)
from .source_db import (
    FtsCandidate,
    LoadedSession,
    SourceCorpusDB,
    SubtitleLine,
    build_bilibili_jump_url,
    format_sec,
)
from .studio_db import StudioDB

# 过滤过于宽泛、极易在 668 万条字幕里召回海量噪音的通用词
_GENERIC_STOP_QUERIES = {
    "直播",
    "今天",
    "明天",
    "昨天",
    "晚上好",
    "下午好",
    "大家好",
    "谢谢",
    "哈哈",
    "哈哈哈",
    "真的",
    "不是",
    "怎么",
    "什么",
    "一下",
    "觉得",
    "知道",
    "喜欢",
    "开心",
    "可爱",
    "粉丝",
    "弹幕",
    "主播",
    "四禧丸子",
    "沐霂",
    "又一",
    "恬豆",
    "梨安",
}


def format_transcript_lines(lines: Sequence[SubtitleLine], primary_up: str) -> str:
    """将带行号、分P、时间戳、停顿与声纹标记的字幕格式化为高密度 LLM 输入."""
    out: List[str] = []
    prev_part_key: Optional[Tuple[str, int]] = None
    for ln in lines:
        part_key = (ln.bvid, ln.page)
        if prev_part_key is not None and part_key != prev_part_key:
            out.append(f"=== 切换分P：{ln.part_label} ({ln.bvid}) ===")
        elif ln.gap_before_sec >= 15.0:
            out.append(f"--- [停顿 {int(round(ln.gap_before_sec))}s] ---")
        prev_part_key = part_key

        spk_tag = ""
        if ln.speaker_label == "mixed":
            spk_tag = "[混音]"
        elif ln.speaker_label == "external":
            spk_tag = "[待确认外声]"
        elif ln.speaker_label == "host" and ln.speaker_name and ln.speaker_name != primary_up:
            spk_tag = f"[{ln.speaker_name}]"

        out.append(f"[L{ln.line_no} {ln.part_label} {format_sec(ln.start_sec)}]{spk_tag} {ln.content}")
    return "\n".join(out)


def _merge_overlapping_events(raw_events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """合并跨重叠窗口重复检出的同一事件."""
    if not raw_events:
        return []
    ordered = sorted(raw_events, key=lambda e: (e["start_line"], -e["potential_score"]))
    merged: List[Dict[str, Any]] = []
    for ev in ordered:
        if not merged:
            merged.append(ev)
            continue
        prev = merged[-1]
        overlap = min(prev["end_line"], ev["end_line"]) - max(prev["start_line"], ev["start_line"]) + 1
        min_span = max(1, min(prev["end_line"] - prev["start_line"] + 1, ev["end_line"] - ev["start_line"] + 1))
        if overlap > 0 and (overlap / min_span) >= 0.35:
            # 合并为更完整区间，保留高分描述并合并实体和检索词
            prev["start_line"] = min(prev["start_line"], ev["start_line"])
            prev["end_line"] = max(prev["end_line"], ev["end_line"])
            if ev["potential_score"] > prev["potential_score"]:
                prev["title"] = ev["title"]
                prev["summary"] = ev["summary"]
                prev["potential_score"] = ev["potential_score"]
            prev["has_callback_potential"] = prev["has_callback_potential"] or ev["has_callback_potential"]
            prev["mood_tags"] = list(dict.fromkeys(prev["mood_tags"] + ev["mood_tags"]))[:6]
            prev["entities"] = list(dict.fromkeys(prev["entities"] + ev["entities"]))[:10]
            prev["search_queries"] = list(dict.fromkeys(prev["search_queries"] + ev["search_queries"]))[:6]
        else:
            merged.append(ev)
    return merged


def _resolve_span_in_session(
    session: LoadedSession,
    start_line: int,
    end_line: int,
    key_moment_line: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """将 LLM 输出的起止行号精准解析为物理 (bvid, page, start_sec, end_sec) 与原话快照."""
    if not session.lines:
        return None
    lo = session.clamp_line_no(min(start_line, end_line))
    hi = session.clamp_line_no(max(start_line, end_line))

    span_lines = [session.line_map[i] for i in range(lo, hi + 1) if i in session.line_map]
    if not span_lines:
        return None

    # 如果区间不小心跨越分 P，自动对齐到占行最多的那个分 P，避免物理时间戳错乱
    part_counts: Dict[Tuple[str, int], int] = {}
    for ln in span_lines:
        k = (ln.bvid, ln.page)
        part_counts[k] = part_counts.get(k, 0) + 1
    primary_part = max(part_counts.items(), key=lambda kv: kv[1])[0]
    aligned = [ln for ln in span_lines if (ln.bvid, ln.page) == primary_part]
    if not aligned:
        return None

    first_ln = aligned[0]
    last_ln = aligned[-1]

    key_sec: Optional[float] = None
    if key_moment_line is not None:
        kln = session.get_line(session.clamp_line_no(key_moment_line))
        if kln and (kln.bvid, kln.page) == primary_part:
            key_sec = kln.start_sec

    # 抽取最多 5 句代表性原话做快照
    step = max(1, len(aligned) // 5)
    quotes = [
        f"[{format_sec(ln.start_sec)}] {ln.content}"
        for ln in aligned[::step][:5]
    ]
    excerpt = " / ".join(ln.content for ln in aligned[:6])[:320]

    return {
        "bvid": first_ln.bvid,
        "page": first_ln.page,
        "part_label": first_ln.part_label,
        "start_sec": round(first_ln.start_sec, 2),
        "end_sec": round(last_ln.end_sec, 2),
        "key_moment_sec": round(key_sec, 2) if key_sec is not None else None,
        "start_line": first_ln.line_no,
        "end_line": last_ln.line_no,
        "subtitle_id_start": first_ln.subtitle_id,
        "subtitle_id_end": last_ln.subtitle_id,
        "key_quotes": quotes,
        "excerpt": excerpt,
        "bilibili_url": build_bilibili_jump_url(first_ln.bvid, first_ln.page, max(0.0, first_ln.start_sec - 2.0)),
    }


def _safe_int(val: Any, default: int, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    try:
        n = int(round(float(val)))
    except (TypeError, ValueError):
        n = default
    if lo is not None:
        n = max(lo, n)
    if hi is not None:
        n = min(hi, n)
    return n


def _clean_queries(raw_queries: Sequence[Any]) -> List[str]:
    out: List[str] = []
    seen = set()
    for item in raw_queries:
        q = str(item or "").strip()
        if len(q) < 2 or len(q) > 20:
            continue
        if q in _GENERIC_STOP_QUERIES:
            continue
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out


@dataclass
class PipelineReport:
    session_id: str
    up_name: str
    live_date: str
    session_title: str
    line_count: int
    event_count: int
    pick_count: int
    link_count: int
    total_cost_usd: float


class ClipPipeline:
    """四步切片选题分析管线."""

    def __init__(
        self,
        settings: Settings,
        source_db: SourceCorpusDB,
        studio_db: StudioDB,
        llm: LLMBackend,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.settings = settings
        self.source_db = source_db
        self.studio_db = studio_db
        self.llm = llm
        self.progress_cb = progress_cb or (lambda msg: None)

    def _log(self, msg: str) -> None:
        self.progress_cb(msg)

    def analyze_session(
        self,
        session_id: str,
        skip_links: bool = False,
        reuse_events: bool = False,
    ) -> PipelineReport:
        self.studio_db.init_db()
        session = self.source_db.load_session(session_id)
        summary = session.summary

        existing_events = self.studio_db.list_events(session_id) if reuse_events else []

        self._log(
            f"[Step 1] 已加载场次 {session_id}（{summary.up_name} · {summary.live_date} · "
            f"{summary.session_title}），共 {summary.part_count} 分P / {summary.total_lines} 条字幕"
        )
        self.studio_db.mark_session_running(
            session_id=session_id,
            up_name=summary.up_name,
            live_date=summary.live_date,
            live_start_time=summary.live_start_time,
            session_title=summary.session_title,
            scene_type=summary.scene_type,
            part_count=summary.part_count,
            total_duration_sec=summary.total_duration_sec,
            line_count=summary.total_lines,
        )

        total_cost = 0.0
        try:
            if existing_events:
                events = existing_events
                self._log(f"[Step 2] 复用已落盘的 {len(events)} 个事件检查点（零额外费用）")
            else:
                events, seg_cost = self._step2_segment_events(session)
                total_cost += seg_cost
                self.studio_db.save_session_events(session_id, events)
                self._log(f"[Step 2] 全场事件切分完成并落盘：共 {len(events)} 个事件（累计费用 ${total_cost:.5f}）")

            picks, pick_cost = self._step3_select_picks(session, events)
            total_cost += pick_cost
            self._log(f"[Step 3] 高光精选完成：共 {len(picks)} 张选题卡（累计费用 ${total_cost:.5f}）")

            link_total = 0
            if not skip_links and picks:
                link_cost = self._step4_attach_related_links(session, picks)
                total_cost += link_cost
                link_total = sum(len(p.get("related_links", [])) for p in picks)
                self._log(
                    f"[Step 4] 全团 5 年历史关联核验完成：共确认 {link_total} 条相关推荐（总费用 ${total_cost:.5f}）"
                )

            self.studio_db.save_session_results(
                session_id=session_id,
                events=events,
                picks=picks,
                total_cost_usd=total_cost,
            )
            return PipelineReport(
                session_id=session_id,
                up_name=summary.up_name,
                live_date=summary.live_date,
                session_title=summary.session_title,
                line_count=summary.total_lines,
                event_count=len(events),
                pick_count=len(picks),
                link_count=link_total,
                total_cost_usd=round(total_cost, 6),
            )
        except Exception as exc:
            self.studio_db.mark_session_failed(session_id, str(exc))
            raise

    def _step2_segment_events(self, session: LoadedSession) -> Tuple[List[Dict[str, Any]], float]:
        lines = session.lines
        if not lines:
            return [], 0.0

        win_size = max(40, self.settings.window_lines)
        overlap = max(0, min(self.settings.window_overlap, win_size // 3))
        step = max(1, win_size - overlap)

        windows: List[List[SubtitleLine]] = []
        idx = 0
        while idx < len(lines):
            chunk = lines[idx : idx + win_size]
            if chunk:
                windows.append(chunk)
            if idx + win_size >= len(lines):
                break
            idx += step

        raw_events: List[Dict[str, Any]] = []
        cost_sum = 0.0
        seg_model_used = self.settings.stage_config("segment").model

        def _process_window(w_idx: int, chunk: List[SubtitleLine]) -> Tuple[int, List[Dict[str, Any]], float, str]:
            min_l = chunk[0].line_no
            max_l = chunk[-1].line_no
            self._log(f"  · 切分窗口 {w_idx}/{len(windows)} (L{min_l}~L{max_l})...")
            user_prompt = build_segment_user_prompt(
                up_name=session.summary.up_name,
                live_date=session.summary.live_date,
                session_title=session.summary.session_title,
                window_index=w_idx,
                total_windows=len(windows),
                min_line=min_l,
                max_line=max_l,
                transcript_block=format_transcript_lines(chunk, session.summary.up_name),
            )
            data, call_res = self.llm.chat_json(
                stage="segment",
                system_prompt=SEGMENT_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                session_id=session.summary.session_id,
            )
            items = data.get("events", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
            win_events: List[Dict[str, Any]] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    s_line = int(item["start_line"])
                    e_line = int(item["end_line"])
                except (KeyError, TypeError, ValueError):
                    continue
                if e_line < min_l or s_line > max_l:
                    continue
                s_line = max(min_l, min(max_l, s_line))
                e_line = max(s_line, min(max_l, e_line))
                title = str(item.get("title") or "").strip()
                summary_txt = str(item.get("summary") or "").strip()
                if not title or not summary_txt:
                    continue
                win_events.append(
                    {
                        "start_line": s_line,
                        "end_line": e_line,
                        "title": title[:60],
                        "summary": summary_txt[:400],
                        "mood_tags": [str(x).strip() for x in (item.get("mood_tags") or []) if str(x).strip()][:5],
                        "entities": [str(x).strip() for x in (item.get("entities") or []) if str(x).strip()][:8],
                        "search_queries": _clean_queries(item.get("search_queries") or []),
                        "potential_score": _safe_int(item.get("potential_score"), 2, 1, 5),
                        "has_callback_potential": bool(item.get("has_callback_potential")),
                    }
                )
            return w_idx, win_events, call_res.cost_usd, call_res.model

        workers = max(1, min(self.settings.segment_workers, len(windows)))
        if workers == 1:
            results = [_process_window(i, ch) for i, ch in enumerate(windows, start=1)]
        else:
            results = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(_process_window, i, ch): i for i, ch in enumerate(windows, start=1)}
                for fut in as_completed(futs):
                    results.append(fut.result())
            results.sort(key=lambda r: r[0])

        for _w_idx, win_events, w_cost, w_model in results:
            raw_events.extend(win_events)
            cost_sum += w_cost
            seg_model_used = w_model

        merged = _merge_overlapping_events(raw_events)
        resolved_events: List[Dict[str, Any]] = []
        for idx_ev, ev in enumerate(merged, start=1):
            span = _resolve_span_in_session(session, ev["start_line"], ev["end_line"])
            if not span:
                continue
            resolved_events.append(
                {
                    "event_index": idx_ev,
                    "title": ev["title"],
                    "summary": ev["summary"],
                    "up_name": session.summary.up_name,
                    "live_date": session.summary.live_date,
                    "bvid": span["bvid"],
                    "page": span["page"],
                    "part_label": span["part_label"],
                    "start_sec": span["start_sec"],
                    "end_sec": span["end_sec"],
                    "start_line": span["start_line"],
                    "end_line": span["end_line"],
                    "mood_tags": ev["mood_tags"],
                    "entities": ev["entities"],
                    "search_queries": ev["search_queries"],
                    "potential_score": ev["potential_score"],
                    "has_callback_potential": ev["has_callback_potential"],
                    "transcript_excerpt": span["excerpt"],
                    "bilibili_url": span["bilibili_url"],
                    "model_name": seg_model_used,
                }
            )
        return resolved_events, cost_sum

    def _step3_select_picks(
        self,
        session: LoadedSession,
        events: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], float]:
        if not events:
            return [], 0.0

        # 全场事件目录
        timeline_lines = []
        for ev in events:
            tags = ",".join(ev.get("mood_tags") or [])
            timeline_lines.append(
                f"E{ev['event_index']} [{ev['part_label']} {format_sec(ev['start_sec'])}-{format_sec(ev['end_sec'])} | "
                f"L{ev['start_line']}-L{ev['end_line']} | 潜力:{ev['potential_score']}/5] "
                f"{ev['title']}（{tags}）：{ev['summary']}"
            )

        # 挑选高潜力事件附完整原字幕（优先 score>=3 或有呼应潜力，控制总字数防止超长）
        ranked = sorted(
            events,
            key=lambda e: (e["potential_score"], 1 if e["has_callback_potential"] else 0, -e["event_index"]),
            reverse=True,
        )
        chosen_events = [e for e in ranked if e["potential_score"] >= 3][:14]
        if not chosen_events:
            chosen_events = ranked[:6]
        chosen_events.sort(key=lambda e: e["event_index"])

        transcript_blocks: List[str] = []
        char_budget = 28_000
        used_chars = 0
        for ev in chosen_events:
            # 前后各多附 4 行上下文，方便模型精准找齐铺垫与收尾
            lo = session.clamp_line_no(ev["start_line"] - 4)
            hi = session.clamp_line_no(ev["end_line"] + 4)
            chunk = [session.line_map[i] for i in range(lo, hi + 1) if i in session.line_map]
            block = (
                f"--- E{ev['event_index']} {ev['title']} ({ev['part_label']} {format_sec(ev['start_sec'])}) ---\n"
                + format_transcript_lines(chunk, session.summary.up_name)
            )
            if used_chars + len(block) > char_budget and transcript_blocks:
                break
            transcript_blocks.append(block)
            used_chars += len(block)

        user_prompt = build_pick_user_prompt(
            up_name=session.summary.up_name,
            live_date=session.summary.live_date,
            session_title=session.summary.session_title,
            max_picks=self.settings.max_picks_per_session,
            event_timeline_text="\n".join(timeline_lines),
            candidate_transcripts_text="\n\n".join(transcript_blocks),
        )
        data, call_res = self.llm.chat_json(
            stage="pick",
            system_prompt=PICK_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            session_id=session.summary.session_id,
        )

        raw_picks = data.get("picks", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        resolved_picks: List[Dict[str, Any]] = []

        for item in raw_picks[: self.settings.max_picks_per_session]:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            why = str(item.get("why_interesting") or "").strip()
            raw_segs = item.get("segments") or []
            if not title or not why or not isinstance(raw_segs, list):
                continue

            segments: List[Dict[str, Any]] = []
            for s_idx, seg in enumerate(raw_segs, start=1):
                if not isinstance(seg, dict):
                    continue
                try:
                    s_line = int(seg["start_line"])
                    e_line = int(seg["end_line"])
                except (KeyError, TypeError, ValueError):
                    continue
                km_line = seg.get("key_moment_line")
                try:
                    km_int = int(km_line) if km_line is not None else None
                except (TypeError, ValueError):
                    km_int = None

                span = _resolve_span_in_session(session, s_line, e_line, km_int)
                if not span:
                    continue
                segments.append(
                    {
                        "segment_order": s_idx,
                        "role": str(seg.get("role") or "主片段").strip()[:16],
                        "bvid": span["bvid"],
                        "page": span["page"],
                        "part_label": span["part_label"],
                        "start_sec": span["start_sec"],
                        "end_sec": span["end_sec"],
                        "key_moment_sec": span["key_moment_sec"],
                        "start_line": span["start_line"],
                        "end_line": span["end_line"],
                        "subtitle_id_start": span["subtitle_id_start"],
                        "subtitle_id_end": span["subtitle_id_end"],
                        "key_quotes": span["key_quotes"],
                        "edit_tip": str(seg.get("edit_tip") or "").strip()[:300],
                        "bilibili_url": span["bilibili_url"],
                    }
                )
            if not segments:
                continue

            editing_notes = item.get("editing_notes") if isinstance(item.get("editing_notes"), dict) else {}
            queries = _clean_queries(item.get("search_queries") or [])
            # 如果模型没给足检索词，从覆盖到的事件里补一点
            if len(queries) < 2:
                seg_lines = {(s["start_line"], s["end_line"]) for s in segments}
                for ev in events:
                    for slo, shi in seg_lines:
                        if ev["start_line"] <= shi and ev["end_line"] >= slo:
                            queries.extend(ev.get("search_queries") or [])
                queries = _clean_queries(queries)[:6]

            resolved_picks.append(
                {
                    "up_name": session.summary.up_name,
                    "live_date": session.summary.live_date,
                    "session_title": session.summary.session_title,
                    "title": title[:80],
                    "category": str(item.get("category") or "日常高光").strip()[:24],
                    "rating": _safe_int(item.get("rating"), 3, 1, 5),
                    "confidence": str(item.get("confidence") or "medium").strip().lower(),
                    "why_interesting": why[:600],
                    "editing_notes": {
                        "hook": str(editing_notes.get("hook") or "").strip(),
                        "pacing": str(editing_notes.get("pacing") or "").strip(),
                        "story_structures": [
                            str(x).strip()
                            for x in (editing_notes.get("story_structures") or [])
                            if str(x).strip()
                        ][:3],
                        "cautions": str(editing_notes.get("cautions") or "").strip(),
                    },
                    "needs_video_review": bool(item.get("needs_video_review")),
                    "video_review_reason": str(item.get("video_review_reason") or "").strip()[:240],
                    "search_queries": queries[:6],
                    "segments": segments,
                    "related_links": [],
                    "model_name": call_res.model,
                }
            )

        return resolved_picks, call_res.cost_usd

    def _step4_attach_related_links(
        self,
        session: LoadedSession,
        picks: List[Dict[str, Any]],
    ) -> float:
        total_cost = 0.0
        max_candidates = max(4, self.settings.max_link_candidates)

        for p_idx, pick in enumerate(picks, start=1):
            queries = pick.get("search_queries") or []
            if not queries:
                continue

            self._log(f"  · 正在为选题 #{p_idx}「{pick['title']}」检索全团 5 年历史关联（线索: {', '.join(queries[:4])}）...")
            candidates = self._recall_history_candidates(
                queries=queries,
                exclude_session_id=session.summary.session_id,
                max_candidates=max_candidates,
            )
            if not candidates:
                continue

            cand_map: Dict[str, Dict[str, Any]] = {}
            blocks: List[str] = []
            for c_idx, cand in enumerate(candidates, start=1):
                cid = f"C{c_idx}"
                cand_map[cid] = cand
                ctx_txt = "\n".join(
                    f"  [{ln['time_str']}] {ln['content']}"
                    for ln in cand["context_lines"][:22]
                )
                blocks.append(
                    f"[{cid}] 成员：{cand['up_name']} | 日期：{cand['live_date']} | "
                    f"标题：{cand['session_title'] or '无'} | 命中词：{cand['query_used']}\n{ctx_txt}"
                )

            pick_quotes: List[str] = []
            for seg in pick.get("segments", []):
                pick_quotes.extend(seg.get("key_quotes") or [])

            user_prompt = build_link_user_prompt(
                pick_up_name=pick["up_name"],
                pick_date=pick["live_date"],
                pick_title=pick["title"],
                pick_why=pick["why_interesting"],
                pick_quotes=pick_quotes,
                candidates_block="\n\n".join(blocks),
            )
            data, call_res = self.llm.chat_json(
                stage="link",
                system_prompt=LINK_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                session_id=session.summary.session_id,
            )
            total_cost += call_res.cost_usd

            raw_links = data.get("links", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
            verified: List[Dict[str, Any]] = []
            seen_cids = set()
            for item in raw_links[:4]:
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("candidate_id") or "").strip().upper()
                if cid not in cand_map or cid in seen_cids:
                    continue
                seen_cids.add(cid)
                cand = cand_map[cid]
                reason = str(item.get("reason") or "").strip()
                if not reason:
                    continue
                verified.append(
                    {
                        "relation_type": str(item.get("relation_type") or "同话题对比").strip()[:16],
                        "target_session_id": cand["session_id"],
                        "target_up_name": cand["up_name"],
                        "target_live_date": cand["live_date"],
                        "target_session_title": cand["session_title"],
                        "bvid": cand["bvid"],
                        "page": cand["page"],
                        "start_sec": cand["start_sec"],
                        "end_sec": cand["end_sec"],
                        "bilibili_url": cand["bilibili_url"],
                        "evidence_quote": str(item.get("evidence_quote") or cand["matched_content"]).strip()[:240],
                        "reason": reason[:400],
                        "confidence": str(item.get("confidence") or "medium").strip().lower(),
                        "source_channel": cand["source_channel"],
                        "query_used": cand["query_used"],
                        "verified_by_model": call_res.model,
                    }
                )
            pick["related_links"] = verified

        return total_cost

    def _recall_history_candidates(
        self,
        *,
        queries: Sequence[str],
        exclude_session_id: str,
        max_candidates: int,
    ) -> List[Dict[str, Any]]:
        """双路历史召回：路 A 全团 5 年 FTS5；路 B 本库已沉淀事件表."""
        pool: List[Dict[str, Any]] = []
        seen_spots: List[Tuple[str, int, float]] = []

        def _is_dup(bvid: str, page: int, start_sec: float) -> bool:
            return any(b == bvid and p == page and abs(s - start_sec) <= 60.0 for b, p, s in seen_spots)

        # 路 B：优先检查本库已沉淀历史事件（若有）
        for ev in self.studio_db.search_studio_events(queries, exclude_session_id=exclude_session_id, limit=4):
            if _is_dup(ev["bvid"], ev["page"], ev["start_sec"]):
                continue
            seen_spots.append((ev["bvid"], int(ev["page"]), float(ev["start_sec"])))
            ctx = self.source_db.get_context_window(
                ev["bvid"], int(ev["page"]), float(ev["start_sec"]), float(ev["end_sec"]), pad_sec=10.0, max_lines=25
            )
            pool.append(
                {
                    "session_id": ev["session_id"],
                    "up_name": ev["up_name"],
                    "live_date": ev["live_date"],
                    "session_title": ev["title"],
                    "bvid": ev["bvid"],
                    "page": int(ev["page"]),
                    "start_sec": float(ev["start_sec"]),
                    "end_sec": float(ev["end_sec"]),
                    "matched_content": ev["summary"],
                    "query_used": ev.get("query_used", ""),
                    "bilibili_url": ev.get("bilibili_url")
                    or build_bilibili_jump_url(ev["bvid"], int(ev["page"]), max(0.0, float(ev["start_sec"]) - 3.0)),
                    "context_lines": ctx,
                    "source_channel": "studio_event",
                }
            )

        # 路 A：全团 5 年 FTS5 精确/词组检索（每条线索均分名额，兼顾不同成员与年份）
        per_query_cap = max(2, (max_candidates + len(queries) - 1) // max(1, len(queries)))
        for q in queries[:6]:
            hits: List[FtsCandidate] = self.source_db.search_fts_candidates(
                query_text=q,
                exclude_session_id=exclude_session_id,
                up_names=None,  # 全团四人全量检索
                max_hits=per_query_cap + 2,
            )
            added_for_q = 0
            for h in hits:
                if _is_dup(h.bvid, h.page, h.start_sec):
                    continue
                seen_spots.append((h.bvid, h.page, h.start_sec))
                pool.append(
                    {
                        "session_id": h.session_id,
                        "up_name": h.up_name,
                        "live_date": h.live_date,
                        "session_title": h.session_title,
                        "bvid": h.bvid,
                        "page": h.page,
                        "start_sec": h.start_sec,
                        "end_sec": h.end_sec,
                        "matched_content": h.matched_content,
                        "query_used": h.query_used,
                        "bilibili_url": h.bilibili_url,
                        "context_lines": h.context_lines,
                        "source_channel": "fts5",
                    }
                )
                added_for_q += 1
                if added_for_q >= per_query_cap or len(pool) >= max_candidates:
                    break
            if len(pool) >= max_candidates:
                break

        return pool[:max_candidates]

    def export_t3_review_packet(self, session_id: str, output_path: Path) -> Path:
        """导出可供 T3 内 Google/GPT 订阅直接精审的 Markdown 上下文包."""
        session = self.source_db.load_session(session_id)
        events = self.studio_db.list_events(session_id)
        picks = self.studio_db.list_picks(session_id=session_id)

        lines = [
            f"# T3 精审包 · {session.summary.up_name} · {session.summary.live_date} · {session.summary.session_title}",
            "",
            f"- 场次 ID：`{session_id}` | 分 P 数：{session.summary.part_count} | 总字幕：{session.summary.total_lines} 条",
            f"- 已有事件数：{len(events)} | 已有选题卡数：{len(picks)}",
            "",
            "## 一、全场事件时间轴",
            "",
        ]
        if events:
            for ev in events:
                lines.append(
                    f"- **E{ev['event_index']}** [{ev['part_label']} {format_sec(ev['start_sec'])}–{format_sec(ev['end_sec'])}]"
                    f"（潜力 {ev['potential_score']}/5）**{ev['title']}**：{ev['summary']}"
                )
        else:
            lines.append("（本场尚未跑过 Step 2 事件切分，下方附前 250 行字幕预览）")
            lines.append("")
            lines.append("```text")
            lines.append(format_transcript_lines(session.lines[:250], session.summary.up_name))
            lines.append("```")

        if picks:
            lines.extend(["", "## 二、当前初筛选题卡", ""])
            for pk in picks:
                lines.append(f"### [{pk['category']}] {pk['title']}（评分 {pk['rating']}/5）")
                lines.append(f"- 推荐理由：{pk['why_interesting']}")
                for seg in pk["segments"]:
                    lines.append(
                        f"  - [{seg['role']}] {seg['part_label']} {format_sec(seg['start_sec'])}–{format_sec(seg['end_sec'])} "
                        f"{seg['bilibili_url']}"
                    )
                if pk["related_links"]:
                    lines.append("  - 已关联历史片段：")
                    for lk in pk["related_links"]:
                        lines.append(
                            f"    - [{lk['relation_type']}] {lk['target_up_name']} {lk['target_live_date']}：{lk['reason']}"
                        )
                lines.append("")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return output_path
