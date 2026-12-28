"""只读访问 SiXiWanZi-Database (sixiwanzi_subtitles.db) 与全团 FTS5 检索."""

from __future__ import annotations

import re
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import quote

# 与 SiXiWanZi-Database/sixiwanzi_corpus/tokenizer.py 保持完全一致
_TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]|[A-Za-z0-9]+"
)


def tokenize_list(text: str) -> List[str]:
    if not text:
        return []
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


def build_fts_query(raw_query: str) -> str:
    """将中文/中英混排查询安全转换为 subtitles_fts 的 MATCH 表达式."""
    if not raw_query or not raw_query.strip():
        return ""
    clauses: List[str] = []
    for part in raw_query.strip().split():
        tokens = tokenize_list(part)
        if not tokens:
            continue
        phrase = " ".join(tokens).replace('"', '""')
        clauses.append(f'"{phrase}"')
    return " AND ".join(clauses)


def is_oss_bvid(bvid: str) -> bool:
    return str(bvid or "").upper().startswith("OSS")


def build_bilibili_jump_url(bvid: str, page: int, start_sec: float) -> str:
    """生成带精确时间戳的 B 站空降链接."""
    if not bvid or is_oss_bvid(bvid):
        return ""
    sec = max(0, int(start_sec))
    if page and int(page) > 1:
        return f"https://www.bilibili.com/video/{bvid}/?p={int(page)}&t={sec}"
    return f"https://www.bilibili.com/video/{bvid}/?t={sec}"


def format_sec(sec: float) -> str:
    total = max(0, int(round(sec)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def compute_part_labels(parts: Sequence[Dict[str, Any]]) -> List[str]:
    sources: Dict[str, Dict[str, Any]] = {}
    for p in parts:
        bv = str(p.get("bvid") or "")
        if bv not in sources:
            m = re.search(r" (\d{2}):\d{2}:\d{2}$", str(p.get("part_start_time") or "").strip())
            hour = int(m.group(1)) if m else None
            sources[bv] = {"order": len(sources) + 1, "hour": hour, "count": 0}
        sources[bv]["count"] += 1

    hours = [info["hour"] for info in sources.values()]
    distinct_hours = (None not in hours) and (len(set(hours)) == len(hours))

    labels: List[str] = []
    for p in parts:
        bv = str(p.get("bvid") or "")
        page = int(p.get("page") or 1)
        if len(sources) <= 1:
            labels.append(f"P{page}")
            continue
        info = sources[bv]
        prefix = f"{info['hour']}点场" if distinct_hours else f"第{info['order']}段"
        labels.append(f"{prefix}·P{page}" if info["count"] > 1 else prefix)
    return labels


@dataclass
class SessionSummary:
    session_id: str
    up_name: str
    live_date: str
    live_start_time: str
    session_title: str
    scene_type: str
    part_count: int
    total_duration_sec: int
    total_lines: int
    bvids: List[str] = field(default_factory=list)


@dataclass
class SessionPart:
    segment_order: int
    bvid: str
    page: int
    part_label: str
    duration_sec: int
    line_count: int
    source_type: str
    part_start_time: str


@dataclass
class SubtitleLine:
    line_no: int
    subtitle_id: int
    bvid: str
    page: int
    part_label: str
    start_sec: float
    end_sec: float
    gap_before_sec: float
    content: str
    speaker_label: str
    speaker_name: str
    speaker_sim: Optional[float]


@dataclass
class LoadedSession:
    summary: SessionSummary
    parts: List[SessionPart]
    lines: List[SubtitleLine]
    line_map: Dict[int, SubtitleLine] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.line_map:
            self.line_map = {ln.line_no: ln for ln in self.lines}

    def get_line(self, line_no: int) -> Optional[SubtitleLine]:
        return self.line_map.get(line_no)

    def clamp_line_no(self, line_no: int) -> int:
        if not self.lines:
            return 1
        return max(1, min(len(self.lines), int(line_no)))


@dataclass
class FtsCandidate:
    subtitle_id: int
    session_id: str
    up_name: str
    live_date: str
    session_title: str
    bvid: str
    page: int
    start_sec: float
    end_sec: float
    matched_content: str
    query_used: str
    bilibili_url: str
    context_lines: List[Dict[str, Any]] = field(default_factory=list)


class SourceCorpusDB:
    """strictly read-only adapter for sixiwanzi_subtitles.db."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def exists(self) -> bool:
        return self.db_path.exists()

    @contextmanager
    def _connect(self, timeout_sec: float = 0.0) -> Iterator[sqlite3.Connection]:
        if not self.db_path.exists():
            raise FileNotFoundError(f"找不到只读主库文件: {self.db_path}")
        uri_path = quote(self.db_path.resolve().as_posix(), safe="/:")
        conn = sqlite3.connect(f"file:{uri_path}?mode=ro", uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        if timeout_sec > 0:
            deadline = time.monotonic() + timeout_sec

            def _check() -> int:
                return 1 if time.monotonic() >= deadline else 0

            conn.set_progress_handler(_check, 10_000)
        try:
            yield conn
        finally:
            try:
                conn.set_progress_handler(None, 0)
            except sqlite3.Error:
                pass
            conn.close()

    def get_corpus_overview(self) -> Dict[str, Any]:
        with self._connect() as conn:
            members = [
                {"up_name": r["up_name"], "sessions": r["cnt"]}
                for r in conn.execute(
                    "SELECT up_name, COUNT(*) AS cnt FROM live_sessions GROUP BY up_name ORDER BY cnt DESC"
                )
            ]
            date_row = conn.execute(
                "SELECT MIN(live_date) AS min_date, MAX(live_date) AS max_date FROM live_sessions"
            ).fetchone()
            return {
                "db_path": str(self.db_path),
                "members": members,
                "total_sessions": sum(m["sessions"] for m in members),
                "min_date": date_row["min_date"] if date_row else "",
                "max_date": date_row["max_date"] if date_row else "",
            }

    def list_sessions(
        self,
        member: Optional[str] = None,
        limit: int = 30,
        offset: int = 0,
        scene_type: Optional[str] = None,
        min_lines: int = 20,
    ) -> List[SessionSummary]:
        where = ["m.subtitle_status = 'ok'"]
        params: List[Any] = []
        if member:
            where.append("m.up_name = ?")
            params.append(member)
        if scene_type:
            where.append("m.scene_type = ?")
            params.append(scene_type)

        sql = f"""
            SELECT m.session_id,
                   m.up_name,
                   m.live_date,
                   m.live_start_time,
                   m.session_title,
                   m.scene_type,
                   COUNT(*) AS part_count,
                   COALESCE(SUM(m.duration_sec), 0) AS total_duration_sec,
                   COALESCE(SUM(m.line_count), 0) AS total_lines,
                   GROUP_CONCAT(DISTINCT m.bvid) AS bvids
              FROM v_session_manifest AS m
             WHERE {' AND '.join(where)}
             GROUP BY m.session_id
            HAVING total_lines >= ?
             ORDER BY m.live_date DESC, m.live_start_time DESC
             LIMIT ? OFFSET ?
        """
        params.extend([min_lines, limit, offset])
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        results: List[SessionSummary] = []
        for r in rows:
            bvids = [b for b in str(r["bvids"] or "").split(",") if b]
            results.append(
                SessionSummary(
                    session_id=r["session_id"],
                    up_name=r["up_name"],
                    live_date=r["live_date"],
                    live_start_time=r["live_start_time"],
                    session_title=r["session_title"] or "",
                    scene_type=r["scene_type"] or "unknown",
                    part_count=int(r["part_count"]),
                    total_duration_sec=int(r["total_duration_sec"]),
                    total_lines=int(r["total_lines"]),
                    bvids=bvids,
                )
            )
        return results

    def load_session(self, session_id: str) -> LoadedSession:
        with self._connect() as conn:
            part_rows = conn.execute(
                """
                SELECT session_id, up_name, live_date, live_start_time,
                       session_title, scene_type, segment_order, bvid, page,
                       duration_sec, source_type, part_start_time, subtitle_status, line_count
                  FROM v_session_manifest
                 WHERE session_id = ?
                 ORDER BY segment_order ASC, page ASC
                """,
                (session_id,),
            ).fetchall()
            if not part_rows:
                raise KeyError(f"主库中未找到场次: {session_id}")

            part_dicts = [dict(r) for r in part_rows]
            labels = compute_part_labels(part_dicts)
            parts: List[SessionPart] = []
            lines: List[SubtitleLine] = []
            line_no = 0

            for p_row, label in zip(part_dicts, labels):
                parts.append(
                    SessionPart(
                        segment_order=int(p_row["segment_order"]),
                        bvid=p_row["bvid"],
                        page=int(p_row["page"]),
                        part_label=label,
                        duration_sec=int(p_row["duration_sec"] or 0),
                        line_count=int(p_row["line_count"] or 0),
                        source_type=p_row["source_type"] or "official",
                        part_start_time=p_row["part_start_time"] or "",
                    )
                )
                sub_rows = conn.execute(
                    """
                    SELECT id, bvid, page, start_sec, end_sec, content,
                           speaker_label, speaker_name, speaker_sim
                      FROM subtitles
                     WHERE bvid = ? AND page = ? AND is_visible = 1
                     ORDER BY start_sec ASC, id ASC
                    """,
                    (p_row["bvid"], int(p_row["page"])),
                ).fetchall()
                prev_end: Optional[float] = None
                for sr in sub_rows:
                    text = str(sr["content"] or "").strip()
                    if not text:
                        continue
                    line_no += 1
                    start_s = float(sr["start_sec"])
                    end_s = float(sr["end_sec"])
                    gap = max(0.0, start_s - prev_end) if prev_end is not None else 0.0
                    prev_end = end_s
                    lines.append(
                        SubtitleLine(
                            line_no=line_no,
                            subtitle_id=int(sr["id"]),
                            bvid=sr["bvid"],
                            page=int(sr["page"]),
                            part_label=label,
                            start_sec=start_s,
                            end_sec=end_s,
                            gap_before_sec=round(gap, 2),
                            content=text,
                            speaker_label=str(sr["speaker_label"] or "unknown"),
                            speaker_name=str(sr["speaker_name"] or ""),
                            speaker_sim=float(sr["speaker_sim"]) if sr["speaker_sim"] is not None else None,
                        )
                    )

            first = part_dicts[0]
            bvids = list(dict.fromkeys(p.bvid for p in parts))
            summary = SessionSummary(
                session_id=session_id,
                up_name=first["up_name"],
                live_date=first["live_date"],
                live_start_time=first["live_start_time"] or "",
                session_title=first["session_title"] or "",
                scene_type=first["scene_type"] or "unknown",
                part_count=len(parts),
                total_duration_sec=sum(p.duration_sec for p in parts),
                total_lines=len(lines),
                bvids=bvids,
            )
            return LoadedSession(summary=summary, parts=parts, lines=lines)

    def get_context_window(
        self,
        bvid: str,
        page: int,
        start_sec: float,
        end_sec: float,
        pad_sec: float = 30.0,
        max_lines: int = 160,
    ) -> List[Dict[str, Any]]:
        lo = max(0.0, float(start_sec) - pad_sec)
        hi = float(end_sec) + pad_sec
        with self._connect(timeout_sec=5.0) as conn:
            rows = conn.execute(
                """
                SELECT id, start_sec, end_sec, content, speaker_label, speaker_name, speaker_sim
                  FROM subtitles
                 WHERE bvid = ? AND page = ? AND is_visible = 1
                   AND start_sec >= ? AND start_sec <= ?
                 ORDER BY start_sec ASC, id ASC
                 LIMIT ?
                """,
                (bvid, int(page), lo, hi, max_lines),
            ).fetchall()
        return [
            {
                "subtitle_id": int(r["id"]),
                "start_sec": float(r["start_sec"]),
                "end_sec": float(r["end_sec"]),
                "time_str": format_sec(float(r["start_sec"])),
                "content": r["content"],
                "speaker_label": r["speaker_label"] or "unknown",
                "speaker_name": r["speaker_name"] or "",
                "in_range": (float(r["start_sec"]) >= float(start_sec) - 0.5 and float(r["start_sec"]) <= float(end_sec) + 0.5),
            }
            for r in rows
        ]

    def search_fts_candidates(
        self,
        query_text: str,
        exclude_session_id: Optional[str] = None,
        up_names: Optional[Sequence[str]] = None,
        max_hits: int = 12,
        cluster_gap_sec: float = 60.0,
        timeout_sec: float = 8.0,
    ) -> List[FtsCandidate]:
        """在全团 5 年字幕 FTS5 索引中高速召回候选片段并按时间聚类去重."""
        fts_expr = build_fts_query(query_text)
        if not fts_expr:
            return []

        where = ["subtitles_fts MATCH ?", "s.is_visible = 1"]
        params: List[Any] = [fts_expr]
        if up_names:
            placeholders = ",".join("?" for _ in up_names)
            where.append(f"s.up_name IN ({placeholders})")
            params.extend(up_names)

        # 多抓一些原始命中以便去重聚类、排除本场以及保证多成员多样性
        raw_limit = max(60, max_hits * 8)
        sql = f"""
            SELECT s.id AS subtitle_id,
                   s.up_name,
                   s.bvid,
                   s.page,
                   s.pub_date,
                   s.start_sec,
                   s.end_sec,
                   s.content,
                   COALESCE(m.session_id, s.bvid) AS session_id,
                   COALESCE(ls.live_date, s.pub_date) AS live_date,
                   COALESCE(ls.session_title, '') AS session_title
              FROM subtitles_fts
              JOIN subtitles AS s ON s.id = subtitles_fts.rowid
              LEFT JOIN session_video_segments AS m
                     ON m.bvid = s.bvid AND m.page = s.page
              LEFT JOIN live_sessions AS ls
                     ON ls.session_id = m.session_id
             WHERE {' AND '.join(where)}
             ORDER BY bm25(subtitles_fts), s.pub_date DESC
             LIMIT ?
        """
        params.append(raw_limit)

        try:
            with self._connect(timeout_sec=timeout_sec) as conn:
                rows = conn.execute(sql, params).fetchall()
                clustered: List[FtsCandidate] = []
                seen_clusters: List[Tuple[str, int, float]] = []

                for r in rows:
                    sid = str(r["session_id"] or r["bvid"])
                    if exclude_session_id and sid == exclude_session_id:
                        continue
                    bvid = str(r["bvid"])
                    page = int(r["page"])
                    start_s = float(r["start_sec"])

                    if any(
                        cb == bvid and cp == page and abs(cs - start_s) <= cluster_gap_sec
                        for cb, cp, cs in seen_clusters
                    ):
                        continue
                    seen_clusters.append((bvid, page, start_s))

                    ctx = self._fetch_context_on_conn(conn, bvid, page, start_s, pad_before=25.0, pad_after=35.0)
                    clustered.append(
                        FtsCandidate(
                            subtitle_id=int(r["subtitle_id"]),
                            session_id=sid,
                            up_name=str(r["up_name"]),
                            live_date=str(r["live_date"]),
                            session_title=str(r["session_title"] or ""),
                            bvid=bvid,
                            page=page,
                            start_sec=start_s,
                            end_sec=float(r["end_sec"]),
                            matched_content=str(r["content"]),
                            query_used=query_text,
                            bilibili_url=build_bilibili_jump_url(bvid, page, max(0.0, start_s - 5.0)),
                            context_lines=ctx,
                        )
                    )
                    if len(clustered) >= max_hits:
                        break
                return clustered
        except sqlite3.OperationalError:
            # 极端高频词触发超时熔断时优雅降级返回空，不阻断整场管线
            return []

    @staticmethod
    def _fetch_context_on_conn(
        conn: sqlite3.Connection,
        bvid: str,
        page: int,
        center_sec: float,
        pad_before: float = 25.0,
        pad_after: float = 35.0,
    ) -> List[Dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT start_sec, end_sec, content, speaker_label, speaker_name
              FROM subtitles
             WHERE bvid = ? AND page = ? AND is_visible = 1
               AND start_sec >= ? AND start_sec <= ?
             ORDER BY start_sec ASC, id ASC
             LIMIT 35
            """,
            (bvid, page, max(0.0, center_sec - pad_before), center_sec + pad_after),
        ).fetchall()
        return [
            {
                "start_sec": float(r["start_sec"]),
                "end_sec": float(r["end_sec"]),
                "time_str": format_sec(float(r["start_sec"])),
                "content": str(r["content"]),
                "speaker_label": str(r["speaker_label"] or "unknown"),
                "speaker_name": str(r["speaker_name"] or ""),
            }
            for r in rows
        ]
