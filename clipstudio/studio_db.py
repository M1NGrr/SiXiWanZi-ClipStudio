"""ClipStudio 独立本地 SQLite 存储层 (data/clipstudio.db)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

VALID_PICK_STATUSES = {
    "new",
    "want_clip",
    "saved",
    "collection",
    "pass",
    "bad",
    "used",
}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS analyzed_sessions (
    session_id       TEXT PRIMARY KEY,
    up_name          TEXT NOT NULL,
    live_date        TEXT NOT NULL,
    live_start_time  TEXT NOT NULL DEFAULT '',
    session_title    TEXT NOT NULL DEFAULT '',
    scene_type       TEXT NOT NULL DEFAULT 'unknown',
    part_count       INTEGER NOT NULL DEFAULT 1,
    total_duration_sec INTEGER NOT NULL DEFAULT 0,
    line_count       INTEGER NOT NULL DEFAULT 0,
    event_count      INTEGER NOT NULL DEFAULT 0,
    pick_count       INTEGER NOT NULL DEFAULT 0,
    status           TEXT NOT NULL DEFAULT 'running',
    pipeline_version TEXT NOT NULL DEFAULT 'v1',
    total_cost_usd   REAL NOT NULL DEFAULT 0.0,
    error_message    TEXT NOT NULL DEFAULT '',
    analyzed_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_analyzed_sessions_date
    ON analyzed_sessions (live_date DESC, analyzed_at DESC);

CREATE TABLE IF NOT EXISTS events (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id            TEXT NOT NULL,
    event_index           INTEGER NOT NULL,
    title                 TEXT NOT NULL,
    summary               TEXT NOT NULL,
    up_name               TEXT NOT NULL,
    live_date             TEXT NOT NULL,
    bvid                  TEXT NOT NULL,
    page                  INTEGER NOT NULL DEFAULT 1,
    part_label            TEXT NOT NULL DEFAULT 'P1',
    start_sec             REAL NOT NULL,
    end_sec               REAL NOT NULL,
    start_line            INTEGER NOT NULL,
    end_line              INTEGER NOT NULL,
    mood_tags_json        TEXT NOT NULL DEFAULT '[]',
    entities_json         TEXT NOT NULL DEFAULT '[]',
    search_queries_json   TEXT NOT NULL DEFAULT '[]',
    potential_score       INTEGER NOT NULL DEFAULT 1,
    has_callback_potential INTEGER NOT NULL DEFAULT 0,
    transcript_excerpt    TEXT NOT NULL DEFAULT '',
    bilibili_url          TEXT NOT NULL DEFAULT '',
    model_name            TEXT NOT NULL DEFAULT '',
    created_at            TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES analyzed_sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_events_session
    ON events (session_id, event_index ASC);

CREATE TABLE IF NOT EXISTS picks (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT NOT NULL,
    up_name             TEXT NOT NULL,
    live_date           TEXT NOT NULL,
    session_title       TEXT NOT NULL DEFAULT '',
    title               TEXT NOT NULL,
    category            TEXT NOT NULL DEFAULT '日常高光',
    rating              INTEGER NOT NULL DEFAULT 3,
    confidence          TEXT NOT NULL DEFAULT 'medium',
    why_interesting     TEXT NOT NULL,
    editing_notes_json  TEXT NOT NULL DEFAULT '{}',
    needs_video_review  INTEGER NOT NULL DEFAULT 0,
    video_review_reason TEXT NOT NULL DEFAULT '',
    search_queries_json TEXT NOT NULL DEFAULT '[]',
    status              TEXT NOT NULL DEFAULT 'new',
    user_note           TEXT NOT NULL DEFAULT '',
    model_name          TEXT NOT NULL DEFAULT '',
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES analyzed_sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_picks_session
    ON picks (session_id, rating DESC);

CREATE INDEX IF NOT EXISTS idx_picks_status
    ON picks (status, live_date DESC);

CREATE TABLE IF NOT EXISTS pick_segments (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    pick_id           INTEGER NOT NULL,
    segment_order     INTEGER NOT NULL DEFAULT 1,
    role              TEXT NOT NULL DEFAULT '主片段',
    bvid              TEXT NOT NULL,
    page              INTEGER NOT NULL DEFAULT 1,
    part_label        TEXT NOT NULL DEFAULT 'P1',
    start_sec         REAL NOT NULL,
    end_sec           REAL NOT NULL,
    key_moment_sec    REAL,
    start_line        INTEGER NOT NULL,
    end_line          INTEGER NOT NULL,
    subtitle_id_start INTEGER,
    subtitle_id_end   INTEGER,
    key_quotes_json   TEXT NOT NULL DEFAULT '[]',
    edit_tip          TEXT NOT NULL DEFAULT '',
    bilibili_url      TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (pick_id) REFERENCES picks(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_pick_segments_pick
    ON pick_segments (pick_id, segment_order ASC);

CREATE TABLE IF NOT EXISTS related_links (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    pick_id              INTEGER NOT NULL,
    relation_type        TEXT NOT NULL,
    target_session_id    TEXT NOT NULL DEFAULT '',
    target_up_name       TEXT NOT NULL,
    target_live_date     TEXT NOT NULL,
    target_session_title TEXT NOT NULL DEFAULT '',
    bvid                 TEXT NOT NULL,
    page                 INTEGER NOT NULL DEFAULT 1,
    start_sec            REAL NOT NULL,
    end_sec              REAL NOT NULL,
    bilibili_url         TEXT NOT NULL DEFAULT '',
    evidence_quote       TEXT NOT NULL DEFAULT '',
    reason               TEXT NOT NULL,
    confidence           TEXT NOT NULL DEFAULT 'medium',
    source_channel       TEXT NOT NULL DEFAULT 'fts5',
    query_used           TEXT NOT NULL DEFAULT '',
    verified_by_model    TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (pick_id) REFERENCES picks(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_related_links_pick
    ON related_links (pick_id);

CREATE TABLE IF NOT EXISTS feedback_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    pick_id     INTEGER NOT NULL,
    status      TEXT NOT NULL,
    user_note   TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        TEXT NOT NULL DEFAULT '',
    stage             TEXT NOT NULL,
    model             TEXT NOT NULL,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd          REAL NOT NULL DEFAULT 0.0,
    latency_ms        INTEGER NOT NULL DEFAULT 0,
    status            TEXT NOT NULL DEFAULT 'ok',
    error_message     TEXT NOT NULL DEFAULT '',
    created_at        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_llm_runs_session
    ON llm_runs (session_id, id DESC);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _loads_json(raw: Optional[str], fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return fallback


class StudioDB:
    """ClipStudio 自有状态与选题数据库."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def get_analyzed_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM analyzed_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return dict(row) if row else None

    def mark_session_running(
        self,
        *,
        session_id: str,
        up_name: str,
        live_date: str,
        live_start_time: str,
        session_title: str,
        scene_type: str,
        part_count: int,
        total_duration_sec: int,
        line_count: int,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analyzed_sessions (
                    session_id, up_name, live_date, live_start_time, session_title,
                    scene_type, part_count, total_duration_sec, line_count,
                    status, error_message, analyzed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', '', ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    up_name = excluded.up_name,
                    live_date = excluded.live_date,
                    live_start_time = excluded.live_start_time,
                    session_title = excluded.session_title,
                    scene_type = excluded.scene_type,
                    part_count = excluded.part_count,
                    total_duration_sec = excluded.total_duration_sec,
                    line_count = excluded.line_count,
                    status = 'running',
                    error_message = '',
                    analyzed_at = excluded.analyzed_at
                """,
                (
                    session_id,
                    up_name,
                    live_date,
                    live_start_time,
                    session_title,
                    scene_type,
                    part_count,
                    total_duration_sec,
                    line_count,
                    now,
                ),
            )

    def mark_session_failed(self, session_id: str, error_message: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE analyzed_sessions
                   SET status = 'failed', error_message = ?, analyzed_at = ?
                 WHERE session_id = ?
                """,
                (error_message[:1000], _utc_now(), session_id),
            )

    def save_session_events(self, session_id: str, events: Sequence[Dict[str, Any]]) -> None:
        """Step 2 完成后立即落盘事件表，作为断点检查点，避免 Step 3/4 失败导致重复花钱."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute("DELETE FROM events WHERE session_id = ?", (session_id,))
            for ev in events:
                conn.execute(
                    """
                    INSERT INTO events (
                        session_id, event_index, title, summary, up_name, live_date,
                        bvid, page, part_label, start_sec, end_sec, start_line, end_line,
                        mood_tags_json, entities_json, search_queries_json,
                        potential_score, has_callback_potential, transcript_excerpt,
                        bilibili_url, model_name, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        int(ev["event_index"]),
                        ev["title"],
                        ev["summary"],
                        ev["up_name"],
                        ev["live_date"],
                        ev["bvid"],
                        int(ev["page"]),
                        ev.get("part_label", "P1"),
                        float(ev["start_sec"]),
                        float(ev["end_sec"]),
                        int(ev["start_line"]),
                        int(ev["end_line"]),
                        json.dumps(ev.get("mood_tags", []), ensure_ascii=False),
                        json.dumps(ev.get("entities", []), ensure_ascii=False),
                        json.dumps(ev.get("search_queries", []), ensure_ascii=False),
                        int(ev.get("potential_score", 1)),
                        1 if ev.get("has_callback_potential") else 0,
                        ev.get("transcript_excerpt", ""),
                        ev.get("bilibili_url", ""),
                        ev.get("model_name", ""),
                        now,
                    ),
                )
            conn.execute(
                "UPDATE analyzed_sessions SET event_count = ? WHERE session_id = ?",
                (len(events), session_id),
            )

    def save_session_results(
        self,
        session_id: str,
        events: Sequence[Dict[str, Any]],
        picks: Sequence[Dict[str, Any]],
        total_cost_usd: float,
    ) -> None:
        """原子替换某场次的事件与选题结果（幂等重跑）."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute("DELETE FROM events WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM picks WHERE session_id = ?", (session_id,))

            for ev in events:
                conn.execute(
                    """
                    INSERT INTO events (
                        session_id, event_index, title, summary, up_name, live_date,
                        bvid, page, part_label, start_sec, end_sec, start_line, end_line,
                        mood_tags_json, entities_json, search_queries_json,
                        potential_score, has_callback_potential, transcript_excerpt,
                        bilibili_url, model_name, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        int(ev["event_index"]),
                        ev["title"],
                        ev["summary"],
                        ev["up_name"],
                        ev["live_date"],
                        ev["bvid"],
                        int(ev["page"]),
                        ev.get("part_label", "P1"),
                        float(ev["start_sec"]),
                        float(ev["end_sec"]),
                        int(ev["start_line"]),
                        int(ev["end_line"]),
                        json.dumps(ev.get("mood_tags", []), ensure_ascii=False),
                        json.dumps(ev.get("entities", []), ensure_ascii=False),
                        json.dumps(ev.get("search_queries", []), ensure_ascii=False),
                        int(ev.get("potential_score", 1)),
                        1 if ev.get("has_callback_potential") else 0,
                        ev.get("transcript_excerpt", ""),
                        ev.get("bilibili_url", ""),
                        ev.get("model_name", ""),
                        now,
                    ),
                )

            for pk in picks:
                cur = conn.execute(
                    """
                    INSERT INTO picks (
                        session_id, up_name, live_date, session_title, title,
                        category, rating, confidence, why_interesting,
                        editing_notes_json, needs_video_review, video_review_reason,
                        search_queries_json, status, user_note, model_name,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'new', '', ?, ?, ?)
                    """,
                    (
                        session_id,
                        pk["up_name"],
                        pk["live_date"],
                        pk.get("session_title", ""),
                        pk["title"],
                        pk.get("category", "日常高光"),
                        int(pk.get("rating", 3)),
                        pk.get("confidence", "medium"),
                        pk["why_interesting"],
                        json.dumps(pk.get("editing_notes", {}), ensure_ascii=False),
                        1 if pk.get("needs_video_review") else 0,
                        pk.get("video_review_reason", ""),
                        json.dumps(pk.get("search_queries", []), ensure_ascii=False),
                        pk.get("model_name", ""),
                        now,
                        now,
                    ),
                )
                pick_id = int(cur.lastrowid)

                for seg in pk.get("segments", []):
                    conn.execute(
                        """
                        INSERT INTO pick_segments (
                            pick_id, segment_order, role, bvid, page, part_label,
                            start_sec, end_sec, key_moment_sec, start_line, end_line,
                            subtitle_id_start, subtitle_id_end, key_quotes_json,
                            edit_tip, bilibili_url
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            pick_id,
                            int(seg["segment_order"]),
                            seg.get("role", "主片段"),
                            seg["bvid"],
                            int(seg["page"]),
                            seg.get("part_label", "P1"),
                            float(seg["start_sec"]),
                            float(seg["end_sec"]),
                            float(seg["key_moment_sec"]) if seg.get("key_moment_sec") is not None else None,
                            int(seg["start_line"]),
                            int(seg["end_line"]),
                            seg.get("subtitle_id_start"),
                            seg.get("subtitle_id_end"),
                            json.dumps(seg.get("key_quotes", []), ensure_ascii=False),
                            seg.get("edit_tip", ""),
                            seg.get("bilibili_url", ""),
                        ),
                    )

                for lk in pk.get("related_links", []):
                    conn.execute(
                        """
                        INSERT INTO related_links (
                            pick_id, relation_type, target_session_id, target_up_name,
                            target_live_date, target_session_title, bvid, page,
                            start_sec, end_sec, bilibili_url, evidence_quote,
                            reason, confidence, source_channel, query_used,
                            verified_by_model
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            pick_id,
                            lk["relation_type"],
                            lk.get("target_session_id", ""),
                            lk["target_up_name"],
                            lk["target_live_date"],
                            lk.get("target_session_title", ""),
                            lk["bvid"],
                            int(lk["page"]),
                            float(lk["start_sec"]),
                            float(lk["end_sec"]),
                            lk.get("bilibili_url", ""),
                            lk.get("evidence_quote", ""),
                            lk["reason"],
                            lk.get("confidence", "medium"),
                            lk.get("source_channel", "fts5"),
                            lk.get("query_used", ""),
                            lk.get("verified_by_model", ""),
                        ),
                    )

            conn.execute(
                """
                UPDATE analyzed_sessions
                   SET status = 'done',
                       event_count = ?,
                       pick_count = ?,
                       total_cost_usd = ?,
                       error_message = '',
                       analyzed_at = ?
                 WHERE session_id = ?
                """,
                (len(events), len(picks), round(float(total_cost_usd), 8), now, session_id),
            )

    def log_llm_run(
        self,
        *,
        session_id: str,
        stage: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        latency_ms: int,
        status: str = "ok",
        error_message: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_runs (
                    session_id, stage, model, prompt_tokens, completion_tokens,
                    cost_usd, latency_ms, status, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    stage,
                    model,
                    int(prompt_tokens),
                    int(completion_tokens),
                    float(cost_usd),
                    int(latency_ms),
                    status,
                    error_message[:500],
                    _utc_now(),
                ),
            )

    def list_analyzed_sessions(self, member: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        where = []
        params: List[Any] = []
        if member:
            where.append("up_name = ?")
            params.append(member)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM analyzed_sessions {clause} ORDER BY live_date DESC, live_start_time DESC LIMIT ?",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def list_events(self, session_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE session_id = ? ORDER BY event_index ASC",
                (session_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["mood_tags"] = _loads_json(d.pop("mood_tags_json", "[]"), [])
            d["entities"] = _loads_json(d.pop("entities_json", "[]"), [])
            d["search_queries"] = _loads_json(d.pop("search_queries_json", "[]"), [])
            d["has_callback_potential"] = bool(d.get("has_callback_potential"))
            out.append(d)
        return out

    def search_studio_events(
        self,
        queries: Sequence[str],
        exclude_session_id: Optional[str] = None,
        limit: int = 8,
    ) -> List[Dict[str, Any]]:
        """在本库已沉淀的历史事件表中按关键词召回（随着分析场次增多越来越准）."""
        cleaned = [q.strip() for q in queries if q and len(q.strip()) >= 2]
        if not cleaned:
            return []
        with self._connect() as conn:
            results: List[Dict[str, Any]] = []
            seen_ids = set()
            for q in cleaned[:6]:
                like_pat = f"%{q}%"
                sql = """
                    SELECT * FROM events
                     WHERE (title LIKE ? OR summary LIKE ? OR entities_json LIKE ?)
                """
                params: List[Any] = [like_pat, like_pat, like_pat]
                if exclude_session_id:
                    sql += " AND session_id != ?"
                    params.append(exclude_session_id)
                sql += " ORDER BY live_date DESC LIMIT ?"
                params.append(limit)
                for r in conn.execute(sql, params).fetchall():
                    if r["id"] in seen_ids:
                        continue
                    seen_ids.add(r["id"])
                    d = dict(r)
                    d["query_used"] = q
                    results.append(d)
                    if len(results) >= limit:
                        return results
            return results

    def list_picks(
        self,
        session_id: Optional[str] = None,
        member: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        where = []
        params: List[Any] = []
        if session_id:
            where.append("session_id = ?")
            params.append(session_id)
        if member:
            where.append("up_name = ?")
            params.append(member)
        if status and status != "all":
            where.append("status = ?")
            params.append(status)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM picks {clause} ORDER BY live_date DESC, rating DESC, id ASC LIMIT ?",
                params,
            ).fetchall()
            return [self._hydrate_pick(conn, dict(r)) for r in rows]

    def get_pick(self, pick_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM picks WHERE id = ?", (pick_id,)).fetchone()
            if not row:
                return None
            return self._hydrate_pick(conn, dict(row))

    @staticmethod
    def _hydrate_pick(conn: sqlite3.Connection, d: Dict[str, Any]) -> Dict[str, Any]:
        pick_id = int(d["id"])
        d["editing_notes"] = _loads_json(d.pop("editing_notes_json", "{}"), {})
        d["search_queries"] = _loads_json(d.pop("search_queries_json", "[]"), [])
        d["needs_video_review"] = bool(d.get("needs_video_review"))

        seg_rows = conn.execute(
            "SELECT * FROM pick_segments WHERE pick_id = ? ORDER BY segment_order ASC",
            (pick_id,),
        ).fetchall()
        segs = []
        for sr in seg_rows:
            sd = dict(sr)
            sd["key_quotes"] = _loads_json(sd.pop("key_quotes_json", "[]"), [])
            segs.append(sd)
        d["segments"] = segs

        link_rows = conn.execute(
            "SELECT * FROM related_links WHERE pick_id = ? ORDER BY id ASC",
            (pick_id,),
        ).fetchall()
        d["related_links"] = [dict(lr) for lr in link_rows]
        return d

    def update_pick_feedback(self, pick_id: int, status: str, user_note: str = "") -> Dict[str, Any]:
        if status not in VALID_PICK_STATUSES:
            raise ValueError(f"不支持的状态: {status}，可选值: {sorted(VALID_PICK_STATUSES)}")
        now = _utc_now()
        with self._connect() as conn:
            exists = conn.execute("SELECT 1 FROM picks WHERE id = ?", (pick_id,)).fetchone()
            if not exists:
                raise KeyError(f"未找到选题卡 #{pick_id}")
            conn.execute(
                "UPDATE picks SET status = ?, user_note = ?, updated_at = ? WHERE id = ?",
                (status, user_note.strip(), now, pick_id),
            )
            conn.execute(
                "INSERT INTO feedback_log (pick_id, status, user_note, created_at) VALUES (?, ?, ?, ?)",
                (pick_id, status, user_note.strip(), now),
            )
            row = conn.execute("SELECT * FROM picks WHERE id = ?", (pick_id,)).fetchone()
            return self._hydrate_pick(conn, dict(row))

    def get_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            sess_count = conn.execute(
                "SELECT COUNT(*) FROM analyzed_sessions WHERE status = 'done'"
            ).fetchone()[0]
            event_count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            pick_count = conn.execute("SELECT COUNT(*) FROM picks").fetchone()[0]
            link_count = conn.execute("SELECT COUNT(*) FROM related_links").fetchone()[0]
            status_rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM picks GROUP BY status"
            ).fetchall()
            run_row = conn.execute(
                """
                SELECT COUNT(*) AS runs,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(cost_usd), 0.0) AS cost_usd
                  FROM llm_runs
                """
            ).fetchone()
            stage_rows = conn.execute(
                """
                SELECT stage, model, COUNT(*) AS runs,
                       COALESCE(SUM(cost_usd), 0.0) AS cost_usd
                  FROM llm_runs
                 GROUP BY stage, model
                 ORDER BY stage
                """
            ).fetchall()
            return {
                "analyzed_sessions": int(sess_count),
                "events": int(event_count),
                "picks": int(pick_count),
                "related_links": int(link_count),
                "pick_status_counts": {r["status"]: int(r["cnt"]) for r in status_rows},
                "llm_runs": int(run_row["runs"]),
                "prompt_tokens": int(run_row["prompt_tokens"]),
                "completion_tokens": int(run_row["completion_tokens"]),
                "total_cost_usd": round(float(run_row["cost_usd"]), 6),
                "by_stage": [dict(r) for r in stage_rows],
            }
