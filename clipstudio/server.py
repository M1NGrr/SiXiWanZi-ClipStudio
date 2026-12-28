"""SiXiWanZi-ClipStudio 本地 FastAPI 服务."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .config import PROJECT_ROOT, Settings, load_settings
from .llm import OpenRouterClient
from .pipeline import ClipPipeline
from .source_db import SourceCorpusDB
from .studio_db import StudioDB, VALID_PICK_STATUSES

WEB_INDEX = PROJECT_ROOT / "web" / "index.html"


class FeedbackRequest(BaseModel):
    status: str
    user_note: str = ""


class AnalyzeOptions(BaseModel):
    skip_links: bool = False


class JobRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def start(self, session_id: str) -> bool:
        with self._lock:
            existing = self._jobs.get(session_id)
            if existing and existing.get("status") == "running":
                return False
            self._jobs[session_id] = {
                "session_id": session_id,
                "status": "running",
                "logs": [],
                "error": "",
            }
            return True

    def append_log(self, session_id: str, msg: str) -> None:
        with self._lock:
            job = self._jobs.get(session_id)
            if job:
                job["logs"].append(msg)
                if len(job["logs"]) > 60:
                    job["logs"] = job["logs"][-60:]

    def finish(self, session_id: str, report_dict: Dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(session_id)
            if job:
                job["status"] = "done"
                job["report"] = report_dict

    def fail(self, session_id: str, err: str) -> None:
        with self._lock:
            job = self._jobs.get(session_id)
            if job:
                job["status"] = "failed"
                job["error"] = err

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._jobs.values())


def create_app(
    settings: Optional[Settings] = None,
    source_db: Optional[SourceCorpusDB] = None,
    studio_db: Optional[StudioDB] = None,
) -> FastAPI:
    cfg = settings or load_settings()
    src = source_db or SourceCorpusDB(cfg.source_db_path)
    stu = studio_db or StudioDB(cfg.studio_db_path)
    stu.init_db()
    jobs = JobRegistry()

    api = FastAPI(title="SiXiWanZi-ClipStudio", version="0.1.0")

    @api.get("/")
    def index() -> FileResponse:
        if not WEB_INDEX.exists():
            raise HTTPException(status_code=404, detail="找不到 web/index.html")
        return FileResponse(WEB_INDEX)

    @api.get("/api/overview")
    def overview() -> Dict[str, Any]:
        stats = stu.get_stats()
        corpus = src.get_corpus_overview() if src.exists() else None
        return {
            "stats": stats,
            "corpus": corpus,
            "has_api_key": bool(cfg.openrouter_api_key),
            "models": {
                stage: cfg.stage_config(stage).model
                for stage in ("segment", "pick", "link", "vision")
            },
        }

    @api.get("/api/sessions")
    def sessions(
        member: Optional[str] = Query(default="沐霂"),
        limit: int = Query(default=25, ge=1, le=100),
    ) -> Dict[str, Any]:
        eff_member = None if not member or member == "all" else member
        analyzed_list = stu.list_analyzed_sessions(member=eff_member, limit=200)
        analyzed_map = {s["session_id"]: s for s in analyzed_list}

        source_list: List[Dict[str, Any]] = []
        if src.exists():
            for s in src.list_sessions(member=eff_member, limit=limit):
                meta = analyzed_map.get(s.session_id)
                source_list.append(
                    {
                        "session_id": s.session_id,
                        "up_name": s.up_name,
                        "live_date": s.live_date,
                        "session_title": s.session_title,
                        "scene_type": s.scene_type,
                        "part_count": s.part_count,
                        "total_duration_sec": s.total_duration_sec,
                        "total_lines": s.total_lines,
                        "analyzed_status": meta["status"] if meta else "unanalyzed",
                        "event_count": meta["event_count"] if meta else 0,
                        "pick_count": meta["pick_count"] if meta else 0,
                        "total_cost_usd": meta["total_cost_usd"] if meta else 0.0,
                    }
                )
        return {
            "analyzed": analyzed_list,
            "recent_source": source_list,
        }

    @api.get("/api/picks")
    def picks(
        session_id: Optional[str] = None,
        member: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = Query(default=100, ge=1, le=300),
    ) -> Dict[str, Any]:
        eff_member = None if not member or member == "all" else member
        items = stu.list_picks(session_id=session_id, member=eff_member, status=status, limit=limit)
        return {"picks": items, "count": len(items)}

    @api.get("/api/events/{session_id}")
    def events(session_id: str) -> Dict[str, Any]:
        items = stu.list_events(session_id)
        return {"session_id": session_id, "events": items, "count": len(items)}

    @api.post("/api/picks/{pick_id}/feedback")
    def feedback(pick_id: int, req: FeedbackRequest) -> Dict[str, Any]:
        if req.status not in VALID_PICK_STATUSES:
            raise HTTPException(status_code=400, detail=f"无效状态: {req.status}")
        try:
            updated = stu.update_pick_feedback(pick_id, req.status, req.user_note)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return {"pick": updated}

    @api.get("/api/context")
    def context_window(
        bvid: str = Query(...),
        page: int = Query(default=1, ge=1),
        start_sec: float = Query(..., ge=0.0),
        end_sec: float = Query(..., ge=0.0),
        pad_sec: float = Query(default=30.0, ge=0.0, le=180.0),
    ) -> Dict[str, Any]:
        if not src.exists():
            raise HTTPException(status_code=503, detail="只读主库不可用")
        lines = src.get_context_window(bvid, page, start_sec, end_sec, pad_sec=pad_sec)
        return {"bvid": bvid, "page": page, "lines": lines}

    @api.get("/api/search")
    def search_archive(
        q: str = Query(..., min_length=1),
        member: Optional[str] = Query(default=None),
        limit: int = Query(default=20, ge=1, le=40),
    ) -> Dict[str, Any]:
        if not src.exists():
            raise HTTPException(status_code=503, detail="只读主库不可用")
        up_names = [member] if member and member != "all" else None
        hits = src.search_fts_candidates(query_text=q, up_names=up_names, max_hits=limit)
        return {
            "query": q,
            "hits": [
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
                    "bilibili_url": h.bilibili_url,
                    "context_lines": h.context_lines[:15],
                }
                for h in hits
            ],
        }

    @api.get("/api/jobs")
    def list_jobs() -> Dict[str, Any]:
        return {"jobs": jobs.snapshot()}

    @api.post("/api/analyze/{session_id}")
    def start_analyze(session_id: str, opts: Optional[AnalyzeOptions] = None) -> Dict[str, Any]:
        if not cfg.openrouter_api_key:
            raise HTTPException(status_code=400, detail="尚未配置 OPENROUTER_API_KEY，请先在 .env 中设置")
        if not jobs.start(session_id):
            return {"status": "already_running", "session_id": session_id}

        skip_links = bool(opts.skip_links) if opts else False

        def _worker() -> None:
            try:
                llm = OpenRouterClient(cfg, studio_db=stu)
                pipe = ClipPipeline(
                    cfg,
                    src,
                    stu,
                    llm,
                    progress_cb=lambda msg: jobs.append_log(session_id, msg),
                )
                rep = pipe.analyze_session(session_id, skip_links=skip_links)
                jobs.finish(session_id, rep.__dict__)
            except Exception as exc:
                jobs.fail(session_id, str(exc))

        threading.Thread(target=_worker, daemon=True).start()
        return {"status": "started", "session_id": session_id}

    return api


app = create_app()
