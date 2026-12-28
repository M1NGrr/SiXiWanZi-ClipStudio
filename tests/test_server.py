"""FastAPI 本地选题台接口测试."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from clipstudio.config import Settings
from clipstudio.pipeline import ClipPipeline
from clipstudio.server import create_app
from clipstudio.source_db import SourceCorpusDB
from clipstudio.studio_db import StudioDB
from tests.test_pipeline import FakeLLM
from tests.test_source_db import create_fixture_source_db


def test_server_endpoints_and_feedback(tmp_path: Path) -> None:
    src_path = create_fixture_source_db(tmp_path / "src.db")
    stu_path = tmp_path / "studio.db"
    settings = Settings(source_db_path=src_path, studio_db_path=stu_path)

    src = SourceCorpusDB(src_path)
    stu = StudioDB(stu_path)
    ClipPipeline(settings, src, stu, FakeLLM()).analyze_session("mm_20261222_23")

    app = create_app(settings=settings, source_db=src, studio_db=stu)
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "四禧丸子" in r_home.text
    assert 'name="referrer" content="no-referrer"' in r_home.text
    assert 'rel="noopener noreferrer"' in r_home.text

    r_ov = client.get("/api/overview")
    assert r_ov.status_code == 200
    assert r_ov.json()["stats"]["picks"] == 2

    r_sess = client.get("/api/sessions?member=沐霂")
    assert r_sess.status_code == 200
    assert len(r_sess.json()["recent_source"]) == 2

    r_picks = client.get("/api/picks?session_id=mm_20261222_23")
    assert r_picks.status_code == 200
    picks = r_picks.json()["picks"]
    assert len(picks) == 2

    # 反馈闭环
    pid = picks[0]["id"]
    r_fb = client.post(
        f"/api/picks/{pid}/feedback",
        json={"status": "want_clip", "user_note": "先放倒叙开头"},
    )
    assert r_fb.status_code == 200
    assert r_fb.json()["pick"]["status"] == "want_clip"
    assert r_fb.json()["pick"]["user_note"] == "先放倒叙开头"

    # 前后 30s 字幕上下文接口
    seg = picks[0]["segments"][0]
    r_ctx = client.get(
        "/api/context",
        params={"bvid": seg["bvid"], "page": seg["page"], "start_sec": seg["start_sec"], "end_sec": seg["end_sec"]},
    )
    assert r_ctx.status_code == 200
    assert len(r_ctx.json()["lines"]) >= 3

    # 全团 FTS5 即时考古检索
    r_srch = client.get("/api/search", params={"q": "瓜子壳"})
    assert r_srch.status_code == 200
    assert len(r_srch.json()["hits"]) >= 2

    # 全场事件时间轴
    r_ev = client.get("/api/events/mm_20261222_23")
    assert r_ev.status_code == 200
    assert r_ev.json()["count"] == 3
