"""只读主库适配器与 FTS5 跨团检索测试."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from clipstudio.config import DEFAULT_SOURCE_DB
from clipstudio.source_db import (
    SourceCorpusDB,
    build_bilibili_jump_url,
    build_fts_query,
    tokenize_list,
)


def create_fixture_source_db(db_path: Path) -> Path:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE videos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            bvid TEXT NOT NULL,
            page INTEGER NOT NULL DEFAULT 1,
            cid INTEGER,
            up_name TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            part_title TEXT NOT NULL DEFAULT '',
            pub_date TEXT NOT NULL,
            duration_sec INTEGER NOT NULL DEFAULT 0,
            subtitle_status TEXT NOT NULL DEFAULT 'ok',
            line_count INTEGER NOT NULL DEFAULT 0,
            scene_type TEXT NOT NULL DEFAULT 'solo',
            is_visible INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE live_sessions (
            session_id TEXT PRIMARY KEY,
            up_name TEXT NOT NULL,
            live_date TEXT NOT NULL,
            live_start_time TEXT NOT NULL,
            time_precision TEXT NOT NULL DEFAULT 'hour',
            session_title TEXT NOT NULL DEFAULT '',
            scene_type TEXT NOT NULL DEFAULT 'solo'
        );
        CREATE TABLE session_video_segments (
            bvid TEXT NOT NULL,
            page INTEGER NOT NULL DEFAULT 1,
            cid INTEGER,
            session_id TEXT NOT NULL,
            segment_order INTEGER NOT NULL DEFAULT 1,
            source_type TEXT NOT NULL DEFAULT 'official',
            part_start_time TEXT NOT NULL DEFAULT '',
            match_reason TEXT NOT NULL DEFAULT 'single_bv',
            PRIMARY KEY (bvid, page)
        );
        CREATE VIEW v_session_manifest AS
        SELECT s.session_id, s.up_name, s.live_date, s.live_start_time, s.time_precision,
               s.session_title, s.scene_type, m.segment_order, m.bvid, m.page,
               COALESCE(v.cid, m.cid) AS cid, v.duration_sec, m.source_type, m.part_start_time,
               v.subtitle_status, v.line_count, v.title AS raw_title, v.part_title AS raw_part_title,
               m.match_reason
          FROM session_video_segments AS m
          JOIN live_sessions AS s ON s.session_id = m.session_id
          JOIN videos AS v ON v.bvid = m.bvid AND v.page = m.page
         WHERE v.is_visible = 1 AND v.subtitle_status IN ('ok', 'asr_empty', 'no_subtitle');

        CREATE TABLE subtitles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            up_name TEXT NOT NULL,
            bvid TEXT NOT NULL,
            page INTEGER NOT NULL DEFAULT 1,
            pub_date TEXT NOT NULL,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            content TEXT NOT NULL,
            content_fts TEXT NOT NULL DEFAULT '',
            scene_type TEXT NOT NULL DEFAULT 'solo',
            is_visible INTEGER NOT NULL DEFAULT 1,
            source TEXT NOT NULL DEFAULT 'qwen3_asr',
            speaker_label TEXT NOT NULL DEFAULT 'host',
            speaker_name TEXT NOT NULL DEFAULT '',
            speaker_sim REAL
        );
        CREATE VIRTUAL TABLE subtitles_fts USING fts5(
            content_fts, content='subtitles', content_rowid='id',
            tokenize='unicode61 remove_diacritics 0'
        );
        CREATE TRIGGER trg_sub_ai AFTER INSERT ON subtitles BEGIN
            INSERT INTO subtitles_fts(rowid, content_fts) VALUES (new.id, new.content_fts);
        END;
        """
    )

    def add_sub(up: str, bvid: str, page: int, date: str, s: float, e: float, txt: str, spk: str = "host") -> None:
        fts = " ".join(tokenize_list(txt))
        conn.execute(
            """
            INSERT INTO subtitles (up_name, bvid, page, pub_date, start_sec, end_sec, content, content_fts, speaker_label, speaker_name, speaker_sim)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.72)
            """,
            (up, bvid, page, date, s, e, txt, fts, spk, up),
        )

    # 沐霂 2026-12-22 场（2 分 P，含前半段铺垫与后半段呼应）
    conn.execute(
        "INSERT INTO live_sessions VALUES ('mm_20261222_23','沐霂','2026-12-22','2026-12-22 23:00:00','hour','晚上好','solo')"
    )
    conn.execute(
        "INSERT INTO videos (bvid,page,up_name,title,pub_date,duration_sec,subtitle_status,line_count,scene_type) VALUES ('BV1MM001',1,'沐霂','晚上好','2026-12-22',3600,'ok',25,'solo')"
    )
    conn.execute(
        "INSERT INTO videos (bvid,page,up_name,title,pub_date,duration_sec,subtitle_status,line_count,scene_type) VALUES ('BV1MM001',2,'沐霂','晚上好','2026-12-22',1800,'ok',5,'solo')"
    )
    conn.execute(
        "INSERT INTO session_video_segments VALUES ('BV1MM001',1,101,'mm_20261222_23',1,'official','2026-12-22 23:00:00','single_bv')"
    )
    conn.execute(
        "INSERT INTO session_video_segments VALUES ('BV1MM001',2,102,'mm_20261222_23',2,'official','2026-12-23 00:00:00','single_bv')"
    )

    mumu_p1 = [
        (100.0, 103.0, "大家晚上好呀，今天聊件离谱的事。"),
        (104.0, 108.0, "我家小狗趁我不注意把一整盘瓜子壳全吃掉了。"),
        (109.0, 113.0, "我赶紧抱去医院，医生一脸震惊问我狗为什么吃瓜子壳。"),
        (114.0, 118.0, "我只能小声解释说因为那个瓜子壳是焦糖味的。"),
        (119.0, 124.0, "其实我最气的是它翻垃圾桶还一脸理直气壮！"),
        (150.0, 154.0, "对了，今天冬至你们都吃饺子了吗？"),
        (155.0, 160.0, "我发誓我今年冬天绝对不会再半夜点烧烤外卖了。"),
        (161.0, 166.0, "真的，谁再半夜点烧烤谁就是小狗。"),
    ]
    for idx in range(17):
        mumu_p1.append((200.0 + idx * 4, 203.0 + idx * 4, f"随便聊聊日常第{idx}句。"))
    for s, e, t in mumu_p1:
        add_sub("沐霂", "BV1MM001", 1, "2026-12-22", s, e, t)

    mumu_p2 = [
        (30.0, 34.0, "回来啦P2，刚才休息的时候突然有点饿。"),
        (35.0, 40.0, "我已经下单了一单炭火烧烤外卖，真香啊。"),
        (41.0, 46.0, "哎呀刚才立的誓不算数，今天过节嘛！"),
        (50.0, 54.0, "哈哈哈哈你们别录屏！"),
        (55.0, 59.0, "好啦我们继续聊天。"),
    ]
    for s, e, t in mumu_p2:
        add_sub("沐霂", "BV1MM001", 2, "2026-12-22", s, e, t)

    # 历史场次 1：恬豆 2024-05-10 聊宠物乱吃瓜子壳（跨成员同话题对比）
    conn.execute(
        "INSERT INTO live_sessions VALUES ('td_20240510_20','恬豆','2024-05-10','2024-05-10 20:00:00','hour','闲聊夜话','solo')"
    )
    conn.execute(
        "INSERT INTO videos (bvid,page,up_name,title,pub_date,duration_sec,subtitle_status,line_count,scene_type) VALUES ('BV1TD999',1,'恬豆','闲聊夜话','2024-05-10',3600,'ok',22,'solo')"
    )
    conn.execute(
        "INSERT INTO session_video_segments VALUES ('BV1TD999',1,201,'td_20240510_20',1,'official','2024-05-10 20:00:00','single_bv')"
    )
    add_sub("恬豆", "BV1TD999", 1, "2024-05-10", 500.0, 504.0, "我听说沐霂家狗狗特别贪吃。")
    add_sub("恬豆", "BV1TD999", 1, "2024-05-10", 505.0, 510.0, "我家猫上次也偷啃瓜子壳，结果卡牙缝里气得直瞪眼。")
    add_sub("恬豆", "BV1TD999", 1, "2024-05-10", 511.0, 516.0, "焦糖味瓜子确实太香了连宠物都顶不住。")

    # 历史场次 2：沐霂 2025-11-01 以前也发誓不点半夜烧烤（回旋镖）
    conn.execute(
        "INSERT INTO live_sessions VALUES ('mm_20251101_21','沐霂','2025-11-01','2025-11-01 21:00:00','hour','深秋杂谈','solo')"
    )
    conn.execute(
        "INSERT INTO videos (bvid,page,up_name,title,pub_date,duration_sec,subtitle_status,line_count,scene_type) VALUES ('BV1MM888',1,'沐霂','深秋杂谈','2025-11-01',3600,'ok',22,'solo')"
    )
    conn.execute(
        "INSERT INTO session_video_segments VALUES ('BV1MM888',1,202,'mm_20251101_21',1,'official','2025-11-01 21:00:00','single_bv')"
    )
    add_sub("沐霂", "BV1MM888", 1, "2025-11-01", 800.0, 805.0, "从今天起戒掉半夜烧烤外卖，说到做到！")
    add_sub("沐霂", "BV1MM888", 1, "2025-11-01", 806.0, 811.0, "你们监督我，再点烧烤我就直播倒立。")

    conn.commit()
    conn.close()
    return db_path


def test_tokenizer_and_urls() -> None:
    assert build_fts_query("瓜子壳") == '"瓜 子 壳"'
    assert build_fts_query("MUMU 焦糖") == '"mumu" AND "焦 糖"'
    assert build_bilibili_jump_url("BV1L3U2zwEkJ", 1, 1041.9) == "https://www.bilibili.com/video/BV1L3U2zwEkJ/?t=1041"
    assert build_bilibili_jump_url("BV1L3U2zwEkJ", 2, 35.2) == "https://www.bilibili.com/video/BV1L3U2zwEkJ/?p=2&t=35"
    assert build_bilibili_jump_url("OSS_123", 1, 10) == ""


def test_fixture_source_db_readonly_and_fts(tmp_path: Path) -> None:
    db_path = create_fixture_source_db(tmp_path / "src.db")
    src = SourceCorpusDB(db_path)

    sessions = src.list_sessions(member="沐霂", limit=10)
    assert len(sessions) == 2
    assert sessions[0].session_id == "mm_20261222_23"
    assert sessions[0].part_count == 2

    loaded = src.load_session("mm_20261222_23")
    assert loaded.summary.total_lines == 30
    assert loaded.lines[0].part_label == "P1"
    assert loaded.lines[-1].part_label == "P2"
    assert loaded.lines[5].gap_before_sec == pytest.approx(26.0, abs=0.1)

    # 跨全团 FTS5 检索应排除当前场次并命中恬豆的历史记录
    hits = src.search_fts_candidates("瓜子壳", exclude_session_id="mm_20261222_23")
    assert len(hits) == 1
    assert hits[0].up_name == "恬豆"
    assert hits[0].session_id == "td_20240510_20"
    assert len(hits[0].context_lines) >= 2


@pytest.mark.skipif(not DEFAULT_SOURCE_DB.exists(), reason="本地 sixiwanzi_subtitles.db 不存在")
def test_real_source_db_smoke() -> None:
    src = SourceCorpusDB(DEFAULT_SOURCE_DB)
    overview = src.get_corpus_overview()
    assert overview["total_sessions"] > 2000

    loaded = src.load_session("mm_20261222_23")
    assert loaded.summary.up_name == "沐霂"
    assert loaded.summary.total_lines > 2000

    # 实测全团 5 年 FTS5 毫秒级检索
    hits = src.search_fts_candidates("瓜子壳", exclude_session_id="mm_20261222_23", max_hits=5)
    assert isinstance(hits, list)
