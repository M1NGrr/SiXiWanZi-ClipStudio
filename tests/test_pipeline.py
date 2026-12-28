"""端到端 4 步管线测试（Mock LLM + 真实 SQLite 交互）."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

from clipstudio.config import Settings
from clipstudio.llm import LLMCallResult
from clipstudio.pipeline import ClipPipeline
from clipstudio.source_db import SourceCorpusDB
from clipstudio.studio_db import StudioDB
from tests.test_source_db import create_fixture_source_db


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def chat_json(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        session_id: str = "",
    ) -> Tuple[Any, LLMCallResult]:
        self.calls.append(stage)
        if stage == "segment":
            payload = {
                "events": [
                    {
                        "start_line": 1,
                        "end_line": 5,
                        "title": "小狗偷吃焦糖味瓜子壳去医院",
                        "summary": "小狗吃掉整盘焦糖味瓜子壳被医生灵魂拷问，沐霂真正生气的是它翻垃圾桶。",
                        "mood_tags": ["宠物", "搞笑"],
                        "entities": ["小狗", "瓜子壳"],
                        "search_queries": ["瓜子壳", "焦糖"],
                        "potential_score": 5,
                        "has_callback_potential": False,
                    },
                    {
                        "start_line": 6,
                        "end_line": 8,
                        "title": "冬至发誓不再半夜点烧烤",
                        "summary": "沐霂立下毒誓今年冬天绝不再半夜点烧烤外卖。",
                        "mood_tags": ["立flag"],
                        "entities": ["烧烤", "冬至"],
                        "search_queries": ["烧烤", "半夜"],
                        "potential_score": 4,
                        "has_callback_potential": True,
                    },
                    {
                        "start_line": 26,
                        "end_line": 30,
                        "title": "P2 刚回来就下单炭火烧烤光速打脸",
                        "summary": "休息时下单烧烤并宣布刚才立的誓不算数。",
                        "mood_tags": ["回旋镖", "搞笑"],
                        "entities": ["烧烤"],
                        "search_queries": ["烧烤"],
                        "potential_score": 5,
                        "has_callback_potential": True,
                    },
                ]
            }
        elif stage == "pick":
            payload = {
                "picks": [
                    {
                        "title": "小狗偷吃焦糖瓜子壳看医生，最气的竟是翻垃圾桶",
                        "category": "宠物日常",
                        "rating": 5,
                        "confidence": "high",
                        "why_interesting": "前段铺垫狗狗吃瓜子壳进医院已经够离谱，结果她最后介意的根本不是看病而是翻垃圾桶，情绪落点自带反差。",
                        "needs_video_review": False,
                        "video_review_reason": "",
                        "search_queries": ["瓜子壳"],
                        "segments": [
                            {
                                "role": "主片段",
                                "start_line": 2,
                                "end_line": 5,
                                "key_moment_line": 4,
                                "edit_tip": "保留医生震惊的表情模仿和最后一句吐槽。",
                            }
                        ],
                        "editing_notes": {
                            "hook": "开场直接放‘医生问我狗为什么吃瓜子壳’。",
                            "pacing": "中段紧凑，最后留 1 秒笑场。",
                            "story_structures": ["顺叙：从吃瓜子壳一路铺到翻垃圾桶反转。"],
                            "cautions": "核对原片是否有模仿医生语气。",
                        },
                    },
                    {
                        "title": "冬至刚发誓戒烧烤，P2 回来光速下单炭火外卖",
                        "category": "回旋镖素材",
                        "rating": 5,
                        "confidence": "high",
                        "why_interesting": "前半场刚放狠话‘谁再点谁是小狗’，换个 P2 立刻真香下单，标准现世报回旋镖。",
                        "needs_video_review": False,
                        "video_review_reason": "",
                        "search_queries": ["烧烤"],
                        "segments": [
                            {
                                "role": "铺垫",
                                "start_line": 7,
                                "end_line": 8,
                                "key_moment_line": 8,
                                "edit_tip": "保留放狠话原句，方便后面打脸。",
                            },
                            {
                                "role": "反转",
                                "start_line": 27,
                                "end_line": 29,
                                "key_moment_line": 27,
                                "edit_tip": "中间插入‘一小时后’黑屏转场。",
                            },
                        ],
                        "editing_notes": {
                            "hook": "倒叙先放‘已下单炭火烧烤’，再切回 P1 毒誓。",
                            "pacing": "反差越快越好。",
                            "story_structures": ["倒叙：先放真香现场再回放 1 小时前毒誓。"],
                            "cautions": "注意 P1 和 P2 分属两个分 P。",
                        },
                    },
                ]
            }
        elif stage == "link":
            if "瓜子壳" in user_prompt:
                payload = {
                    "links": [
                        {
                            "candidate_id": "C1",
                            "relation_type": "同话题对比",
                            "confidence": "high",
                            "evidence_quote": "我家猫上次也偷啃瓜子壳，结果卡牙缝里气得直瞪眼。",
                            "reason": "恬豆家猫也偷吃过焦糖味瓜子壳，适合做成四禧丸子宠物嘴馋双人对比。",
                        },
                        {
                            "candidate_id": "C99",  # 不存在的 ID 应被自动过滤
                            "relation_type": "回旋镖",
                            "confidence": "high",
                            "evidence_quote": "伪造",
                            "reason": "应被丢弃",
                        },
                    ]
                }
            else:
                payload = {
                    "links": [
                        {
                            "candidate_id": "C1",
                            "relation_type": "回旋镖",
                            "confidence": "high",
                            "evidence_quote": "从今天起戒掉半夜烧烤外卖，说到做到！",
                            "reason": "一年前就已经立过一模一样的戒烧烤 flag，可以剪成跨年连续打脸合集。",
                        }
                    ]
                }
        else:
            payload = {}

        res = LLMCallResult(
            stage=stage,
            model="fake/test-model",
            raw_text="{}",
            prompt_tokens=200,
            completion_tokens=100,
            cost_usd=0.001,
            latency_ms=15,
        )
        return payload, res


def test_full_pipeline_end_to_end(tmp_path: Path) -> None:
    src_path = create_fixture_source_db(tmp_path / "src.db")
    stu_path = tmp_path / "studio.db"
    settings = Settings(source_db_path=src_path, studio_db_path=stu_path, window_lines=60, window_overlap=10)

    src = SourceCorpusDB(src_path)
    stu = StudioDB(stu_path)
    fake_llm = FakeLLM()
    pipe = ClipPipeline(settings, src, stu, fake_llm)

    report = pipe.analyze_session("mm_20261222_23")
    assert report.event_count == 3
    assert report.pick_count == 2
    assert report.link_count == 2
    assert report.total_cost_usd > 0

    picks = stu.list_picks(session_id="mm_20261222_23")
    assert len(picks) == 2

    # 验证单段卡 + 跨成员（恬豆）关联
    guazi = next(p for p in picks if "瓜子壳" in p["title"])
    assert len(guazi["segments"]) == 1
    assert guazi["segments"][0]["start_sec"] == 104.0
    assert guazi["segments"][0]["end_sec"] == 124.0
    assert len(guazi["related_links"]) == 1
    assert guazi["related_links"][0]["target_up_name"] == "恬豆"
    assert guazi["related_links"][0]["relation_type"] == "同话题对比"

    # 验证多段跨分P卡 + 历史回旋镖关联
    bbq = next(p for p in picks if "烧烤" in p["title"])
    assert len(bbq["segments"]) == 2
    assert bbq["segments"][0]["part_label"] == "P1"
    assert bbq["segments"][1]["part_label"] == "P2"
    assert bbq["related_links"][0]["target_live_date"] == "2025-11-01"
    assert bbq["related_links"][0]["relation_type"] == "回旋镖"

    # 幂等重跑不应产生重复数据
    report2 = pipe.analyze_session("mm_20261222_23")
    assert report2.pick_count == 2
    assert len(stu.list_picks(session_id="mm_20261222_23")) == 2

    # 导出 T3 精审包
    packet = pipe.export_t3_review_packet("mm_20261222_23", tmp_path / "review.md")
    text = packet.read_text(encoding="utf-8")
    assert "T3 精审包" in text
    assert "瓜子壳" in text
