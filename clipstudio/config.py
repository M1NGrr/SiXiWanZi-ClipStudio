"""配置管理与按环节模型路由."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_DB = Path(r"C:\Users\M1NG\.t3\projects\project\data\sixiwanzi_subtitles.db")
DEFAULT_STUDIO_DB = PROJECT_ROOT / "data" / "clipstudio.db"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# 已在前期两轮评测中验证可通过非受限 OpenRouter 线路稳定调用的默认模型
DEFAULT_SEGMENT_MODEL = "qwen/qwen3.8-omni-flash"
DEFAULT_PICK_MODEL = "qwen/qwen3.8-omni-flash"
DEFAULT_LINK_MODEL = "qwen/qwen3.8-omni-flash"
DEFAULT_VISION_MODEL = "qwen/qwen3.8-omni-flash"


@dataclass(frozen=True)
class StageModelConfig:
    stage: str
    model: str
    base_url: str
    api_key: str
    temperature: float = 0.2
    max_tokens: int = 4096
    timeout_sec: float = 120.0


@dataclass
class Settings:
    source_db_path: Path = DEFAULT_SOURCE_DB
    studio_db_path: Path = DEFAULT_STUDIO_DB
    openrouter_api_key: str = ""
    openrouter_base_url: str = DEFAULT_OPENROUTER_BASE_URL
    host: str = "127.0.0.1"
    port: int = 8765
    window_lines: int = 260
    window_overlap: int = 30
    segment_workers: int = 4
    max_picks_per_session: int = 5
    max_link_candidates: int = 10
    stages: Dict[str, StageModelConfig] = field(default_factory=dict)

    def stage_config(self, stage: str) -> StageModelConfig:
        if stage in self.stages:
            return self.stages[stage]
        return StageModelConfig(
            stage=stage,
            model=DEFAULT_PICK_MODEL,
            base_url=self.openrouter_base_url,
            api_key=self.openrouter_api_key,
        )


def _resolve_path(raw: Optional[str], default: Path) -> Path:
    if not raw or not raw.strip():
        return default
    p = Path(raw.strip())
    if not p.is_absolute():
        return (PROJECT_ROOT / p).resolve()
    return p


def load_settings(env_file: Optional[Path] = None) -> Settings:
    """从 .env 与环境变量加载配置."""
    target_env = env_file or (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(target_env, override=False)

    base_url = os.getenv("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL).strip() or DEFAULT_OPENROUTER_BASE_URL
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    def _build_stage(stage: str, env_prefix: str, default_model: str, temp: float, max_tokens: int) -> StageModelConfig:
        model = os.getenv(f"CLIPSTUDIO_{env_prefix}_MODEL", default_model).strip() or default_model
        s_url = os.getenv(f"CLIPSTUDIO_{env_prefix}_BASE_URL", "").strip() or base_url
        s_key = os.getenv(f"CLIPSTUDIO_{env_prefix}_API_KEY", "").strip() or api_key
        return StageModelConfig(
            stage=stage,
            model=model,
            base_url=s_url,
            api_key=s_key,
            temperature=temp,
            max_tokens=max_tokens,
        )

    stages = {
        "segment": _build_stage("segment", "SEGMENT", DEFAULT_SEGMENT_MODEL, 0.15, 6144),
        "pick": _build_stage("pick", "PICK", DEFAULT_PICK_MODEL, 0.25, 8192),
        "link": _build_stage("link", "LINK", DEFAULT_LINK_MODEL, 0.1, 4096),
        "vision": _build_stage("vision", "VISION", DEFAULT_VISION_MODEL, 0.15, 2048),
    }

    return Settings(
        source_db_path=_resolve_path(os.getenv("CLIPSTUDIO_SOURCE_DB"), DEFAULT_SOURCE_DB),
        studio_db_path=_resolve_path(os.getenv("CLIPSTUDIO_STUDIO_DB"), DEFAULT_STUDIO_DB),
        openrouter_api_key=api_key,
        openrouter_base_url=base_url,
        host=os.getenv("CLIPSTUDIO_HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=int(os.getenv("CLIPSTUDIO_PORT", "8765")),
        window_lines=int(os.getenv("CLIPSTUDIO_WINDOW_LINES", "260")),
        window_overlap=int(os.getenv("CLIPSTUDIO_WINDOW_OVERLAP", "30")),
        segment_workers=int(os.getenv("CLIPSTUDIO_SEGMENT_WORKERS", "4")),
        max_picks_per_session=int(os.getenv("CLIPSTUDIO_MAX_PICKS", "5")),
        max_link_candidates=int(os.getenv("CLIPSTUDIO_MAX_LINK_CANDIDATES", "10")),
        stages=stages,
    )
