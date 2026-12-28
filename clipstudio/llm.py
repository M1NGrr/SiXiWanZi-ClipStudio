"""OpenRouter / OpenAI-compatible 按环节模型客户端与精确成本记账."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Tuple

import httpx
from json_repair import repair_json

from .config import Settings, StageModelConfig
from .studio_db import StudioDB


@dataclass
class LLMCallResult:
    stage: str
    model: str
    raw_text: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: int


class LLMBackend(Protocol):
    def chat_json(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        session_id: str = "",
    ) -> Tuple[Any, LLMCallResult]:
        ...


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def extract_json_payload(raw_text: str) -> Any:
    """稳健提取模型返回的 JSON（兼容 markdown 代码块与首尾说明文字）."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("模型返回为空，无法解析 JSON")

    # 1. 直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. 提取 ```json ... ``` 代码块
    m = _JSON_FENCE_RE.search(text)
    if m:
        candidate = m.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            text = candidate

    # 3. 按最外层 { ... } 或 [ ... ] 截取
    starts = [idx for idx in (text.find("{"), text.find("[")) if idx != -1]
    if starts:
        start = min(starts)
        open_ch = text[start]
        close_ch = "}" if open_ch == "{" else "]"
        end = text.rfind(close_ch)
        if end > start:
            snippet = text[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                cleaned = re.sub(r",\s*([}\]])", r"\1", snippet)
                try:
                    return json.loads(cleaned)
                except json.JSONDecodeError:
                    # 容错修复中文文本中未转义的英文双引号或轻微截断
                    repaired = repair_json(snippet, return_objects=True)
                    if isinstance(repaired, (dict, list)) and repaired:
                        return repaired

    repaired_full = repair_json(text, return_objects=True)
    if isinstance(repaired_full, (dict, list)) and repaired_full:
        return repaired_full

    raise ValueError(f"无法从模型响应中解析合法 JSON，前 200 字: {raw_text[:200]}")


class OpenRouterClient:
    """支持按环节路由、重试与成本入库的 OpenRouter / OpenAI 兼容客户端."""

    def __init__(self, settings: Settings, studio_db: Optional[StudioDB] = None) -> None:
        self.settings = settings
        self.studio_db = studio_db

    def chat_json(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        session_id: str = "",
    ) -> Tuple[Any, LLMCallResult]:
        cfg = self.settings.stage_config(stage)
        if not cfg.api_key:
            raise RuntimeError(
                f"缺少 {stage} 环节的 API Key。请在 .env 中配置 OPENROUTER_API_KEY（或设置环境变量）。"
            )

        endpoint = cfg.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {cfg.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/M1NGrr/SiXiWanZi-ClipStudio",
            "X-Title": "SiXiWanZi-ClipStudio",
        }
        payload: Dict[str, Any] = {
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "response_format": {"type": "json_object"},
        }
        # MiMo 等思考模型在 OpenRouter 上容易耗尽输出 token，自动关闭多余推理链
        if "mimo" in cfg.model.lower():
            payload["reasoning"] = {"enabled": False}

        last_err: Optional[Exception] = None
        for attempt in range(3):
            t0 = time.monotonic()
            try:
                with httpx.Client(timeout=cfg.timeout_sec) as client:
                    resp = client.post(endpoint, headers=headers, json=payload)

                # 若某些上游不支持 response_format/reasoning 字段，去掉后重试一次
                if resp.status_code == 400 and ("response_format" in payload or "reasoning" in payload):
                    payload.pop("response_format", None)
                    payload.pop("reasoning", None)
                    continue

                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue

                resp.raise_for_status()
                body = resp.json()
                latency_ms = int((time.monotonic() - t0) * 1000)

                choices = body.get("choices") or []
                if not choices:
                    raise RuntimeError(f"模型返回缺少 choices: {body}")
                raw_text = choices[0].get("message", {}).get("content", "") or ""
                usage = body.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                cost_usd = float(usage.get("cost") or 0.0)

                parsed = extract_json_payload(raw_text)
                result = LLMCallResult(
                    stage=stage,
                    model=cfg.model,
                    raw_text=raw_text,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost_usd,
                    latency_ms=latency_ms,
                )
                if self.studio_db:
                    self.studio_db.log_llm_run(
                        session_id=session_id,
                        stage=stage,
                        model=cfg.model,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cost_usd=cost_usd,
                        latency_ms=latency_ms,
                        status="ok",
                    )
                return parsed, result
            except Exception as exc:
                last_err = exc
                latency_ms = int((time.monotonic() - t0) * 1000)
                if attempt == 2:
                    if self.studio_db:
                        self.studio_db.log_llm_run(
                            session_id=session_id,
                            stage=stage,
                            model=cfg.model,
                            prompt_tokens=0,
                            completion_tokens=0,
                            cost_usd=0.0,
                            latency_ms=latency_ms,
                            status="error",
                            error_message=str(exc),
                        )
                    raise
                time.sleep(1.2 * (attempt + 1))

        raise RuntimeError(f"LLM 调用失败: {last_err}")
