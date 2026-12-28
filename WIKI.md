# SiXiWanZi-ClipStudio · 项目 Wiki

> 本文件是 `SiXiWanZi-ClipStudio`（四禧丸子切片选题室）的**全局状态与架构手册**，用于跨对话、跨阶段快速同步项目背景、技术决策、当前进展与下一步计划。每次完成阶段性开发后同步更新。

---

## 1. 项目定位与目标

**一句话定位**：面向四禧丸子 B 站直播回放的**私人切片选题室与跨场素材检索工具**。

- **解决什么痛点**：一个人很难看完四位成员的每场直播，更难记住几年前谁说过一句恰好能接上今天某段话的台词。
- **核心目标（聚焦三件事）**：
  1. **哪些片段有意思**（从数小时直播中筛出 0–5 条高光，支持多段同场呼应拼接，允许整场 0 推荐）；
  2. **为什么有意思 & 怎么剪**（面向新手剪辑师，给出大白话笑点拆解、铺垫/反转区间标注与 1–2 种叙事剪法）；
  3. **有哪些相关片段可以配着剪**（跨全团四人 5 年历史直播，检索回旋镖、隔空对话、同题对比、梗的考古与连续剧前情，并由 AI 严格核验，宁缺毋滥）。
- **明确边界**：不做“一键直出自动投稿”。AI 负责翻录播、标事件、查旧账、给拼法；节奏、审美、二次创作与投稿留给创作者。

---

## 2. 上游底座与环境事实

- **只读主语料库**：`SiXiWanZi-Database`（本地路径默认：`C:\Users\M1NG\.t3\projects\project\data\sixiwanzi_subtitles.db`）
  - 规模（2026-12-27）：约 3.82 GB，覆盖 `2022-01-16` ~ `2026-12-27` 共 **2,516 场**（沐霂 627、恬豆 651、梨安 643、又一 595），4,192 个有效分 P，**667.7 万条** `Qwen3-ASR-1.7B` 逐字对齐字幕 + Guard v2 CAM++ 声纹标签 + `subtitles_fts` 字符级中文全文索引 + `v_session_manifest` 统一场次视图。
  - **严格约束**：`ClipStudio` 对主库全程采用只读模式（`mode=ro` + `PRAGMA query_only = ON`），绝不写回主库；自身所有状态、事件、选题卡、关联与反馈全部写入独立库 `data/clipstudio.db`。
- **本地硬件**：NVIDIA GeForce RTX 5090 D v2（24 GB 显存），Python 3.13 + `uv`。
- **原视频与弹幕状态**：首版无本地视频/弹幕强依赖，纯字幕即可端到端运行；未来（预计 2027 年初）百度网盘全量录播与部分弹幕 XML 到位后，以可选插件方式接入（弹幕泊松显著性高光补漏 + 按需 45–90s 短片多模态复核）。

---

## 3. 关键架构与技术决策

### 3.1 首版范围（v1：沐霂先行，全团考古）
- **分析入口**：先聚焦**沐霂**的直播场次打磨选材准确率与新手剪辑指南，底层数据结构原生支持全团四人（后续扩到又一、恬豆、梨安只需改参数）。
- **历史检索范围**：第 ④ 步「相关推荐片段」默认检索**全团四人 5 年全量历史直播**。

### 3.2 四步核心管线
```text
[只读] sixiwanzi_subtitles.db (v_session_manifest / subtitles / subtitles_fts)
        │
        ▼
Step 1 · 场次读取与预处理（零 LLM 成本）
   按 session_id 合并分 P 字幕，赋予场内连续行号 [L1..LN]，标注停顿间隔与声纹来源
        │
        ▼
Step 2 · 全场事件切分（重叠窗口，行号锚定）
   每 ~180 行（约 12-15 分钟）重叠切窗；LLM 只输出起止行号 [start_line, end_line]，
   程序反查精确 (bvid, page, start_sec, end_sec) 并自动去重合并，彻底杜绝秒数幻觉
        │
        ▼
Step 3 · 全场精选 + 同场呼应拼接 + 新手剪辑指南
   将整场事件目录 + 高潜力事件原字幕一次交给 LLM，每场精选 0–5 张选题卡；
   支持把同场前后呼应的多个非连续区间挂到同一张卡下，并生成顺叙/倒叙剪法
        │
        ▼
Step 4 · 跨场关联召回与严格核验（覆盖全团 4 人 5 年）
   基于选题卡生成的检索线索，双路召回（主库 FTS5 精确/词组检索 + 本库历史事件表），
   展开命中前后上下文后由 LLM 判定是否构成真实关联（回旋镖/隔空对话/同题对比/梗考古），
   不成立则丢弃，宁缺毋滥
        │
        ▼
[独立 SQLite] data/clipstudio.db  ──▶  FastAPI + 零构建单页 Web 选题台
```

### 3.3 模型调用策略（适配账号地区限制）
- **现实约束**：OpenRouter 账号受地区限制，**无法通过 OpenRouter 调用 `google/*` 与 `openai/*` 模型**；但 OpenRouter 上非受限模型（如 `xiaomi/mimo-v2.6-flash`、`qwen/qwen3.8-omni-flash`、`qwen/*`、`deepseek/*` 等，已在前期两轮评测中验证可用）可以稳定低成本自动调用。
- **按环节路由（Model Router）**：
  - `SEGMENT_MODEL`（Step 2 事件切分，默认 `qwen/qwen3.8-omni-flash`，也可切换为 `xiaomi/mimo-v2.6-flash` 或 `deepseek/*`）：大文本低成本高速处理；
  - `PICK_MODEL`（Step 3 精选与剪辑指南，默认 `qwen/qwen3.8-omni-flash`）；
  - `LINK_MODEL`（Step 4 跨场关联核验，默认 `qwen/qwen3.8-omni-flash`）；
  - `VISION_MODEL`（预留按需短片多模态复核，默认 `qwen/qwen3.8-omni-flash`）。
- **T3 订阅协同（可选高智商复核）**：如需借助 T3 里的 Google / GPT 订阅对特定场次做深度精审，可通过 CLI 导出结构化事件上下文包（`export-packet`），让 T3 对话中的前沿模型直接分析或复核，不锁死在单一 API。
- **精准成本记账**：每次调用记录 `prompt_tokens`、`completion_tokens`、`cost_usd`、`latency_ms` 到 `llm_runs` 表，在 Web 选题台实时展示花费。

### 3.4 向量库路线（暂不并行全量建库）
- **决策**：首版**不建** 668 万条单句字幕向量库（口语短句噪音极高），也**暂不**盲目并行回填全团 2,500 场事件向量（避免 Prompt 字段未定型前返工）。
- **落地方案**：
  - Phase 1（当前）：`FTS5 全团 5 年检索 + LLM 多角度扩词 + 上下文核验` + 结构化沉淀 `events` 表；
  - Phase 2（Prompt 稳定后）：利用本机 RTX 5090 D v2 本地运行开源中文 Embedding 模型（`BGE-M3` / `Qwen3-Embedding`，零 API 费），按需建立对话滑窗向量或事件摘要向量，补齐“语义相近但用词不同”的召回盲区。

### 3.5 引用稳定性保障
- 选题卡片段同时保存**物理坐标** `(bvid, page, start_sec, end_sec)`、**字幕行快照**和原库 `subtitle_id`，即使主库未来纠错重分词或重新入库，已保存的选题卡与收藏依然有效。

---

## 4. 代码目录结构

```text
SiXiWanZi-ClipStudio/
├── WIKI.md                   # 本文档（项目全局 Wiki 与进度追踪）
├── README.md                 # 快速上手说明
├── pyproject.toml            # Python 依赖与项目元数据
├── .env.example              # 环境变量配置模板
├── run.py                    # 统一 CLI 入口（analyze / list-sessions / serve / stats / export-packet）
├── clipstudio/
│   ├── config.py             # 配置与按环节模型路由
│   ├── source_db.py          # 只读对接 sixiwanzi_subtitles.db + FTS5 分词检索 + B 站空降链接
│   ├── studio_db.py          # 本地 SQLite (data/clipstudio.db) 建表与 CRUD
│   ├── llm.py                # OpenRouter / OpenAI-compatible 客户端、JSON 解析与成本记账
│   ├── prompts.py            # Step 2/3/4 提示词（行号锚定、新手剪辑导向、防硬凑核验）
│   ├── pipeline.py           # 4 步核心管线编排与跨窗去重合并
│   └── server.py             # FastAPI 本地接口服务
├── web/
│   └── index.html            # 零构建单页本地 Web 选题台
└── tests/
    ├── test_source_db.py     # 只读主库与 FTS5 检索测试
    ├── test_pipeline.py      # 端到端管线单测（Mock LLM）
    └── test_server.py        # FastAPI 接口与反馈闭环测试
```

---

## 5. 当前进度与里程碑

- [x] **2026-12-29 · 仓库与立项初始化**：创建 GitHub 公开仓库 `M1NGrr/SiXiWanZi-ClipStudio`，完成开源生态调研、主库探测与 v1 方案对齐。
- [x] **2026-12-29 · v1 最小可跑原型（代码与离线验证完成）**：
  - [x] 建立 `WIKI.md` 与项目脚手架（`pyproject.toml` / `.env.example` / `run.py`）
  - [x] 实现只读主库适配器（`clipstudio/source_db.py`）与本地状态库（`clipstudio/studio_db.py`）
  - [x] 实现按环节模型路由与 OpenRouter 客户端（`clipstudio/config.py` / `clipstudio/llm.py`）
  - [x] 实现 4 步核心管线（`clipstudio/pipeline.py` / `clipstudio/prompts.py`，含行号锚定、跨窗合并、全团 5 年 FTS5 关联核验与 T3 精审包导出）
  - [x] 实现本地 FastAPI 服务与零构建 Web 选题台（`clipstudio/server.py` / `web/index.html`）
  - [x] 自动化测试全绿（5/5 `pytest` 通过，含真实 3.82 GB `sixiwanzi_subtitles.db` 只读冒烟测试）
- [x] **2026-12-29 · v1 首次实跑验证通过（沐霂 `mm_20261222_23`）**：
  - 完整 3.5 小时场次（2 分 P / 2,612 条字幕）全流程跑通耗时 **4 分 32 秒**，总费用仅 **$0.02462**；
  - 产出 **50 个事件**、**5 张选题卡**（包含跨 22 分钟的同场多段拼接、自动标注视频复核与外声污染提示）以及 **2 条全团跨场历史关联**（例如从 2025-10-30 恬豆直播里捞出“卧龙凤雏是不是好词”的趣味呼应）；
  - 同步完成了 Step 2 4 路并发提速、Step 2 落盘检查点（`--reuse-events`）、`json-repair` 中文引号容错与安全类型转换。
- [ ] **v1.5 审美反馈与 Prompt 调优（下一步）**：
  - 优化 `search_queries` 提示词为更短的 2–3 字原子关键词（如 `瓜子壳`/`安眠药`/`钢铁侠`/`假发`），进一步提高 Step 4 全团 5 年 FTS5 召回率；
  - 修复电影同看场景被误标为 `歌回插曲` 的分类问题（增加 `看片反应` 类别）；
  - 根据创作者在 Web 选题台的真实刷卡反馈调优选材品味。
- [ ] **v2 扩展与增强（规划中）**：
  - 扩展到又一、恬豆、梨安四位成员常规增量运行；
  - 接入按需短片视频复核（45–90s）；
  - 接入百度网盘录播与弹幕 XML 泊松突刺检测插件；
  - 本地 RTX 5090 补齐事件级 / 滑窗级中文向量索引；
  - 可选导出剪映草稿 / FCPXML / `shot-manifest.json`。

---

## 6. 常用命令速查

```powershell
# 1. 安装依赖（首次）
uv venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. 查看可分析的沐霂近期直播场次
.\.venv\Scripts\python.exe run.py list-sessions --member 沐霂 --limit 15

# 3. 分析指定场次（如沐霂 2026-12-22 场）
.\.venv\Scripts\python.exe run.py analyze --session mm_20261222_23

# 4. 批量分析沐霂最近 N 场未分析直播
.\.venv\Scripts\python.exe run.py analyze --member 沐霂 --latest 3

# 5. 启动本地 Web 选题台（默认 http://127.0.0.1:8765）
.\.venv\Scripts\python.exe run.py serve

# 6. 查看统计与 API 花费
.\.venv\Scripts\python.exe run.py stats
```

---

## 7. 变更日志

- **2026-12-29**：初始化 `WIKI.md`，确立 v1 沐霂先行 + 全团 5 年 FTS5 考古 + OpenRouter 非受限模型路由 + 暂不建全量向量库的实施方案。
