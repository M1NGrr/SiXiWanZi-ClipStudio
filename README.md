# SiXiWanZi-ClipStudio

四禧丸子 B 站直播回放**切片选题室与跨场素材检索工具**。

基于 [SiXiWanZi-Database](https://github.com/M1NGrr/SiXiWanZi-Database) 的只读字幕语料与声纹底座，帮你完成「**翻录播 → 标事件 → 挑高光 + 给剪辑思路 → 查全团 5 年历史关联（回旋镖/隔空对话/同题对比）**」，把节奏和叙事留给创作者。

> 完整背景、架构设计、模型路由策略与当前开发进度请见 [WIKI.md](WIKI.md)。

## 快速开始

```powershell
# 1. 创建环境并安装依赖
uv venv
uv pip install -e ".[dev]"

# 2. 复制并填写配置（至少填入 OPENROUTER_API_KEY 与主库路径）
Copy-Item .env.example .env

# 3. 查看沐霂近期可分析场次
.\.venv\Scripts\python.exe run.py list-sessions --member 沐霂 --limit 10

# 4. 分析一场直播
.\.venv\Scripts\python.exe run.py analyze --session mm_20261222_23

# 5. 打开本地 Web 选题台 (http://127.0.0.1:8765)
.\.venv\Scripts\python.exe run.py serve
```
